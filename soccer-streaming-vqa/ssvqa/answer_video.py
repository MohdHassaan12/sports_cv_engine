"""Video answerer: question-guided frame retrieval + an open vision-language model.

Idea. Five of the six question types tell us *where in the past to look*:

  now_team / now_player   -> frames just before the question time t
  recall_player           -> frames around the time named in the question
  recall_time             -> each option is a time; look at each one and ask whether
                             the named player/team did the event there, then apply
                             first/last ordering among the confirmed options
  count                   -> needs a running event log (see `EventLog`), built
                             incrementally from frames up to t
  causal                  -> frames from a window before t, answered directly

So instead of feeding a 45-minute half to a model, each question costs a handful of
frames. All frame access goes through `StreamingVideo`, which refuses frames after t.

STATUS: written against the documented transformers image-text-to-text interface but
not yet run on real match video (the videos are gated on Hugging Face). Treat it as a
starting point to debug on a GPU machine.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from .data import Question
from .parse import GameTime, Query, parse_question
from .prompts import LETTERS, SYSTEM, mc_block
from .stream import StreamingVideo

EVENT_WORDS = {
    "corner": "a corner kick", "free_kick": "a free kick", "shot": "a shot at goal",
    "goal": "a goal", "card": "a yellow or red card being shown", "offside": "an offside call",
    "sub_on": "a substitution", "sub_off": "a substitution", "substitution": "a substitution",
    "injury": "a player receiving injury treatment",
}


@dataclass
class FramePlan:
    center_ms: int
    before_s: float
    after_s: float
    n: int


def gametime_to_ms(t: GameTime) -> int:
    # In this dataset the video clock of a half equals the game clock shown in questions
    # (checked: metadata.game_time == position_ms for all 1,858 public questions).
    return t.seconds * 1000


class VideoAnswerer:
    def __init__(self, model_id: str = "Qwen/Qwen3-VL-8B-Instruct", video_root: str = "videos",
                 cache_dir: str = "cache/frames", frames_now: int = 6, frames_recall: int = 6,
                 dtype: str = "auto"):
        self.proc = AutoProcessor.from_pretrained(model_id)
        # Colab T4 GPUs have no fast bfloat16, so pass dtype="fp16" there.
        torch_dtype = {"auto": "auto", "bf16": torch.bfloat16, "fp16": torch.float16,
                       "fp32": torch.float32}[dtype]
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch_dtype, device_map="auto").eval()
        self.video_root = Path(video_root)
        self.cache = Path(cache_dir)
        self.frames_now = frames_now
        self.frames_recall = frames_recall
        self._streams: dict[str, StreamingVideo] = {}

    # ---- streaming state -------------------------------------------------
    def stream_for(self, q: Question) -> StreamingVideo:
        s = self._streams.get(q.sample_id)
        if s is None:
            s = StreamingVideo(self.video_root / q.video_path)
            self._streams[q.sample_id] = s
        s.advance(q.position_ms)
        return s

    # ---- model call --------------------------------------------------------
    @torch.inference_mode()
    def _letter_scores(self, frames: list[Path], text: str, n_opts: int) -> list[float]:
        content = [{"type": "image", "image": Image.open(f).convert("RGB")} for f in frames]
        content.append({"type": "text", "text": text})
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": content}]
        inputs = self.proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        logits = self.model(**inputs).logits[0, -1]
        tok = self.proc.tokenizer
        ids = [tok.encode(L, add_special_tokens=False)[0] for L in LETTERS[:n_opts]]
        return [float(logits[i]) for i in ids]

    def _yes_score(self, frames: list[Path], text: str) -> float:
        """log-odds of 'Yes' vs 'No' for a verification question."""
        content = [{"type": "image", "image": Image.open(f).convert("RGB")} for f in frames]
        content.append({"type": "text", "text": text + "\nAnswer Yes or No."})
        msgs = [{"role": "user", "content": content}]
        inputs = self.proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1]
        tok = self.proc.tokenizer
        y, n = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
        return float(logits[y] - logits[n])

    # ---- per-type strategies ----------------------------------------------
    def answer(self, q: Question) -> Optional[str]:
        p = parse_question(q)
        s = self.stream_for(q)
        if p.kind in ("now_team", "now_player"):
            frames = s.window(q.position_ms, before_s=8, after_s=0, n=self.frames_now, cache_dir=self.cache)
            return self._pick(frames, q)
        if p.kind == "recall_player" and p.ref_time is not None:
            c = gametime_to_ms(p.ref_time)
            frames = s.window(c, before_s=4, after_s=4, n=self.frames_recall, cache_dir=self.cache)
            return self._pick(frames, q, note=f"The frames show the moment at {p.ref_time}.")
        if p.kind == "recall_time":
            return self._recall_time(q, p, s)
        if p.kind == "causal":
            frames = s.window(q.position_ms, before_s=60, after_s=0, n=8, cache_dir=self.cache)
            return self._pick(frames, q)
        # counting needs the event log; fall back to direct multiple choice on recent frames
        frames = s.window(q.position_ms, before_s=30, after_s=0, n=self.frames_now, cache_dir=self.cache)
        return self._pick(frames, q)

    def _pick(self, frames: list[Path], q: Question, note: str = "") -> str:
        text = (note + "\n" if note else "") + mc_block(q)
        sc = self._letter_scores(frames, text, len(q.options))
        return q.options[max(range(len(sc)), key=sc.__getitem__)]["id"]

    def _recall_time(self, q: Question, p: Query, s: StreamingVideo) -> str:
        """Verify each candidate time, then choose by first/last among confirmed ones."""
        ev = EVENT_WORDS.get(p.event or "", "the event")
        scored = []
        for opt, t in zip(q.options, p.option_times):
            if t is None or t.half != q.half:
                # other-half times would need the other half's video (allowed only for
                # second-half questions about the first half); scored neutral for now
                scored.append((opt["id"], t, 0.0))
                continue
            frames = s.window(gametime_to_ms(t), before_s=3, after_s=3, n=4, cache_dir=self.cache)
            claim = f"Do these frames show {ev} involving {p.subject}?"
            scored.append((opt["id"], t, self._yes_score(frames, claim)))
        confirmed = [x for x in scored if x[2] > 0] or [max(scored, key=lambda x: x[2])]
        key = lambda x: (x[1].half, x[1].seconds) if x[1] else (9, 0)  # noqa: E731
        chosen = min(confirmed, key=key) if p.order == "first" else max(confirmed, key=key)
        return chosen[0]
