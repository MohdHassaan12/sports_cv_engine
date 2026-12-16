"""Text-only answerer with a local open LLM.

Uses only the question, its options and the question time (all permitted inputs).
Instead of free-form generation, it reads the model's next-token scores for the option
letters after the prompt, so every question gets a valid answer and runs are
deterministic.
"""
from __future__ import annotations

from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import Question
from .prompts import LETTERS, SYSTEM, mc_block


class TextAnswerer:
    def __init__(self, model_id: str, device: Optional[str] = None, dtype: str = "auto"):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        torch_dtype = {"auto": "auto", "bf16": torch.bfloat16, "fp16": torch.float16,
                       "fp32": torch.float32}[dtype]
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype).to(self.device).eval()
        # token id of each letter as the first token of the answer
        self.letter_ids = []
        for L in LETTERS:
            ids = self.tok.encode(L, add_special_tokens=False)
            self.letter_ids.append(ids[0])

    def prompt(self, q: Question) -> str:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": mc_block(q)}]
        kwargs = {}
        # Qwen3 models think by default; the plain answer letter is wanted here.
        if "enable_thinking" in (self.tok.chat_template or ""):
            kwargs["enable_thinking"] = False
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)

    @torch.inference_mode()
    def scores(self, q: Question) -> list[float]:
        enc = self.tok(self.prompt(q), return_tensors="pt").to(self.device)
        logits = self.model(**enc).logits[0, -1]
        n = len(q.options)
        return [float(logits[i]) for i in self.letter_ids[:n]]

    def answer(self, q: Question) -> str:
        s = self.scores(q)
        return q.options[max(range(len(s)), key=s.__getitem__)]["id"]
