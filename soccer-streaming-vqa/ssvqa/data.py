"""Load SoccerNet Streaming VQA files (OpenSportsLib OSL JSON) and write predictions."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

SUBCATEGORIES = (
    "counting",
    "recall_event_time",
    "recall_event_player",
    "event_team",
    "event_player",
    "causal reasoning",
)


@dataclass
class Question:
    sample_id: str          # match half, e.g. "match_001_half_1"
    qid: str                # question id, unique only within a sample
    position_ms: int        # question time t in the half's video
    text: str
    options: list[dict]     # [{"id": "o1", "text": "..."}]
    subcategory: str
    category: str
    video_path: str         # relative path inside the HF dataset
    half: int
    answer: Optional[str] = None   # only present in the public test file
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def key(self) -> tuple[str, str]:
        return (self.sample_id, self.qid)

    @property
    def option_ids(self) -> list[str]:
        return [o["id"] for o in self.options]


def load_questions(path: str | Path) -> list[Question]:
    doc = json.loads(Path(path).read_text())
    out: list[Question] = []
    for sample in doc["data"]:
        video = next((i["path"] for i in sample.get("inputs", []) if i.get("type") == "video"), "")
        half = int(sample.get("metadata", {}).get("half", 0))
        for q in sample["streaming_vqa"]:
            meta = q.get("metadata", {})
            out.append(
                Question(
                    sample_id=sample["id"],
                    qid=q["id"],
                    position_ms=int(q["position_ms"]),
                    text=q["question"],
                    options=q["options"],
                    subcategory=meta.get("subcategory", ""),
                    category=meta.get("category", meta.get("dimension", "")),
                    video_path=video,
                    half=half,
                    answer=q.get("correct_option_id"),
                    raw=q,
                )
            )
    return out


def write_predictions(src_path: str | Path, preds: dict[tuple[str, str], Optional[str]],
                      out_path: str | Path) -> None:
    """Copy the source OSL file, strip answers, and add a `prediction` to every question.

    Questions without a prediction get JSON null (scored as incorrect, but valid).
    """
    doc = json.loads(Path(src_path).read_text())
    doc = copy.deepcopy(doc)
    for sample in doc["data"]:
        for q in sample["streaming_vqa"]:
            q.pop("correct_option_id", None)
            meta = q.get("metadata", {})
            meta.pop("reason", None)
            if "dimension" in meta and "category" not in meta:
                meta["category"] = meta.pop("dimension")
            p = preds.get((sample["id"], q["id"]))
            valid = {o["id"] for o in q["options"]}
            q["prediction"] = p if p in valid else None
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(doc, indent=1, ensure_ascii=False))


def iter_by_sample(questions: list[Question]) -> Iterator[tuple[str, list[Question]]]:
    """Yield (sample_id, questions sorted by time): the order a streaming system sees them."""
    groups: dict[str, list[Question]] = {}
    for q in questions:
        groups.setdefault(q.sample_id, []).append(q)
    for sid, qs in groups.items():
        yield sid, sorted(qs, key=lambda q: q.position_ms)
