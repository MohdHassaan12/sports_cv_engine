"""Score a prediction file with the official SoccerNet scorer, plus chance level per subcategory.

--answered-only scores just the questions that have a prediction (e.g. a run on one match
half). That number is for debugging and is NOT the official metric.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssvqa.data import load_questions  # noqa: E402


def chance(ref: str) -> float:
    groups = {}
    for q in load_questions(ref):
        groups.setdefault(q.subcategory, []).append(1 / len(q.options))
    return 100 * sum(sum(v) / len(v) for v in groups.values()) / len(groups)


def answered_only(pred: str, ref: str) -> None:
    doc = json.loads(Path(pred).read_text())
    p = {(s["id"], q["id"]): q.get("prediction") for s in doc["data"] for q in s["streaming_vqa"]}
    groups = {}
    for q in load_questions(ref):
        a = p.get(q.key)
        if a is None:
            continue
        g = groups.setdefault(q.subcategory, [0, 0, 0.0])
        g[0] += a == q.answer
        g[1] += 1
        g[2] += 1 / len(q.options)
    print("Answered-only accuracy (debug, not the official metric)")
    for k, (c, n, ch) in groups.items():
        print(f"  {k:22s} {c:4d}/{n:<4d} {100 * c / n:6.2f}%   chance {100 * ch / n:5.1f}%")
    if groups:
        print(f"  mean over {len(groups)} subcategories: "
              f"{100 * sum(c / n for c, n, _ in groups.values()) / len(groups):.2f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("ref")
    ap.add_argument("--answered-only", action="store_true")
    a = ap.parse_args()
    if a.answered_only:
        answered_only(a.pred, a.ref)
        return
    scorer = ROOT / "third_party" / "scoring.py"
    if not scorer.exists():
        sys.exit("third_party/scoring.py missing: run scripts/fetch_data.sh first")
    subprocess.run([sys.executable, str(scorer), a.pred, a.ref], check=True)
    print(f"Random-guess score on this split: {chance(a.ref):.2f}%")


if __name__ == "__main__":
    main()
