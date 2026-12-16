"""Score a prediction file with the official SoccerNet scorer, plus chance level per subcategory."""
import argparse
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("ref")
    a = ap.parse_args()
    scorer = ROOT / "third_party" / "scoring.py"
    if not scorer.exists():
        sys.exit("third_party/scoring.py missing: run scripts/fetch_data.sh first")
    subprocess.run([sys.executable, str(scorer), a.pred, a.ref], check=True)
    print(f"Random-guess score on this split: {chance(a.ref):.2f}%")


if __name__ == "__main__":
    main()
