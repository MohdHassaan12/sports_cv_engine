"""Report how many questions the template parser fully understands, per subcategory."""
import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssvqa.data import load_questions  # noqa: E402
from ssvqa.parse import is_well_parsed, parse_question  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--show-failures", type=int, default=5)
    args = ap.parse_args()
    for f in args.files:
        qs = load_questions(f)
        tot, ok, fails = collections.Counter(), collections.Counter(), []
        for q in qs:
            p = parse_question(q)
            tot[q.subcategory] += 1
            if is_well_parsed(q, p):
                ok[q.subcategory] += 1
            else:
                fails.append((q.subcategory, q.text, p))
        print(f"\n{f}: {sum(ok.values())}/{sum(tot.values())} questions fully parsed")
        for k in tot:
            print(f"  {k:22s} {ok[k]:4d}/{tot[k]:<4d}")
        for s, t, p in fails[: args.show_failures]:
            print("  FAIL", s, "|", t, "|", p)


if __name__ == "__main__":
    main()
