"""Run the text-only answerer over a split and write an OSL prediction file.

Example:
  python scripts/run_text.py --input data/test_GT.json --model Qwen/Qwen2.5-1.5B-Instruct \
      --output results/text_qwen2.5-1.5b_test.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssvqa.answer_text import TextAnswerer  # noqa: E402
from ssvqa.data import load_questions, write_predictions  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (debug)")
    args = ap.parse_args()

    qs = load_questions(args.input)
    if args.limit:
        qs = qs[: args.limit]
    ans = TextAnswerer(args.model, dtype=args.dtype)
    preds, t0 = {}, time.time()
    for i, q in enumerate(qs, 1):
        preds[q.key] = ans.answer(q)
        if i % 50 == 0 or i == len(qs):
            print(f"{i}/{len(qs)}  {time.time() - t0:.0f}s", flush=True)
    write_predictions(args.input, preds, args.output)
    Path(args.output).with_suffix(".meta.json").write_text(json.dumps(
        {"model": args.model, "inputs": "question + options + question time", "video": False}, indent=1))
    print("wrote", args.output)


if __name__ == "__main__":
    main()
