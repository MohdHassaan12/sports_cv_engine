"""Run the question-guided video answerer over a split (needs the videos and a GPU).

Example:
  python scripts/run_video.py --input data/test_GT.json --videos videos \
      --model Qwen/Qwen3-VL-8B-Instruct --output results/video_qwen3vl-8b_test.json

Questions are processed per match half in time order, so the streaming cutoff only
moves forward, as in a live broadcast.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssvqa.answer_video import VideoAnswerer  # noqa: E402
from ssvqa.data import iter_by_sample, load_questions, write_predictions  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--only", default="", help="comma-separated subcategories to run (others left null)")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--samples", default="", help="comma-separated match halves to run, e.g. match_001_half_1")
    ap.add_argument("--frames", type=int, default=6, help="frames per question for now/recall questions")
    args = ap.parse_args()

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    samples = {s.strip() for s in args.samples.split(",") if s.strip()}
    ans = VideoAnswerer(args.model, video_root=args.videos, dtype=args.dtype,
                        frames_now=args.frames, frames_recall=args.frames)
    preds, t0, n = {}, time.time(), 0
    for sid, qs in iter_by_sample(load_questions(args.input)):
        if samples and sid not in samples:
            continue
        for q in qs:
            if only and q.subcategory not in only:
                continue
            preds[q.key] = ans.answer(q)
            n += 1
            if n % 25 == 0:
                print(f"{n} answered  {time.time() - t0:.0f}s", flush=True)
    write_predictions(args.input, preds, args.output)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
