#!/usr/bin/env python3
"""CLI to generate a slow-motion highlight reel from an annotated video and its exported JSON events.

Example:
    .venv/bin/python scripts/generate_highlights.py \
      --video outputs/soccer_demo.mp4 \
      --events outputs/soccer_demo.json \
      --output outputs/soccer_highlights.mp4 \
      --top-k 3 --slowmo 0.5 --freeze 0.6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from repo root or scripts/
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.highlights import generate_highlight_reel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cut a slow-motion highlight reel around top-speed shots and goals using exported JSON events."
    )
    parser.add_argument("--video", required=True, help="Path to annotated (or raw) MP4 video")
    parser.add_argument(
        "--events",
        default=None,
        help="Path to exported JSON telemetry file (defaults to <video_stem>.json beside the video)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output highlight reel MP4 path (defaults to <video_stem>_highlights.mp4)",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Maximum number of highlights to include (default: 3)")
    parser.add_argument("--pre", type=float, default=1.2, help="Seconds to include before each event (default: 1.2)")
    parser.add_argument("--post", type=float, default=1.5, help="Seconds to include after each event (default: 1.5)")
    parser.add_argument(
        "--slowmo",
        type=float,
        default=0.5,
        help="Slow-motion speed factor (e.g., 0.5 for half-speed, 0.25 for quarter-speed, 1.0 for normal)",
    )
    parser.add_argument(
        "--freeze",
        type=float,
        default=0.6,
        help="Duration in seconds to freeze on the exact contact/goal frame (default: 0.6; 0 to disable)",
    )
    parser.add_argument(
        "--min-gap",
        type=float,
        default=2.0,
        help="Minimum separation in seconds between selected highlight events (default: 2.0)",
    )
    parser.add_argument(
        "--order",
        choices=["chronological", "ranked"],
        default="chronological",
        help="Clip ordering in final reel (default: chronological)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    vid_path = Path(args.video)
    events_path = Path(args.events) if args.events else vid_path.with_suffix(".json")
    out_path = Path(args.output) if args.output else vid_path.with_name(f"{vid_path.stem}_highlights.mp4")

    manifest = generate_highlight_reel(
        video_path=vid_path,
        telemetry_json_path=events_path,
        output_path=out_path,
        top_k=args.top_k,
        pre_seconds=args.pre,
        post_seconds=args.post,
        slowmo_factor=args.slowmo,
        freeze_seconds=args.freeze,
        min_gap_seconds=args.min_gap,
        chronological=(args.order == "chronological"),
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
