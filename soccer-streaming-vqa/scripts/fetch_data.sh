#!/usr/bin/env bash
# Fetch the public SoccerNet 2027 Streaming VQA questions and the official scorer.
# Usage: bash scripts/fetch_data.sh [--videos [test|challenge|all]]
#   --videos  also download the match videos (default: test split only, 4 halves) (needs Hugging Face access approval
#             for SoccerNet/SN-VQA-2027 and `hf auth login`). Roughly 14 halves of 720p video.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=https://raw.githubusercontent.com/SoccerNet/sn-vqa-2027/main
mkdir -p data third_party
for f in test_GT.json challenge_public.json test_submission.json; do
  curl -sfL "$BASE/data/$f" -o "data/$f" && echo "data/$f"
done
curl -sfL "$BASE/evaluation/scoring.py" -o third_party/scoring.py && echo third_party/scoring.py
if [[ "${1:-}" == "--videos" ]]; then
  split="${2:-test}"
  case "$split" in
    test) pat="video-test/*" ;;
    challenge) pat="video-challenge/*" ;;
    all) pat="video-*/*" ;;
    *) echo "unknown split: $split" >&2; exit 1 ;;
  esac
  hf download SoccerNet/SN-VQA-2027 --repo-type dataset --include "$pat" --local-dir videos
fi
