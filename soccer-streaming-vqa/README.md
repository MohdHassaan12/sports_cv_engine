# Look Where the Question Points: Streaming Soccer VQA with Open Models

An entry in the **[SoccerNet Challenge 2027: Streaming Visual Question Answering](https://github.com/SoccerNet/sn-vqa-2027)**.
Multiple-choice questions arrive while a soccer match is still being played. At question time `t`, a system
may use only the broadcast video up to `t` (no audio, no future frames, no web lookup).

This project builds an open-model system around one observation: **most questions say where in the past to look.**
Instead of compressing a 45-minute half into a model's context, it parses each question, fetches a handful of
frames from the moments the question points to, and asks an open vision-language model (Qwen3-VL) about those frames.

> Status (Dec 2026): data tools, parser, streaming-rule guard and text-only baselines are done and scored.
> The video pipeline runs end to end (smoke-tested on a synthetic clip) but **has not yet been scored on match video** (the videos are gated on Hugging Face).

## Why the question structure matters

All 1,858 public questions (700 test, 1,158 challenge) follow a small set of templates, and the parser in
[`ssvqa/parse.py`](ssvqa/parse.py) turns **100%** of them into a structured query:

| Subcategory | Example | Where to look |
| --- | --- | --- |
| event_team / event_player | "Who is taking the corner now?" | a few seconds before `t` |
| recall_event_player | "Who took the free kick that occurred at first half, 03:22?" | the named moment |
| recall_event_time | "When did Blind last take a corner?" + 4 candidate times | each candidate time, then first/last |
| counting | "In the past 20 minutes, how many shots has Chelsea taken?" | needs a running event log |
| causal reasoning | "What sequence of events led to United's corner…?" | the last minute before `t` |

So for four of the six subcategories, the hard "long video memory" problem becomes a short, local
visual-verification problem. `recall_event_time` becomes four yes/no checks ("does this moment show a corner
by Daley Blind?"), followed by picking the earliest or latest confirmed time.

Facts checked on the public data: the video clock of each half equals the game clock in the questions
(all 1,858 questions), and correct answers are spread evenly over option positions, so there is no
answer-position shortcut.

## Rule compliance by construction

* Every frame read goes through [`StreamingVideo`](ssvqa/stream.py), which raises `FutureFrameError` for any
  timestamp after the current question time. Its cutoff only moves forward. Questions are processed per half
  in time order.
* Audio is never decoded (`ffmpeg -an`).
* Models run locally with no tools, browsing or retrieval.
* Inputs per question: video up to `t`, the question, its options and its timestamp.

## Results on the public test split (700 questions)

Official metric: mean accuracy over the six subcategories, from the official scorer.

| Method | Video | Score |
| --- | --- | --- |
| Random guess (expected) | no | 29.17% |
| Text-only, Qwen2.5-1.5B-Instruct (this repo) | no | 33.16% |
| Text-only, Qwen3-4B-Instruct-2507 (this repo) | no | 37.26% |
| Official text-only reference baseline (closed API model) | no | 41.76% |
| Question-guided frames + Qwen3-VL (this repo) | yes | _not yet run_ |

Per-subcategory numbers are in [`results/RESULTS.md`](results/RESULTS.md).

## Quick start

```bash
pip install -r requirements.txt
bash scripts/fetch_data.sh                 # questions + official scorer
python scripts/parse_coverage.py data/test_GT.json data/challenge_public.json
python -m pytest -q tests

# text-only baseline (CPU works for small models)
python scripts/run_text.py --input data/test_GT.json --model Qwen/Qwen2.5-1.5B-Instruct \
    --output results/text_qwen2.5-1.5b_test.json
python scripts/score.py results/text_qwen2.5-1.5b_test.json data/test_GT.json

# video pipeline (needs dataset access + a GPU; see the Colab notebook below)
hf auth login
bash scripts/fetch_data.sh --videos test
python scripts/run_video.py --input data/test_GT.json --videos videos \
    --model Qwen/Qwen3-VL-4B-Instruct --dtype fp16 --output results/video_test.json
python scripts/score.py results/video_test.json data/test_GT.json
```

### Run on Google Colab

[`notebooks/colab_video_eval.ipynb`](notebooks/colab_video_eval.ipynb) does the whole video evaluation on a
Colab GPU: install, Hugging Face login, test-split video download, a quick one-half check, then the full
700-question score.
[Open in Colab](https://colab.research.google.com/github/MohdHassaan12/sports_cv_engine/blob/main/soccer-streaming-vqa/notebooks/colab_video_eval.ipynb)
(the link works once this notebook is on the `main` branch).

The SoccerNet questions, videos and scorer are not redistributed here; `fetch_data.sh` downloads them.

## Roadmap to the 25 April 2027 deadline

1. Run the video answerer on the test split, starting with `event_team` and `event_player`
   (`--only event_team,event_player`), and debug frame windows.
2. Candidate-time verification for `recall_event_time`, the largest challenge subcategory (493 of 1,158).
3. An incremental event log (set pieces, shots, cards, substitutions with team and player) for `counting`.
4. Team attribution from kit colours and player identity from jersey numbers and on-screen name graphics.
5. Ablations: frames per question, window size, model size (Qwen3-VL 2B / 4B / 8B).
6. Technical report as required by the challenge rules.

## Layout

```
ssvqa/data.py          OSL JSON loading and prediction writing
ssvqa/parse.py         question templates -> structured queries
ssvqa/stream.py        frame access with the streaming cutoff enforced
ssvqa/answer_text.py   text-only answerer (option-letter scoring, deterministic)
ssvqa/answer_video.py  question-guided frame retrieval + VLM answerer
scripts/               fetch, run, score, parser coverage
tests/                 parser, cutoff guard, data round-trip
```
