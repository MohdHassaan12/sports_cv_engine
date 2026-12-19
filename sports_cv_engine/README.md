# Multi-Sport Computer Vision Engine

A modular, plugin-based sports analytics and biomechanics pipeline built with [RF-DETR](https://github.com/roboflow/rf-detr), [Roboflow Inference](https://docs.roboflow.com/deployment/roboflow-cloud/serverless-api), [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker), [Roboflow Supervision](https://supervision.roboflow.com/), and OpenCV.

Designed as an extensible AI engineering portfolio project: **one shared CV core** powers multiple sports via pluggable analyzers, with **Tennis** and **Soccer** fully implemented and starter plugins ready for **Basketball**, **Cricket**, and **Badminton**.

## Architecture

```text
sports_cv_engine/
├── run.py                         # Unified CLI (--sport, --input, --backend, --model-id)
├── requirements.txt               # Python 3.10+ dependencies
├── .env.example                   # Roboflow API key & model IDs template
├── configs/
│   ├── tennis.yaml                # Tennis calibration, wall zone, and 5-panel HUD config
│   ├── soccer.yaml                # Soccer goal dimensions, FOV, and 3-panel sidebar config
│   └── templates/                 # Starter configs for basketball, cricket, badminton
├── src/
│   ├── core/
│   │   ├── detector.py            # RoboflowHostedDetector (inference-sdk), LocalRFDETRDetector, MockDetector
│   │   ├── pose.py                # MediaPipe 33-landmark pose + biomechanical joint angles
│   │   ├── tracker.py             # 2D Kalman filter for smooth ball tracking & dropout bridging
│   │   ├── calibration.py         # Monocular 3D depth (X, Y, Z), speed (km/h), wall/court mapping
│   │   ├── base_sport.py          # Abstract BaseSportAnalyzer + @SportRegistry.register plugin hook
│   │   ├── hud.py                 # Minimalist editorial HUD primitives (bar charts, pose inset, angle table)
│   │   └── pipeline.py            # Video I/O + annotated MP4 + JSON/CSV telemetry export
│   └── sports/
│       ├── tennis.py              # TennisAnalyzer (forehand/backhand, speed history, wall placement)
│       ├── soccer.py              # SoccerAnalyzer (3D goal-line distance, GOAL!! detector, contact pose card)
│       └── upcoming.py            # Starter plugins for Basketball, Cricket, Badminton
└── tests/
    └── test_pipeline_smoke.py     # Offline smoke tests for core + sport plugins
```

## Implemented Sport Modules

### 1. Tennis (`--sport tennis`)
- **Detections & Tracking:** Fine-tuned RF-DETR ball detection smoothed by a 2D Kalman filter with a speed-colored trajectory trail.
- **Stroke Analytics:** Automatic stroke counting, **forehand vs. backhand** classification from dominant wrist position relative to torso midline, current/peak shot speed (km/h), and forehand vs. backhand averages.
- **Camera setup:** set `analytics.wall_direction` in `configs/tennis.yaml` to the way the ball moves on screen when you hit it toward the wall (`left`, `right`, `up` for a tripod behind you, or `down`). Strokes going any other way are not counted.
- **Shot speed:** measured as the peak over the first `shot_speed_window_s` (default 0.2 s) after contact, because ball tracking lags for a few frames when the ball changes direction. Same for soccer kicks, basketball release speed and badminton shots.
- **Placement & HUD:** Numbered wall-impact markers overlaid on the video + a 5-panel bottom dashboard (`strokes`, `forehand / backhand`, `shot speed`, `speed history` bar chart, `shot placement` target map).

### 2. Soccer (`--sport soccer`)
- **Detections & 3D Calibration:** RF-DETR detection for `ball`, `net`, and `player`, paired with pinhole monocular depth estimation from `BALL PX` and real ball diameter (`0.22 m`) to compute live 3D `(X, Y, Z)` coordinates and **Ball Distance to Goal Line**.
- **3D speed:** fitted as a straight line through the last 6 ball positions, which smooths out the depth jitter that comes from a 1 px wobble in the ball's box size.
- **Goal-Line Crossing:** Detects goal crossings inside the net plane, triggers `GOAL!!` with crossing `(X, Z)` coordinates, and draws a red target reticle at the entry point.
- **Biomechanics at Contact:** Freezes a **Pose at Contact** magenta skeleton inset and a Left/Right **Joint Angles** table (`shoulder-to-hip`, `hip-to-knee`, `knee-to-ankle`) at the exact kick frame.

### 3. Extensible Plugins (`basketball`, `cricket`, `badminton`)
Starter classes in `src/sports/upcoming.py` and starter configs in `configs/templates/` demonstrate how to add new sports by subclassing `BaseSportAnalyzer` and decorating with `@SportRegistry.register("<sport>")`.

## Web App: Upload Videos or Go Live (`python serve.py`)

A local web app on your Mac for getting feedback on practice sessions and matches.

```bash
pip install -r requirements.txt
brew install ffmpeg          # recommended: saves videos in a format every browser plays
python serve.py              # then open http://127.0.0.1:8000
```

- **Upload video:** pick the sport, player and practice/match, upload a clip. The app runs the sport analyzer in the background and shows the overlaid video, summary stats, a speed-per-event chart, every stroke/shot/delivery (click one to jump the video to it) and the coaching report.
- **Live camera:** choose the webcam (0) or iPhone via Continuity Camera (1) and press Start. The overlaid feed streams into the page with live stats. Everything from Start to Stop is recorded: `raw.mp4` (every camera frame), `annotated.mp4` (the HUD video), per-frame telemetry, events and a coaching report. The session then opens in the same review page as uploads.
- **Sessions:** one library for uploads and live sessions, filterable by sport and player. Data lives in `data/sessions/<id>/` (git-ignored).

Notes:
- The server only listens on this Mac by default. `--host 0.0.0.0` exposes it to your Wi-Fi with **no login**, so only do that on a trusted network.
- The `mock` detector is for demos and tests only; sessions that use it are flagged in the UI because their numbers are invented.
- Live speeds are computed at the rate frames are actually analysed (measured during a short warm-up), not the camera's frame rate.

## Quick Start (macOS Apple Silicon)

### 1. Create a Python 3.11 virtual environment
RF-DETR and Supervision require Python 3.10+. On this Mac, Python 3.11 is available via Homebrew:

```bash
git clone https://github.com/MohdHassaan12/sports_cv_engine
cd sports_cv_engine/sports_cv_engine
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Connect your Roboflow workspace & fine-tuned RF-DETR models
```bash
cp .env.example .env
```
Edit `.env` with your [Roboflow API key](https://app.roboflow.com/settings/api) and model IDs (`<project-slug>/<version>`):

```env
ROBOFLOW_API_KEY=rf_your_key_here
ROBOFLOW_API_URL=https://serverless.roboflow.com
ROBOFLOW_TENNIS_MODEL_ID=your-tennis-rfdetr/1
ROBOFLOW_SOCCER_MODEL_ID=your-soccer-rfdetr/1
```

> **Tip (Local Self-Hosted or Fine-Tuned `.pth`):** You can also run against a local Roboflow Inference Server by setting `ROBOFLOW_API_URL=http://localhost:9001`, or run open-source [RF-DETR](https://github.com/roboflow/rf-detr) directly on Apple Silicon MPS with `--backend rfdetr`.

### 3. Run on your iPhone videos
```bash
# Soccer shooting coach
python run.py --sport soccer --input /path/to/my_soccer_kick.mp4 --output outputs/soccer_demo.mp4

# Tennis wall practice analyzer
python run.py --sport tennis --input /path/to/my_tennis_rally.mp4 --output outputs/tennis_demo.mp4

# Override model ID on the fly
python run.py --sport soccer --input my_kick.mp4 --backend roboflow --model-id my-workspace-soccer/2

# List all registered sport plugins
python run.py --list-sports
```

Each run produces three portfolio-ready outputs:
1. `outputs/<name>.mp4` — Annotated video with HUD overlays
2. `outputs/<name>.json` — Full session summary + structured event telemetry
3. `outputs/<name>_events.csv` — Per-shot / per-event CSV for notebooks or dashboards

## Fine-Tuning RF-DETR on Your Own iPhone Clips

Use `scripts/prepare_roboflow_dataset.py` and `scripts/train_rfdetr.py` to go from raw iPhone footage to a custom fine-tuned [RF-DETR](https://rfdetr.roboflow.com/learn/train/) model:

```bash
# 1. Sample 2 FPS frames from your raw iPhone clip
python scripts/prepare_roboflow_dataset.py extract-frames \
  --video /path/to/my_tennis_clip.mov \
  --output-dir datasets/raw_frames/tennis \
  --target-fps 2.0

# 2. Upload frames directly to your Roboflow project for labeling (e.g., Astra / Roboflow Annotate)
python scripts/prepare_roboflow_dataset.py upload \
  --images-dir datasets/raw_frames/tennis \
  --project your-tennis-project \
  --batch-name iphone_session_1

# 3. Export the labeled dataset version in COCO format (auto-validated for RF-DETR)
python scripts/prepare_roboflow_dataset.py export \
  --project your-tennis-project \
  --version 1 \
  --format coco \
  --output-dir datasets/tennis_v1

# 4. Fine-tune RF-DETR (automatically handles Apple Silicon MPS integer batch sizing vs. CUDA)
python scripts/train_rfdetr.py \
  --dataset-dir datasets/tennis_v1 \
  --variant medium \
  --epochs 50 \
  --batch-size 4 \
  --grad-accum-steps 4 \
  --output-dir runs/tennis_rfdetr
```

Once trained, point `configs/tennis.yaml` (or `LOCAL_TENNIS_WEIGHTS` in `.env`) to `runs/tennis_rfdetr/checkpoint_best_ema.pth` and run `python run.py --sport tennis --input my_clip.mp4 --backend rfdetr`.

## Running Tests

```bash
/opt/homebrew/bin/python3.11 -m unittest discover -s tests -v
```

