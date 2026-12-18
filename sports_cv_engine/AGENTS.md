# Sports CV Engine — Workspace Context

## Environment
- **Python interpreter:** `.venv/bin/python` (Python 3.11, Apple Silicon arm64)
- **Installed packages:** `rfdetr`, `inference-sdk`, `roboflow`, `supervision`, `mediapipe`, `opencv-python`, `torch`, `numpy`, `scipy`, `PyYAML`, `python-dotenv`
- **Run tests:** `.venv/bin/python -m unittest discover -s tests -v`
- **List plugins:** `.venv/bin/python run.py --list-sports`
- **File mode:** `.venv/bin/python run.py --sport tennis --input video.mp4`
- **Web app:** `.venv/bin/python serve.py` → http://127.0.0.1:8000 (upload, live camera with auto-recording, session library). Code in `src/app/`.
- **Live camera:** `.venv/bin/python run.py --sport tennis --source 0` (webcam) or `--source 1` (iPhone)

## Architecture
- `src/core/`: Shared CV engine (`detector.py`, `pose.py`, `tracker.py`, `calibration.py`, `base_sport.py`, `hud.py`, `pipeline.py`, `live_pipeline.py`)
- `src/sports/`: Sport plugins registered via `@SportRegistry.register("<sport>")`:
  - `tennis.py` & `soccer.py` (complete analyzers + HUDs)
  - `basketball.py` (shot arc, release angle, elbow flexion, make/miss detection, 3-panel sidebar HUD)
  - `cricket.py` (bowling speed, pitch bounce map with length classification, bowling action biomechanics, 4-panel bottom HUD)
  - `badminton.py` (smash/drop/clear/drive/net/lob shot classification, court landing heatmap, 4-panel bottom HUD)
  - `upcoming.py` (generic template stubs, superseded by the full implementations above)
- `scripts/`:
  - `prepare_roboflow_dataset.py` (`extract-frames`, `upload`, `export`)
  - `train_rfdetr.py` (RF-DETR fine-tuning with MPS/CUDA batch-size handling)
- `configs/`: YAML configs (`tennis.yaml`, `soccer.yaml`, `templates/{basketball,cricket,badminton}.yaml`)

## Live Camera Mode
- **Threaded architecture:** `FrameGrabber` (producer) → `InferenceWorker` (detection+pose) → main render loop
  - maxsize=1 queues ensure only the newest frame is processed (no pileup)
  - Kalman tracker interpolates smooth ball motion between detection ticks
- **macOS Continuity Camera:** iPhone shows up as AVFoundation source index 1 when signed into same Apple ID
- **Inference optimization:** `--downscale 640` runs detection/pose on 640px-wide frames, scales landmarks back up
- **Hotkeys:** `q`=quit, `r`=reset, `SPACE`=freeze pose, `s`=snapshot, `v`=start/stop MP4+telemetry recording
- **Local inference:** Use `--backend rfdetr` to avoid network latency; RF-DETR Nano/Small runs on Apple Silicon MPS

## Next Planned Tasks
1. Copy `.env.example` to `.env` and add `ROBOFLOW_API_KEY`, `ROBOFLOW_WORKSPACE`, and fine-tuned RF-DETR model IDs.
2. Run `run.py` on personal iPhone tennis/soccer clips and tune calibration parameters in `configs/tennis.yaml` and `configs/soccer.yaml`.
3. ~~Implement full sport-specific analytics and HUD overlays for Basketball, Cricket, and Badminton in `src/sports/`.~~ ✅ Done
4. Record basketball/cricket/badminton clips and tune calibration parameters in `configs/templates/{basketball,cricket,badminton}.yaml`.
5. Train sport-specific RF-DETR models on Roboflow for basketball (ball+hoop), cricket (ball+stumps), and badminton (shuttlecock) detection.
6. Promote `configs/templates/*.yaml` to `configs/*.yaml` once real model IDs and calibration values are set.
