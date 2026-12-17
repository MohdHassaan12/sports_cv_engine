"""Headless live camera session for the web app.

Runs the same threaded capture -> inference -> sport analyzer chain as the desktop
LivePipeline, but instead of an OpenCV window it:

* streams the overlaid frames to the browser as MJPEG,
* records automatically from start to stop:
    raw.mp4            every camera frame, at the camera's rate
    annotated.mp4      the overlaid (HUD) video, at the rate frames were analysed
    annotated.json     summary + events
    annotated_events.csv, annotated_frames.json
* drops the result into the same session library as uploads, so practice and
  matches are reviewed the same way.
"""

from __future__ import annotations

import csv
import json
import platform
import threading
import time
from pathlib import Path
from queue import Empty
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from ..core.base_sport import SportRegistry
from ..core.config import load_sport_config
from ..core.detector import create_detector
from ..core.live_pipeline import FrameGrabber, InferenceWorker, measure_effective_fps
from ..core.pipeline import _open_video_writer
from ..core.pose import PoseEstimator
from .processing import finalize_session
from .store import SessionStore

EVENT_FIELDS = ["event_id", "frame_idx", "timestamp_s", "event_type", "speed_kmh", "placement_norm", "impact_px"]


class LiveSession:
    def __init__(
        self,
        store: SessionStore,
        session_id: str,
        source: Union[int, str],
        backend: Optional[str] = None,
        resolution: Optional[Tuple[int, int]] = None,
        inference_downscale: Optional[int] = 640,
        jpeg_quality: int = 75,
    ) -> None:
        self.store = store
        self.session_id = session_id
        self.dir = store.dir_for(session_id)
        meta = store.read_meta(session_id) or {}
        self.sport: str = meta["sport"]
        self.source = source
        self.backend = backend
        self.resolution = resolution
        self.inference_downscale = inference_downscale
        self.jpeg_quality = jpeg_quality

        self.config = load_sport_config(self.sport)
        self.analyzer = None
        self.analysis_fps: float = 0.0
        self.camera_fps: float = 0.0

        self._grabber: Optional[FrameGrabber] = None
        self._worker: Optional[InferenceWorker] = None
        self._pose: Optional[PoseEstimator] = None
        self._loop: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition()

        self._raw_writer = None
        self._ann_writer = None
        self._ann_size: Optional[Tuple[int, int]] = None
        self._frame_logs: List[Dict[str, Any]] = []
        self._latest_jpeg: Optional[bytes] = None
        self._jpeg_seq = 0
        self.latest_telemetry: Dict[str, Any] = {}
        self.frames_analysed = 0
        self.raw_frames = 0
        self.started_at: Optional[float] = None
        self.error: Optional[str] = None
        self.state = "starting"

    # ------------------------------------------------------------------ raw recording
    def _on_raw_frame(self, frame: np.ndarray) -> None:
        if self._stop.is_set():
            return
        if self._raw_writer is None:
            h, w = frame.shape[:2]
            fps = self._grabber.fps if self._grabber and self._grabber.fps > 1 else 30.0
            self._raw_writer = _open_video_writer(self.dir / "raw.mp4", fps, w - (w % 2), h - (h % 2))
        h, w = frame.shape[:2]
        if w % 2 or h % 2:
            frame = frame[: h - (h % 2), : w - (w % 2)]
        self._raw_writer.write(frame)
        self.raw_frames += 1

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._loop = threading.Thread(target=self._run, daemon=True, name=f"live-{self.session_id}")
        self._loop.start()

    def _build_analyzer(self, width: int, height: int) -> None:
        self.analyzer = SportRegistry.create(
            name=self.sport, config=self.config, fps=self.analysis_fps, width=width, height=height
        )

    def _run(self) -> None:
        try:
            self.store.update_meta(self.session_id, status="live", progress=0.0)
            self._grabber = FrameGrabber(
                source=self.source,
                resolution=self.resolution,
                use_avfoundation=(platform.system() == "Darwin"),
                frame_callback=self._on_raw_frame,
            )
            self._grabber.start()
            if not self._grabber.wait_ready(timeout=10.0) or self._grabber._cap is None or not self._grabber._cap.isOpened():
                raise RuntimeError(
                    f"Could not open camera {self.source}. Check the camera is connected and that "
                    "your terminal has Camera permission (System Settings > Privacy & Security > Camera)."
                )
            self.camera_fps = float(self._grabber.fps or 30.0)
            width, height = self._grabber.width, self._grabber.height

            detector = create_detector(config=self.config, sport=self.sport, backend_override=self.backend)
            pose_cfg = self.config.get("pose", {})
            is_mock = (self.backend or self.config.get("detector", {}).get("backend", "")) == "mock"
            self._pose = PoseEstimator(
                enabled=bool(pose_cfg.get("enabled", True)),
                min_detection_confidence=float(pose_cfg.get("min_detection_confidence", 0.5)),
                min_tracking_confidence=float(pose_cfg.get("min_tracking_confidence", 0.5)),
                mock_mode=is_mock,
            )
            self._worker = InferenceWorker(
                input_queue=self._grabber.queue,
                detector=detector,
                pose_estimator=self._pose,
                fps=self.camera_fps,
                width=width,
                height=height,
                inference_downscale=self.inference_downscale,
            )
            self._worker.start()

            self.state = "calibrating"
            self.analysis_fps = measure_effective_fps(self._worker.result_queue, self.camera_fps)
            self._build_analyzer(width, height)
            self.store.update_meta(
                self.session_id, camera_fps=round(self.camera_fps, 2), analysis_fps=round(self.analysis_fps, 2)
            )
            self.state = "live"
            self.started_at = time.time()

            while not self._stop.is_set():
                try:
                    result = self._worker.result_queue.get(timeout=0.1)
                except Empty:
                    if self._grabber.eof:
                        break  # replaying a file and it ended
                    continue
                self._process(result.frame, result.ctx)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.state = "failed"
        finally:
            self._shutdown_threads()

    def _process(self, frame: np.ndarray, ctx) -> None:
        # Number frames by their position in annotated.mp4 (warm-up frames are not
        # recorded), so event timestamps line up with the recorded video.
        ctx.frame_idx = self.frames_analysed
        ctx.fps = self.analysis_fps
        with self._lock:
            analyzer = self.analyzer
            telemetry = analyzer.process_frame(frame, ctx)
            rendered = analyzer.render_frame(frame, ctx, telemetry)

        if self._ann_writer is None:
            rh, rw = rendered.shape[:2]
            self._ann_size = (rw - (rw % 2), rh - (rh % 2))
            self._ann_writer = _open_video_writer(self.dir / "annotated.mp4", self.analysis_fps, *self._ann_size)
        if (rendered.shape[1], rendered.shape[0]) != self._ann_size:
            rendered = cv2.resize(rendered, self._ann_size)
        self._ann_writer.write(rendered)

        self.frames_analysed += 1
        self._frame_logs.append({"frame_idx": ctx.frame_idx, "t": round(time.time() - (self.started_at or time.time()), 3), **telemetry})
        self.latest_telemetry = telemetry

        ok, buf = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            with self._frame_cond:
                self._latest_jpeg = buf.tobytes()
                self._jpeg_seq += 1
                self._frame_cond.notify_all()

    def _shutdown_threads(self) -> None:
        if self._grabber:
            self._grabber.stop()
        if self._worker:
            self._worker.stop()
        if self._grabber:
            self._grabber.join(timeout=3.0)
        if self._worker:
            self._worker.join(timeout=3.0)
        if self._pose:
            self._pose.close()

    def reset_stats(self) -> None:
        """Start counting from zero again (recording continues)."""
        if self.analyzer is None:
            return
        with self._lock:
            self._build_analyzer(self.analyzer.width, self.analyzer.height)

    def stop(self, notes: Optional[str] = None) -> Dict[str, Any]:
        """Stop the session, write all outputs, and post-process in the background."""
        self._stop.set()
        if self._loop:
            self._loop.join(timeout=10.0)
        if self._raw_writer is not None:
            self._raw_writer.release()
            self._raw_writer = None
        if self._ann_writer is not None:
            self._ann_writer.release()
            self._ann_writer = None
        with self._frame_cond:
            self._frame_cond.notify_all()

        if self.error and self.analyzer is None:
            return self.store.update_meta(self.session_id, status="failed", error=self.error)

        summary: Dict[str, Any] = self.analyzer.get_summary() if self.analyzer else {"sport": self.sport}
        summary.update(
            {
                "camera_source": str(self.source),
                "camera_fps": round(self.camera_fps, 2),
                "analysis_fps": round(self.analysis_fps, 2),
                "processed_frames": self.frames_analysed,
                "raw_frames": self.raw_frames,
                "duration_s": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
            }
        )
        events = [e.to_dict() for e in self.analyzer.events] if self.analyzer else []
        (self.dir / "annotated.json").write_text(
            json.dumps({"summary": summary, "events": events}, indent=2, default=str), encoding="utf-8"
        )
        with (self.dir / "annotated_events.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=EVENT_FIELDS)
            w.writeheader()
            for ev in events:
                w.writerow({k: ev.get(k) for k in EVENT_FIELDS})
        (self.dir / "annotated_frames.json").write_text(json.dumps(self._frame_logs, default=str), encoding="utf-8")

        meta = self.store.update_meta(self.session_id, status="reporting", progress=0.95, error=self.error)

        def _post() -> None:
            finalize_session(self.store, self.session_id, notes=notes)
            self.store.update_meta(self.session_id, status="done", progress=1.0)

        threading.Thread(target=_post, daemon=True, name=f"finalize-{self.session_id}").start()
        return meta

    # ------------------------------------------------------------------ streaming
    def status(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "sport": self.sport,
            "state": self.state,
            "error": self.error,
            "camera_fps": round(self.camera_fps, 1),
            "analysis_fps": round(self.analysis_fps, 1),
            "frames_analysed": self.frames_analysed,
            "raw_frames": self.raw_frames,
            "elapsed_s": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
            "telemetry": self.latest_telemetry,
        }

    def mjpeg_frames(self):
        """Generator of multipart MJPEG chunks for a StreamingResponse."""
        last = -1
        while not self._stop.is_set():
            with self._frame_cond:
                self._frame_cond.wait_for(lambda: self._jpeg_seq != last or self._stop.is_set(), timeout=1.0)
                if self._stop.is_set():
                    break
                if self._jpeg_seq == last or self._latest_jpeg is None:
                    continue
                last = self._jpeg_seq
                jpeg = self._latest_jpeg
            yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
