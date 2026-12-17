"""Threaded live-camera pipeline: decoupled capture → inference → HUD rendering.

Designed for smooth real-time coaching on macOS with MacBook webcam or
iPhone Continuity Camera (shows up as AVFoundation source index 1).

Architecture
------------
┌──────────────┐    maxsize=1     ┌──────────────┐    maxsize=1     ┌──────────────┐
│ FrameGrabber │ ──── queue ────▶ │  Inference    │ ──── queue ────▶ │  Render /     │
│   (thread)   │   newest only    │  Worker       │   newest only    │  Display      │
│              │                  │   (thread)    │                  │  (main loop)  │
└──────────────┘                  └──────────────┘                  └──────────────┘
                                                                     ▲  hotkeys
                                                                     │  q = quit
                                                                     │  r = reset
                                                                     │  space = freeze
                                                                     │  s = snapshot
                                                                     │  v = record
"""

from __future__ import annotations

import csv
import json
import platform
import threading
import time
from collections import deque
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .base_sport import SportRegistry
from .detector import BaseDetector, create_detector
from .pose import PoseEstimator
from .types import FrameContext


def list_available_cameras(max_index: int = 5) -> List[Dict[str, Any]]:
    """Probe camera indices 0..max_index-1 and return opened camera details."""
    use_avf = platform.system() == "Darwin"
    cameras: List[Dict[str, Any]] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION) if use_avf else cv2.VideoCapture(idx)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cameras.append({"index": idx, "width": w, "height": h, "fps": round(fps, 1)})
            cap.release()
    return cameras


# ---------------------------------------------------------------------------
# Thread-safe frame grabber
# ---------------------------------------------------------------------------

class FrameGrabber(threading.Thread):
    """Producer thread: reads camera frames as fast as possible, keeping only the newest.

    Uses a maxsize=1 queue so the consumer always gets the most recent frame
    and camera frames never pile up (critical for real-time coaching).
    """

    def __init__(
        self,
        source: "int | str",
        resolution: Optional[Tuple[int, int]] = None,
        use_avfoundation: bool = True,
        frame_callback: Optional[Callable[[np.ndarray], None]] = None,
    ) -> None:
        super().__init__(daemon=True, name="FrameGrabber")
        self.frame_callback = frame_callback
        self._pace_to_fps = False
        self.eof = False
        self.source = source
        self.resolution = resolution
        self.use_avfoundation = use_avfoundation and platform.system() == "Darwin"
        self.queue: Queue[np.ndarray] = Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._cap: Optional[cv2.VideoCapture] = None
        self.fps: float = 30.0
        self.width: int = 640
        self.height: int = 480
        self._ready = threading.Event()

    def run(self) -> None:
        # A file path lets you replay a recorded clip as if it were a live camera
        # (paced at the clip's frame rate) - handy for testing without a camera.
        if isinstance(self.source, str):
            self._cap = cv2.VideoCapture(self.source)
            self._pace_to_fps = True
        # On macOS use AVFoundation backend for Continuity Camera support
        elif self.use_avfoundation:
            self._cap = cv2.VideoCapture(self.source, cv2.CAP_AVFOUNDATION)
        else:
            self._cap = cv2.VideoCapture(self.source)

        if not self._cap.isOpened():
            print(f"[FrameGrabber] ERROR: Could not open camera source {self.source}")
            self._ready.set()
            return

        # Set resolution if requested (e.g. 1920x1080 for iPhone)
        if self.resolution:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])

        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._ready.set()

        next_due = time.perf_counter()
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok:
                if self._pace_to_fps:
                    self.eof = True
                    time.sleep(0.05)
                else:
                    time.sleep(0.001)
                continue
            if self._pace_to_fps:
                next_due += 1.0 / max(1.0, self.fps)
                delay = next_due - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)

            if self.frame_callback is not None:
                try:
                    self.frame_callback(frame)
                except Exception as exc:  # never let a recorder error kill capture
                    print(f"[FrameGrabber] frame_callback error: {exc}")

            # Non-blocking put — if queue is full, discard old frame and replace
            try:
                self.queue.put_nowait(frame)
            except Full:
                try:
                    self.queue.get_nowait()  # discard stale frame
                except Empty:
                    pass
                try:
                    self.queue.put_nowait(frame)
                except Full:
                    pass

        self._cap.release()

    def wait_ready(self, timeout: float = 10.0) -> bool:
        return self._ready.wait(timeout=timeout)

    def stop(self) -> None:
        self._stop_event.set()


# ---------------------------------------------------------------------------
# Inference worker thread
# ---------------------------------------------------------------------------

class _InferenceResult:
    """Container for one frame's inference outputs."""
    __slots__ = ("frame", "ctx", "frame_idx")

    def __init__(self, frame: np.ndarray, ctx: FrameContext, frame_idx: int) -> None:
        self.frame = frame
        self.ctx = ctx
        self.frame_idx = frame_idx


class InferenceWorker(threading.Thread):
    """Consumer/producer thread: pulls newest camera frame, runs detection + pose,
    and publishes results for the render loop.
    """

    def __init__(
        self,
        input_queue: Queue[np.ndarray],
        detector: BaseDetector,
        pose_estimator: PoseEstimator,
        fps: float,
        width: int,
        height: int,
        inference_downscale: Optional[int] = None,
    ) -> None:
        super().__init__(daemon=True, name="InferenceWorker")
        self.input_queue = input_queue
        self.detector = detector
        self.pose_estimator = pose_estimator
        self.fps = fps
        self.width = width
        self.height = height
        self.inference_downscale = inference_downscale

        self.result_queue: Queue[_InferenceResult] = Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._frame_idx = 0
        self.inference_ms: float = 0.0  # latest inference latency

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self.input_queue.get(timeout=0.05)
            except Empty:
                continue

            t0 = time.perf_counter()

            # Optionally downscale for faster inference
            if self.inference_downscale and frame.shape[1] > self.inference_downscale:
                scale = self.inference_downscale / frame.shape[1]
                small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            else:
                small = frame
                scale = 1.0

            detections = self.detector.detect(small)

            # Scale detections back to original resolution
            if scale != 1.0:
                inv = 1.0 / scale
                for det in detections:
                    x1, y1, x2, y2 = det.bbox
                    det.bbox = (x1 * inv, y1 * inv, x2 * inv, y2 * inv)

            # Pose on downscaled frame with player-crop + landmark upscaling
            players = [d for d in detections if d.label == "player"]
            player_bbox = max(players, key=lambda d: d.width * d.height * d.confidence).bbox if players else None
            pose = self.pose_estimator.estimate(small, frame_idx=self._frame_idx, player_bbox=player_bbox)
            if scale != 1.0 and pose.detected:
                inv = 1.0 / scale
                scaled_lm = {}
                for name, (x, y, vis) in pose.landmarks_px.items():
                    scaled_lm[name] = (x * inv, y * inv, vis)
                pose.landmarks_px = scaled_lm
                # Recompute angles on upscaled landmarks
                from .pose import compute_joint_angles
                pose.joint_angles = compute_joint_angles(scaled_lm)

            ctx = FrameContext(
                frame_idx=self._frame_idx,
                total_frames=0,  # live mode: unknown
                fps=self.fps,
                width=frame.shape[1],
                height=frame.shape[0],
                detections=detections,
                pose=pose,
            )

            result = _InferenceResult(frame=frame, ctx=ctx, frame_idx=self._frame_idx)
            self.inference_ms = (time.perf_counter() - t0) * 1000.0
            self._frame_idx += 1

            # Non-blocking put — replace stale result
            try:
                self.result_queue.put_nowait(result)
            except Full:
                try:
                    self.result_queue.get_nowait()
                except Empty:
                    pass
                try:
                    self.result_queue.put_nowait(result)
                except Full:
                    pass

    def stop(self) -> None:
        self._stop_event.set()


# ---------------------------------------------------------------------------
# Live pipeline with hotkeys and session recording
# ---------------------------------------------------------------------------

def measure_effective_fps(
    result_queue: "Queue[_InferenceResult]",
    camera_fps: float,
    warmup_results: int = 12,
    timeout_s: float = 15.0,
) -> float:
    """Measure how many frames per second the inference worker actually delivers.

    The analyzers convert pixel motion per *processed* frame into km/h using the fps
    they are given. In live mode the worker drops frames whenever inference is slower
    than the camera, so passing the camera fps makes every speed wrong by the ratio
    camera_fps / processed_fps. This measures the real processed rate during a short
    warm-up so analyzers (and recordings of the overlaid video) use the true rate.
    """
    stamps: List[float] = []
    deadline = time.perf_counter() + timeout_s
    while len(stamps) < warmup_results and time.perf_counter() < deadline:
        try:
            result_queue.get(timeout=0.5)
        except Empty:
            continue
        stamps.append(time.perf_counter())
    if len(stamps) < 3:
        return float(camera_fps)
    measured = (len(stamps) - 1) / max(1e-3, stamps[-1] - stamps[0])
    return float(max(1.0, min(measured, camera_fps or measured)))


class LivePipeline:
    """Real-time camera → inference → HUD rendering pipeline with hotkeys.

    Hotkeys (in the OpenCV window):
        q       quit
        r       reset all sport stats
        SPACE   freeze / unfreeze the contact-pose snapshot
        s       save a PNG screenshot of the current HUD frame
        v       start / stop recording an annotated MP4 + JSON/CSV telemetry

    Parameters
    ----------
    sport : str
        Registered sport plugin name (tennis, soccer, basketball, cricket, badminton).
    config : dict
        YAML config for the sport.
    source : int
        Camera index: 0 = built-in webcam, 1 = iPhone Continuity Camera.
    resolution : tuple[int, int] | None
        Requested camera resolution, e.g. (1920, 1080).
    inference_downscale : int | None
        Width to downscale frames for inference (e.g. 640). None = full resolution.
    output_dir : str | Path
        Directory for snapshots, recordings, and telemetry exports.
    backend_override : str | None
        Override detector backend for live mode (e.g. 'rfdetr' for local inference).
    model_id_override : str | None
        Override Roboflow model ID.
    """

    def __init__(
        self,
        sport: str,
        config: Dict[str, Any],
        source: int = 0,
        resolution: Optional[Tuple[int, int]] = None,
        inference_downscale: Optional[int] = None,
        output_dir: str | Path = "outputs/live",
        backend_override: Optional[str] = None,
        model_id_override: Optional[str] = None,
    ) -> None:
        self.sport = sport.lower()
        self.config = config
        self.source = source
        self.resolution = resolution
        self.inference_downscale = inference_downscale
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.backend_override = backend_override
        self.model_id_override = model_id_override

        # State
        self._recording = False
        self._video_writer: Optional[cv2.VideoWriter] = None
        self._record_path: Optional[Path] = None
        self._frame_logs: List[Dict[str, Any]] = []
        self._pose_frozen = False
        self._frozen_pose = None
        self._snapshot_counter = 0
        self._record_counter = 0

    def run(self) -> Dict[str, Any]:
        """Main entry point — blocks until the user presses 'q'."""

        # 1. Start camera capture thread
        grabber = FrameGrabber(
            source=self.source,
            resolution=self.resolution,
            use_avfoundation=(platform.system() == "Darwin"),
        )
        grabber.start()
        if not grabber.wait_ready(timeout=10.0):
            raise RuntimeError(f"Camera source {self.source} did not become ready in 10s")

        if grabber._cap is None or not grabber._cap.isOpened():
            raise RuntimeError(
                f"Could not open camera source {self.source}. "
                "Ensure the camera is connected. For iPhone Continuity Camera, "
                "both devices must be signed into the same Apple ID."
            )

        fps = grabber.fps
        width = grabber.width
        height = grabber.height
        print(f"[LivePipeline] Camera opened: {width}×{height} @ {fps:.1f} FPS "
              f"(source={self.source})")

        # 2. Create detector, pose estimator, sport analyzer
        detector = create_detector(
            config=self.config,
            sport=self.sport,
            backend_override=self.backend_override,
            model_id_override=self.model_id_override,
        )

        pose_cfg = self.config.get("pose", {})
        is_mock = (self.backend_override or self.config.get("detector", {}).get("backend", "")) == "mock"
        pose_estimator = PoseEstimator(
            enabled=bool(pose_cfg.get("enabled", True)),
            min_detection_confidence=float(pose_cfg.get("min_detection_confidence", 0.5)),
            min_tracking_confidence=float(pose_cfg.get("min_tracking_confidence", 0.5)),
            mock_mode=is_mock,
        )

        # 3. Start inference worker thread
        worker = InferenceWorker(
            input_queue=grabber.queue,
            detector=detector,
            pose_estimator=pose_estimator,
            fps=fps,
            width=width,
            height=height,
            inference_downscale=self.inference_downscale,
        )
        worker.start()

        # Analyzers must use the rate at which frames are actually analysed, not the
        # camera rate (see measure_effective_fps).
        camera_fps = fps
        fps = measure_effective_fps(worker.result_queue, camera_fps)
        print(f"[LivePipeline] Analysing at {fps:.1f} FPS (camera {camera_fps:.1f} FPS)")
        analyzer = SportRegistry.create(
            name=self.sport,
            config=self.config,
            fps=fps,
            width=width,
            height=height,
        )

        # 4. Main render + display loop (runs on main thread for cv2.imshow)
        window_name = f"Sports CV Engine — {self.sport.title()} [LIVE]"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        last_result: Optional[_InferenceResult] = None
        last_processed_idx = -1
        last_rendered: Optional[np.ndarray] = None
        last_ctx: Optional[FrameContext] = None
        display_fps_timer = time.perf_counter()
        display_frame_count = 0
        display_fps = 0.0
        total_frames = 0

        try:
            while True:
                # Poll for a new inference result without blocking hotkeys
                got_new_result = False
                try:
                    last_result = worker.result_queue.get(timeout=0.016)
                    got_new_result = last_result.frame_idx != last_processed_idx
                except Empty:
                    pass

                if got_new_result and last_result is not None:
                    last_processed_idx = last_result.frame_idx
                    frame = last_result.frame
                    ctx = last_result.ctx

                    # Apply pose freeze if active
                    if self._pose_frozen and self._frozen_pose is not None:
                        ctx = FrameContext(
                            frame_idx=ctx.frame_idx,
                            total_frames=ctx.total_frames,
                            fps=ctx.fps,
                            width=ctx.width,
                            height=ctx.height,
                            detections=ctx.detections,
                            pose=self._frozen_pose,
                        )
                    last_ctx = ctx

                    # Run sport analytics & HUD rendering strictly once per unique frame
                    telemetry = analyzer.process_frame(frame, ctx)
                    rendered = analyzer.render_frame(frame, ctx, telemetry)

                    # Overlay live stats bar at top of rendered frame
                    rendered = self._draw_live_overlay(
                        rendered, display_fps, worker.inference_ms,
                        total_frames, self._recording, self._pose_frozen,
                    )
                    last_rendered = rendered

                    cv2.imshow(window_name, rendered)
                    total_frames += 1

                    if self._recording and self._video_writer is not None:
                        self._video_writer.write(rendered)
                        self._frame_logs.append({"frame_idx": total_frames, **telemetry})

                    display_frame_count += 1
                    elapsed = time.perf_counter() - display_fps_timer
                    if elapsed >= 1.0:
                        display_fps = display_frame_count / elapsed
                        display_frame_count = 0
                        display_fps_timer = time.perf_counter()

                # Keep OpenCV event loop and hotkeys responsive even between detections
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    self._handle_reset(analyzer, fps, width, height)
                elif key == ord(" ") and last_ctx is not None:
                    self._handle_freeze_pose(last_ctx)
                elif key == ord("s") and last_rendered is not None:
                    self._handle_snapshot(last_rendered)
                elif key == ord("v") and last_rendered is not None:
                    self._handle_record_toggle(last_rendered, analyzer, fps)

        finally:
            # Clean shutdown
            grabber.stop()
            worker.stop()
            grabber.join(timeout=3.0)
            worker.join(timeout=3.0)
            pose_estimator.close()
            cv2.destroyAllWindows()

            # Finalize any active recording
            if self._recording:
                self._finalize_recording(analyzer)

        summary = analyzer.get_summary()
        summary["total_live_frames"] = total_frames
        summary["camera_source"] = self.source
        return summary

    # -----------------------------------------------------------------------
    # Hotkey handlers
    # -----------------------------------------------------------------------

    def _handle_reset(self, analyzer, fps: float, width: int, height: int) -> None:
        """Reset sport analyzer stats (r key)."""
        new_analyzer = SportRegistry.create(
            name=self.sport,
            config=self.config,
            fps=fps,
            width=width,
            height=height,
        )
        # Copy the new analyzer's state into the existing reference
        analyzer.__dict__.update(new_analyzer.__dict__)
        print("[LivePipeline] Stats reset")

    def _handle_freeze_pose(self, ctx: FrameContext) -> None:
        """Toggle pose freeze (space key)."""
        self._pose_frozen = not self._pose_frozen
        if self._pose_frozen:
            self._frozen_pose = ctx.pose
            print("[LivePipeline] Pose FROZEN — press SPACE to unfreeze")
        else:
            self._frozen_pose = None
            print("[LivePipeline] Pose UNFROZEN")

    def _handle_snapshot(self, rendered: np.ndarray) -> None:
        """Save a PNG snapshot (s key)."""
        self._snapshot_counter += 1
        snap_path = self.output_dir / f"snapshot_{self.sport}_{self._snapshot_counter:04d}.png"
        cv2.imwrite(str(snap_path), rendered)
        print(f"[LivePipeline] Snapshot saved: {snap_path}")

    def _handle_record_toggle(self, rendered: np.ndarray, analyzer, fps: float) -> None:
        """Start / stop MP4 recording (v key)."""
        if not self._recording:
            self._record_counter += 1
            self._record_path = self.output_dir / f"session_{self.sport}_{self._record_counter:04d}.mp4"
            rh, rw = rendered.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._video_writer = cv2.VideoWriter(str(self._record_path), fourcc, fps, (rw, rh))
            self._frame_logs = []
            self._recording = True
            print(f"[LivePipeline] 🔴 Recording started: {self._record_path}")
        else:
            self._finalize_recording(analyzer)

    def _finalize_recording(self, analyzer) -> None:
        """Stop recording and export JSON/CSV telemetry."""
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None

        self._recording = False

        if self._record_path is not None:
            # Export JSON summary + events
            json_path = self._record_path.with_suffix(".json")
            summary = analyzer.get_summary()
            with json_path.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "summary": summary,
                        "events": [e.to_dict() for e in analyzer.events],
                    },
                    f,
                    indent=2,
                )

            # Export per-event CSV
            csv_path = self._record_path.with_name(f"{self._record_path.stem}_events.csv")
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                fieldnames = ["event_id", "frame_idx", "timestamp_s", "event_type", "speed_kmh", "placement_norm", "impact_px"]
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for ev in analyzer.events:
                    row = ev.to_dict()
                    writer.writerow({k: row.get(k) for k in fieldnames})

            # Export per-frame telemetry
            if self._frame_logs:
                telem_path = self._record_path.with_name(f"{self._record_path.stem}_telemetry.json")
                with telem_path.open("w", encoding="utf-8") as f:
                    json.dump(self._frame_logs, f, indent=2)

            print(f"[LivePipeline] ⏹ Recording stopped → {self._record_path}")
            print(f"    Telemetry: {json_path}")

    # -----------------------------------------------------------------------
    # Live overlay
    # -----------------------------------------------------------------------

    @staticmethod
    def _draw_live_overlay(
        canvas: np.ndarray,
        display_fps: float,
        inference_ms: float,
        total_frames: int,
        recording: bool,
        pose_frozen: bool,
    ) -> np.ndarray:
        """Draw a translucent status bar at the top of the rendered frame."""
        h, w = canvas.shape[:2]
        bar_h = 32

        # Semi-transparent dark bar
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)

        font = cv2.FONT_HERSHEY_SIMPLEX

        # FPS + inference latency
        fps_text = f"FPS: {display_fps:.0f}  |  Inference: {inference_ms:.0f}ms"
        cv2.putText(canvas, fps_text, (10, 22), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

        # Recording indicator
        if recording:
            cv2.circle(canvas, (w - 20, 16), 7, (0, 0, 230), -1, cv2.LINE_AA)
            cv2.putText(canvas, "REC", (w - 58, 22), font, 0.45, (0, 0, 230), 1, cv2.LINE_AA)

        # Frozen indicator
        if pose_frozen:
            cv2.putText(canvas, "POSE FROZEN", (w // 2 - 50, 22), font, 0.45, (0, 220, 255), 1, cv2.LINE_AA)

        # Hotkey hint
        hint = "q:quit  r:reset  SPACE:freeze  s:snap  v:record"
        cv2.putText(canvas, hint, (10, h - 8), font, 0.32, (140, 140, 140), 1, cv2.LINE_AA)

        return canvas
