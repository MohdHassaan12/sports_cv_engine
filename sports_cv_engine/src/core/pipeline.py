"""End-to-end video processing pipeline: video I/O, detection, pose, sport analysis, HUD, and telemetry export."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .base_sport import SportRegistry
from .calibration import AutoScaleCalibrator
from .detector import create_detector
from .pose import PoseEstimator
from .types import Detection, FrameContext


def _sanitize_fps(raw_fps: float) -> float:
    """Guard against NaN, 0, or bogus VFR container FPS values."""
    if raw_fps is None or math.isnan(raw_fps) or raw_fps < 10.0 or raw_fps > 240.0:
        return 30.0
    return float(raw_fps)


def _open_video_writer(out_path: Path, fps: float, width: int, height: int):
    """Try QuickTime/browser-friendly H.264 ('avc1') first, then fall back to 'mp4v'."""
    import cv2

    for fourcc_str in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Failed to open VideoWriter for {out_path}")


def _pick_largest_player(detections: List[Detection]) -> Optional[Tuple[float, float, float, float]]:
    players = [d for d in detections if d.label == "player"]
    if not players:
        return None
    best = max(players, key=lambda d: (d.width * d.height) * d.confidence)
    return best.bbox


class VideoPipeline:
    """Orchestrates frame reading, inference, sport analytics, HUD rendering, and telemetry export."""

    def __init__(
        self,
        sport: str,
        config: Dict[str, Any],
        backend_override: Optional[str] = None,
        model_id_override: Optional[str] = None,
        max_width: int = 1280,
    ) -> None:
        self.sport = sport.lower()
        self.config = config
        self.backend_override = backend_override
        self.model_id_override = model_id_override
        self.max_width = max_width

    def run(
        self,
        input_path: str | Path,
        output_path: str | Path,
        max_frames: Optional[int] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Process a video file.

        progress_cb, if given, is called as progress_cb(frames_done, total_frames)
        every 15 frames (total_frames may be 0 when the container does not report it).
        """
        import cv2

        in_path = Path(input_path)
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open input video: {in_path}")

        fps = _sanitize_fps(cap.get(cv2.CAP_PROP_FPS))
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or (max_frames or 0)

        # Normalize huge 4K/2.7K videos down to max_width while preserving aspect ratio
        if self.max_width and orig_w > self.max_width:
            scale = self.max_width / float(orig_w)
            width = self.max_width
            height = int(round(orig_h * scale))
            # Ensure even dimensions for H.264 encoders
            width += width % 2
            height += height % 2
        else:
            width = orig_w + (orig_w % 2)
            height = orig_h + (orig_h % 2)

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
        analyzer = SportRegistry.create(
            name=self.sport,
            config=self.config,
            fps=fps,
            width=width,
            height=height,
        )

        cal_cfg = self.config.get("calibration", {})
        auto_cal = AutoScaleCalibrator(
            initial_ppm=float(cal_cfg.get("pixels_per_meter", 80.0)),
            ball_diameter_m=float(cal_cfg.get("ball_diameter_m", 0.067)),
        )
        user_fixed_ppm = "pixels_per_meter" in cal_cfg

        writer = None
        frame_idx = 0
        frame_logs: List[Dict[str, Any]] = []
        t_start = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if max_frames is not None and frame_idx >= max_frames:
                    break

                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

                detections = detector.detect(frame)

                # ROI zoom recovery: if ball wasn't found in full frame but tracker has an active lock
                has_ball = any(d.label == "ball" for d in detections)
                tracker = getattr(analyzer, "tracker", None)
                if not has_ball and tracker is not None and getattr(tracker, "predicted_center", None) is not None:
                    roi_ball = detector.detect_ball_in_roi(
                        frame,
                        tracker.predicted_center,
                        roi_size=320,
                        min_confidence=max(0.18, detector.confidence_threshold * 0.65),
                    )
                    if roi_ball is not None:
                        detections.append(roi_ball)

                player_bbox = _pick_largest_player(detections)

                # Auto-calibrate pixels_per_meter dynamically if not explicitly pinned in YAML
                if not user_fixed_ppm and hasattr(analyzer, "speed_est"):
                    if player_bbox is not None:
                        analyzer.speed_est.pixels_per_meter = auto_cal.update_from_player(player_bbox)

                pose = pose_estimator.estimate(frame, frame_idx=frame_idx, player_bbox=player_bbox)
                ctx = FrameContext(
                    frame_idx=frame_idx,
                    total_frames=total_frames,
                    fps=fps,
                    width=width,
                    height=height,
                    detections=detections,
                    pose=pose,
                )
                telemetry = analyzer.process_frame(frame, ctx)
                rendered = analyzer.render_frame(frame, ctx, telemetry)

                if writer is None:
                    rh, rw = rendered.shape[:2]
                    # Ensure even dimensions for H.264
                    if rw % 2 != 0 or rh % 2 != 0:
                        rw += rw % 2
                        rh += rh % 2
                        rendered = cv2.resize(rendered, (rw, rh))
                    writer = _open_video_writer(out_path, fps, rw, rh)
                elif rendered.shape[1] != rw or rendered.shape[0] != rh:
                    rendered = cv2.resize(rendered, (rw, rh))

                writer.write(rendered)
                frame_logs.append({"frame_idx": frame_idx, **telemetry})
                frame_idx += 1

                if progress_cb is not None and frame_idx % 15 == 0:
                    progress_cb(frame_idx, total_frames)

                if frame_idx % 30 == 0 and total_frames > 0:
                    elapsed = time.perf_counter() - t_start
                    proc_fps = frame_idx / max(1e-3, elapsed)
                    eta = (total_frames - frame_idx) / max(1e-3, proc_fps)
                    print(f"[{self.sport}] {frame_idx}/{total_frames} frames ({proc_fps:.1f} fps, ETA {eta:.0f}s)")
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            pose_estimator.close()

        summary = analyzer.get_summary()
        summary["input_video"] = str(in_path)
        summary["output_video"] = str(out_path)
        summary["processed_frames"] = frame_idx
        summary["fps"] = round(fps, 2)
        summary["resolution"] = f"{width}x{height}"

        json_path = out_path.with_suffix(".json")
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "summary": summary,
                    "events": [e.to_dict() for e in analyzer.events],
                },
                f,
                indent=2,
            )

        csv_path = out_path.with_name(f"{out_path.stem}_events.csv")
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            fieldnames = ["event_id", "frame_idx", "timestamp_s", "event_type", "speed_kmh", "placement_norm", "impact_px"]
            csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
            csv_writer.writeheader()
            for ev in analyzer.events:
                row = ev.to_dict()
                csv_writer.writerow({k: row.get(k) for k in fieldnames})

        frames_path = out_path.with_name(f"{out_path.stem}_frames.json")
        with frames_path.open("w", encoding="utf-8") as f:
            json.dump(frame_logs, f, default=str)

        summary["telemetry_json"] = str(json_path)
        summary["frames_json"] = str(frames_path)
        summary["events_csv"] = str(csv_path)
        return summary
