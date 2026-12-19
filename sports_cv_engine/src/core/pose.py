"""MediaPipe Pose estimation wrapper (Tasks API + legacy solutions) with player-crop & smoothing."""

from __future__ import annotations

import math
import os
import urllib.request
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .types import JointAngles, PoseResult

# Standard MediaPipe 33-landmark indices used across sports biomechanics
LANDMARK_INDICES: Dict[str, int] = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

SKELETON_CONNECTIONS = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]

_POSE_MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
}


def _ensure_pose_task_model(variant: str = "lite") -> Optional[Path]:
    """Return path to cached MediaPipe PoseLandmarker .task file, downloading if needed."""
    env_path = os.getenv("SPORTS_CV_POSE_MODEL", "").strip()
    if env_path and Path(env_path).exists():
        return Path(env_path)

    cache_dir = Path.home() / ".cache" / "sports_cv_engine"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / f"pose_landmarker_{variant}.task"
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path

    url = _POSE_MODEL_URLS.get(variant, _POSE_MODEL_URLS["lite"])
    # Download to a temp name first so an interrupted download never leaves a
    # truncated model file that looks valid on the next run.
    tmp_path = model_path.with_suffix(".task.part")
    try:
        urllib.request.urlretrieve(url, str(tmp_path))
        tmp_path.replace(model_path)
        return model_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return None


def _segment_angle_from_vertical(
    p_top: Tuple[float, float], p_bottom: Tuple[float, float]
) -> float:
    """Signed angle in degrees of vector (p_top -> p_bottom) relative to downward vertical."""
    dx = p_bottom[0] - p_top[0]
    dy = p_bottom[1] - p_top[1]
    return math.degrees(math.atan2(dx, max(1e-6, dy)))


def _three_point_angle(
    a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]
) -> float:
    """Interior angle ABC in degrees."""
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    mag = math.hypot(bax, bay) * math.hypot(bcx, bcy)
    if mag < 1e-6:
        return 0.0
    cos_val = max(-1.0, min(1.0, (bax * bcx + bay * bcy) / mag))
    return math.degrees(math.acos(cos_val))


def compute_joint_angles(landmarks_px: Dict[str, Tuple[float, float, float]]) -> JointAngles:
    """Compute coaching joint angles matching the reference soccer & tennis HUDs."""

    def pt(name: str) -> Optional[Tuple[float, float]]:
        lm = landmarks_px.get(name)
        if lm is None or lm[2] < 0.25:
            return None
        return (lm[0], lm[1])

    angles = JointAngles()

    ls, rs = pt("left_shoulder"), pt("right_shoulder")
    le, re = pt("left_elbow"), pt("right_elbow")
    lw, rw = pt("left_wrist"), pt("right_wrist")
    lh, rh = pt("left_hip"), pt("right_hip")
    lk, rk = pt("left_knee"), pt("right_knee")
    la, ra = pt("left_ankle"), pt("right_ankle")

    if ls and lh:
        angles.shoulder_to_hip_left = round(_segment_angle_from_vertical(ls, lh), 1)
    if rs and rh:
        angles.shoulder_to_hip_right = round(_segment_angle_from_vertical(rs, rh), 1)
    if lh and lk:
        angles.hip_to_knee_left = round(abs(_segment_angle_from_vertical(lh, lk)), 1)
    if rh and rk:
        angles.hip_to_knee_right = round(abs(_segment_angle_from_vertical(rh, rk)), 1)
    if lk and la:
        angles.knee_to_ankle_left = round(abs(_segment_angle_from_vertical(lk, la)), 1)
    if rk and ra:
        angles.knee_to_ankle_right = round(abs(_segment_angle_from_vertical(rk, ra)), 1)
    if ls and le and lw:
        angles.elbow_left = round(_three_point_angle(ls, le, lw), 1)
    if rs and re and rw:
        angles.elbow_right = round(_three_point_angle(rs, re, rw), 1)

    return angles


class PoseEstimator:
    """MediaPipe Pose wrapper supporting MediaPipe 1.x Tasks API, legacy solutions, player cropping, and EMA smoothing."""

    def __init__(
        self,
        enabled: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        mock_mode: bool = False,
        smooth_alpha: float = 0.6,
        model_variant: str = "lite",
    ) -> None:
        self.enabled = enabled
        self.mock_mode = mock_mode
        self.smooth_alpha = smooth_alpha
        self._legacy_pose = None
        self._task_landmarker = None
        self._mp = None
        self._prev_landmarks: Optional[Dict[str, Tuple[float, float, float]]] = None

        if not enabled or mock_mode:
            return

        try:
            import mediapipe as mp

            self._mp = mp

            # 1. Legacy MediaPipe (< 0.10.20)
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
                self._legacy_pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    smooth_landmarks=True,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
                return

            # 2. Modern MediaPipe Tasks API (1.x+)
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision

            model_path = _ensure_pose_task_model(model_variant)
            if model_path is not None and model_path.exists():
                options = vision.PoseLandmarkerOptions(
                    base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
                    running_mode=vision.VisionTaskRunningMode.IMAGE,
                    num_poses=1,
                    min_pose_detection_confidence=min_detection_confidence,
                    min_pose_presence_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
                self._task_landmarker = vision.PoseLandmarker.create_from_options(options)
        except Exception as exc:
            self._legacy_pose = None
            self._task_landmarker = None
            warnings.warn(f"MediaPipe pose could not be started ({exc}); pose and form analysis are off.")
            return

        if self._legacy_pose is None and self._task_landmarker is None:
            # Usually the pose model download failed (offline, or blocked by a proxy).
            warnings.warn(
                "MediaPipe pose model is unavailable, so pose and form analysis are off. "
                "Download pose_landmarker_lite.task and point SPORTS_CV_POSE_MODEL at it."
            )

    def _smooth_landmarks(
        self, raw: Dict[str, Tuple[float, float, float]]
    ) -> Dict[str, Tuple[float, float, float]]:
        if self._prev_landmarks is None or self.smooth_alpha >= 0.99:
            self._prev_landmarks = raw
            return raw

        a = self.smooth_alpha
        smoothed: Dict[str, Tuple[float, float, float]] = {}
        for name, (x, y, vis) in raw.items():
            prev = self._prev_landmarks.get(name)
            if prev is not None and prev[2] >= 0.25 and vis >= 0.25:
                sx = a * x + (1.0 - a) * prev[0]
                sy = a * y + (1.0 - a) * prev[1]
                smoothed[name] = (sx, sy, vis)
            else:
                smoothed[name] = (x, y, vis)
        self._prev_landmarks = smoothed
        return smoothed

    def estimate(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int = 0,
        player_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> PoseResult:
        if not self.enabled:
            return PoseResult()

        h, w = frame_bgr.shape[:2]

        if self.mock_mode:
            return self._synthetic_pose(w, h, frame_idx)

        if self._legacy_pose is None and self._task_landmarker is None:
            return PoseResult()

        # Crop around detected player if they occupy < 65% of the frame (boosts accuracy on wide shots)
        crop_x1, crop_y1 = 0, 0
        roi_bgr = frame_bgr
        if player_bbox is not None:
            px1, py1, px2, py2 = player_bbox
            pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
            if ph < h * 0.65 or pw < w * 0.65:
                pad_x = pw * 0.35
                pad_y = ph * 0.25
                cx1 = max(0, int(px1 - pad_x))
                cy1 = max(0, int(py1 - pad_y))
                cx2 = min(w, int(px2 + pad_x))
                cy2 = min(h, int(py2 + pad_y))
                if (cx2 - cx1) >= 48 and (cy2 - cy1) >= 48:
                    crop_x1, crop_y1 = cx1, cy1
                    roi_bgr = frame_bgr[cy1:cy2, cx1:cx2]

        rh, rw = roi_bgr.shape[:2]
        rgb = np.ascontiguousarray(roi_bgr[:, :, ::-1])

        landmarks_px: Dict[str, Tuple[float, float, float]] = {}
        world_lm: Dict[str, Tuple[float, float, float]] = {}

        if self._task_landmarker is not None and self._mp is not None:
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = self._task_landmarker.detect(mp_img)
            if not result.pose_landmarks:
                self._prev_landmarks = None
                return PoseResult()
            lms = result.pose_landmarks[0]
            for name, idx in LANDMARK_INDICES.items():
                lm = lms[idx]
                raw_vis = getattr(lm, "visibility", None)
                vis = 1.0 if raw_vis is None else float(raw_vis)
                landmarks_px[name] = (crop_x1 + lm.x * rw, crop_y1 + lm.y * rh, vis)
            if result.pose_world_landmarks:
                wlms = result.pose_world_landmarks[0]
                for name, idx in LANDMARK_INDICES.items():
                    wlm = wlms[idx]
                    world_lm[name] = (float(wlm.x), float(wlm.y), float(wlm.z))
        elif self._legacy_pose is not None:
            results = self._legacy_pose.process(rgb)
            if not results.pose_landmarks:
                self._prev_landmarks = None
                return PoseResult()
            for name, idx in LANDMARK_INDICES.items():
                lm = results.pose_landmarks.landmark[idx]
                landmarks_px[name] = (crop_x1 + lm.x * rw, crop_y1 + lm.y * rh, float(lm.visibility))
            if results.pose_world_landmarks:
                for name, idx in LANDMARK_INDICES.items():
                    wlm = results.pose_world_landmarks.landmark[idx]
                    world_lm[name] = (float(wlm.x), float(wlm.y), float(wlm.z))

        landmarks_px = self._smooth_landmarks(landmarks_px)
        return PoseResult(
            landmarks_px=landmarks_px,
            world_landmarks=world_lm,
            joint_angles=compute_joint_angles(landmarks_px),
        )

    def _synthetic_pose(self, w: int, h: int, frame_idx: int) -> PoseResult:
        """Generates a realistic moving skeleton for offline smoke tests."""
        swing = math.sin(frame_idx * 0.25)
        cx, cy = w * 0.78, h * 0.36
        lm = {
            "nose": (cx, cy - h * 0.10, 0.99),
            "left_shoulder": (cx - w * 0.03, cy - h * 0.05, 0.99),
            "right_shoulder": (cx + w * 0.03, cy - h * 0.05, 0.99),
            "left_elbow": (cx - w * 0.05, cy, 0.98),
            "right_elbow": (cx + w * (0.05 + 0.03 * swing), cy + h * 0.01, 0.98),
            "left_wrist": (cx - w * 0.06, cy + h * 0.04, 0.98),
            "right_wrist": (cx + w * (0.08 * swing), cy + h * 0.03, 0.98),
            "left_hip": (cx - w * 0.025, cy + h * 0.06, 0.99),
            "right_hip": (cx + w * 0.025, cy + h * 0.06, 0.99),
            "left_knee": (cx - w * 0.035, cy + h * 0.14, 0.99),
            "right_knee": (cx + w * 0.04, cy + h * 0.14, 0.99),
            "left_ankle": (cx - w * 0.04, cy + h * 0.22, 0.99),
            "right_ankle": (cx + w * 0.055, cy + h * 0.22, 0.99),
        }
        return PoseResult(landmarks_px=lm, joint_angles=compute_joint_angles(lm))

    def close(self) -> None:
        if self._legacy_pose is not None:
            self._legacy_pose.close()
        if self._task_landmarker is not None:
            self._task_landmarker.close()
