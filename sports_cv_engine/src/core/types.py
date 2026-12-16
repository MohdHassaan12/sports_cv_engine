"""Typed data structures shared across detectors, pose estimators, trackers, and sport plugins."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Detection:
    """Single object detection in pixel coordinates."""

    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    class_id: int = -1

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def diameter_px(self) -> float:
        return 0.5 * (self.width + self.height)


@dataclass
class JointAngles:
    """Biomechanical joint angles (degrees) matching coaching HUD."""

    shoulder_to_hip_left: Optional[float] = None
    shoulder_to_hip_right: Optional[float] = None
    hip_to_knee_left: Optional[float] = None
    hip_to_knee_right: Optional[float] = None
    knee_to_ankle_left: Optional[float] = None
    knee_to_ankle_right: Optional[float] = None
    elbow_left: Optional[float] = None
    elbow_right: Optional[float] = None

    def to_dict(self) -> Dict[str, Optional[float]]:
        return {
            "shoulder_to_hip_left": self.shoulder_to_hip_left,
            "shoulder_to_hip_right": self.shoulder_to_hip_right,
            "hip_to_knee_left": self.hip_to_knee_left,
            "hip_to_knee_right": self.hip_to_knee_right,
            "knee_to_ankle_left": self.knee_to_ankle_left,
            "knee_to_ankle_right": self.knee_to_ankle_right,
            "elbow_left": self.elbow_left,
            "elbow_right": self.elbow_right,
        }


@dataclass
class PoseResult:
    """Normalized and pixel-space human pose landmarks from MediaPipe."""

    # Map of landmark name -> (x_px, y_px, visibility)
    landmarks_px: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    # Optional 3D world landmarks -> (x_m, y_m, z_m)
    world_landmarks: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    joint_angles: JointAngles = field(default_factory=JointAngles)

    @property
    def detected(self) -> bool:
        return len(self.landmarks_px) > 0


@dataclass
class BallState:
    """Filtered ball state for the current frame."""

    x: float
    y: float
    vx: float
    vy: float
    diameter_px: float
    is_predicted: bool = False
    speed_kmh: float = 0.0
    world_xyz: Optional[Tuple[float, float, float]] = None  # (X, Y, Z) in meters


@dataclass
class ShotEvent:
    """Recorded athletic event (stroke, kick, shot, bowl, etc.)."""

    event_id: int
    frame_idx: int
    timestamp_s: float
    event_type: str  # e.g. "forehand", "backhand", "shot", "goal"
    speed_kmh: float
    placement_norm: Optional[Tuple[float, float]] = None  # (u, v) in [0, 1]
    impact_px: Optional[Tuple[float, float]] = None
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "event_id": self.event_id,
            "frame_idx": self.frame_idx,
            "timestamp_s": round(self.timestamp_s, 3),
            "event_type": self.event_type,
            "speed_kmh": round(self.speed_kmh, 2),
            "placement_norm": (
                [round(self.placement_norm[0], 4), round(self.placement_norm[1], 4)]
                if self.placement_norm
                else None
            ),
            "impact_px": (
                [round(self.impact_px[0], 1), round(self.impact_px[1], 1)]
                if self.impact_px
                else None
            ),
            "metadata": self.metadata,
        }


@dataclass
class FrameContext:
    """Per-frame inputs passed into a sport analyzer."""

    frame_idx: int
    total_frames: int
    fps: float
    width: int
    height: int
    detections: List[Detection] = field(default_factory=list)
    pose: Optional[PoseResult] = None
