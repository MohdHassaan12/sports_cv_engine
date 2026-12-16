"""Starter plugin templates for upcoming sports: Basketball, Cricket, and Badminton.

Each plugin inherits from BaseSportAnalyzer and plugs directly into the shared
RF-DETR / Roboflow + MediaPipe Pose + Kalman Tracker + OpenCV HUD pipeline.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..core.base_sport import BaseSportAnalyzer, SportRegistry
from ..core.hud import draw_skeleton, draw_velocity_trail
from ..core.tracker import BallKalmanTracker
from ..core.types import FrameContext


class _GenericBallSportTemplate(BaseSportAnalyzer):
    """Base template for rapid prototyping of new ball/shuttle sports."""

    def __init__(self, config: Dict[str, Any], fps: float, width: int, height: int) -> None:
        super().__init__(config, fps, width, height)
        self.tracker = BallKalmanTracker(max_missing_frames=8, trail_length=20)
        self.frames_seen = 0

    def process_frame(self, frame: np.ndarray, ctx: FrameContext) -> Dict[str, Any]:
        self.frames_seen += 1
        ball_det = next((d for d in ctx.detections if d.label == "ball"), None)
        state = self.tracker.update(ball_det.center if ball_det else None, ball_det.diameter_px if ball_det else None)
        return {
            "ball_detected": state is not None and not state.is_predicted,
            "pose_detected": bool(ctx.pose and ctx.pose.detected),
        }

    def render_frame(self, frame: np.ndarray, ctx: FrameContext, telemetry: Dict[str, Any]) -> np.ndarray:
        canvas = frame.copy()
        draw_skeleton(canvas, ctx.pose)
        draw_velocity_trail(canvas, self.tracker.get_trail(), fps=ctx.fps)
        return canvas

    def get_summary(self) -> Dict[str, Any]:
        return {"sport": self.sport_name, "frames_processed": self.frames_seen, "status": "template_ready"}


@SportRegistry.register("basketball")
class BasketballAnalyzer(_GenericBallSportTemplate):
    """Planned metrics: shot release angle, arc apex height, rim make/miss, elbow flexion at release."""


@SportRegistry.register("cricket")
class CricketAnalyzer(_GenericBallSportTemplate):
    """Planned metrics: bowling speed (km/h), pitch bounce map (good/full/short length), bat swing & stance angles."""


@SportRegistry.register("badminton")
class BadmintonAnalyzer(_GenericBallSportTemplate):
    """Planned metrics: shuttle smash speed, clear/drop/smash shot classification, court landing heatmap."""
