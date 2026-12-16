"""2D Kalman Filter for smooth ball tracking, outlier gating, and missed-frame interpolation."""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np

from .types import BallState


class BallKalmanTracker:
    """Constant-velocity 2D Kalman filter with outlier gating, dropout bridging, and trail history.

    State vector: [x, y, vx, vy]^T in pixels and pixels/frame.
    """

    def __init__(
        self,
        max_missing_frames: int = 8,
        trail_length: int = 20,
        process_noise: float = 1.5,
        measurement_noise: float = 4.0,
        max_jump_px: float = 220.0,
    ) -> None:
        self.max_missing_frames = max_missing_frames
        self.trail_length = trail_length
        self.max_jump_px = max_jump_px

        self.F = np.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.Q = np.eye(4, dtype=np.float64) * process_noise
        self.R = np.eye(2, dtype=np.float64) * measurement_noise

        self.x: Optional[np.ndarray] = None
        self.P: np.ndarray = np.eye(4, dtype=np.float64) * 50.0
        self.last_diameter_px: float = 0.0
        self.missing_count: int = 0
        self.consecutive_hits: int = 0
        self.trail: Deque[Tuple[float, float, float]] = deque(maxlen=trail_length)

    def reset(self) -> None:
        self.x = None
        self.P = np.eye(4, dtype=np.float64) * 50.0
        self.last_diameter_px = 0.0
        self.missing_count = 0
        self.consecutive_hits = 0
        self.trail.clear()

    @property
    def predicted_center(self) -> Optional[Tuple[float, float]]:
        if self.x is None:
            return None
        return (float(self.x[0] + self.x[2]), float(self.x[1] + self.x[3]))

    def update(
        self,
        measurement: Optional[Tuple[float, float]],
        diameter_px: Optional[float] = None,
    ) -> Optional[BallState]:
        """Advance tracker by one frame with an optional (x, y) detection."""
        # Outlier gating: reject teleporting false positives when track is established
        if measurement is not None and self.x is not None and self.consecutive_hits >= 3:
            pred_x = float(self.x[0] + self.x[2])
            pred_y = float(self.x[1] + self.x[3])
            jump = float(np.hypot(measurement[0] - pred_x, measurement[1] - pred_y))
            gate = self.max_jump_px * (1.0 + 0.35 * self.missing_count)
            if jump > gate:
                measurement = None

        if measurement is None:
            if self.x is None:
                return None
            self.missing_count += 1
            if self.missing_count > self.max_missing_frames:
                self.reset()
                return None
            # Predict only (bridge dropped detection) with gentle velocity damping
            self.x = self.F @ self.x
            self.x[2] *= 0.94
            self.x[3] *= 0.94
            self.P = self.F @ self.P @ self.F.T + self.Q
            state = BallState(
                x=float(self.x[0]),
                y=float(self.x[1]),
                vx=float(self.x[2]),
                vy=float(self.x[3]),
                diameter_px=self.last_diameter_px,
                is_predicted=True,
            )
            self.trail.append((state.x, state.y, float(np.hypot(state.vx, state.vy))))
            return state

        mx, my = measurement
        if diameter_px is not None and diameter_px > 0:
            if self.last_diameter_px > 0:
                ratio = diameter_px / max(1.0, self.last_diameter_px)
                clamped_d = diameter_px if 0.45 <= ratio <= 2.2 else self.last_diameter_px
                self.last_diameter_px = 0.65 * clamped_d + 0.35 * self.last_diameter_px
            else:
                self.last_diameter_px = float(diameter_px)

        if self.x is None:
            self.x = np.array([mx, my, 0.0, 0.0], dtype=np.float64)
            self.P = np.eye(4, dtype=np.float64) * 25.0
            self.missing_count = 0
            self.consecutive_hits = 1
        else:
            x_pred = self.F @ self.x
            P_pred = self.F @ self.P @ self.F.T + self.Q

            z = np.array([mx, my], dtype=np.float64)
            y_res = z - (self.H @ x_pred)
            S = self.H @ P_pred @ self.H.T + self.R
            K = P_pred @ self.H.T @ np.linalg.inv(S)

            self.x = x_pred + K @ y_res
            I = np.eye(4, dtype=np.float64)
            self.P = (I - K @ self.H) @ P_pred
            self.missing_count = 0
            self.consecutive_hits += 1

        state = BallState(
            x=float(self.x[0]),
            y=float(self.x[1]),
            vx=float(self.x[2]),
            vy=float(self.x[3]),
            diameter_px=self.last_diameter_px,
            is_predicted=False,
        )
        self.trail.append((state.x, state.y, float(np.hypot(state.vx, state.vy))))
        return state

    def get_trail(self) -> List[Tuple[float, float, float]]:
        return list(self.trail)
