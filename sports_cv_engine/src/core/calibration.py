"""Monocular depth estimation, 2D/3D speed computation, auto-scale calibration, and court/wall zone mapping."""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, List, Optional, Tuple


class AutoScaleCalibrator:
    """Dynamically estimates pixels-per-meter from detected player height or ball size.

    Ensures 2D speed estimates (km/h) remain physically realistic on any video
    regardless of camera resolution (480p, 1080p, 4K) or zoom level.
    """

    def __init__(
        self,
        initial_ppm: float = 80.0,
        assumed_player_height_m: float = 1.75,
        ball_diameter_m: float = 0.067,
    ) -> None:
        self.ppm = max(10.0, initial_ppm)
        self.assumed_player_height_m = assumed_player_height_m
        self.ball_diameter_m = ball_diameter_m
        self._samples: Deque[float] = deque(maxlen=25)

    def update_from_player(self, player_bbox: Tuple[float, float, float, float]) -> float:
        ph = max(1.0, player_bbox[3] - player_bbox[1])
        est_ppm = ph / self.assumed_player_height_m
        if 15.0 <= est_ppm <= 600.0:
            self._samples.append(est_ppm)
            self.ppm = float(sorted(self._samples)[len(self._samples) // 2])
        return self.ppm

    def update_from_ball(self, ball_diameter_px: float) -> float:
        if ball_diameter_px >= 6.0:
            est_ppm = ball_diameter_px / max(0.02, self.ball_diameter_m)
            if 15.0 <= est_ppm <= 600.0:
                self._samples.append(est_ppm)
                self.ppm = float(sorted(self._samples)[len(self._samples) // 2])
        return self.ppm


class MonocularDepthCalibrator:
    """Estimates 3D ball coordinates (X, Y, Z) in meters from a single camera.

    Uses the pinhole camera model:
        depth_m = (focal_px * real_diameter_m) / observed_diameter_px

    Coordinate convention (matching the soccer reference HUD):
      - X: lateral offset from goal/frame center (meters, negative = left, positive = right)
      - Y: depth relative to the goal plane (meters, negative = in front of goal line)
      - Z: height above ground plane (meters)
    """

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        ball_diameter_m: float = 0.22,
        camera_fov_deg: float = 65.0,
    ) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.ball_diameter_m = ball_diameter_m
        self.camera_fov_deg = camera_fov_deg
        self.focal_px = (frame_width * 0.5) / math.tan(math.radians(camera_fov_deg * 0.5))
        self.cx = frame_width * 0.5
        self.cy = frame_height * 0.5

    def estimate_depth_m(self, diameter_px: float) -> Optional[float]:
        if diameter_px <= 1.0:
            return None
        return (self.focal_px * self.ball_diameter_m) / diameter_px

    def estimate_goal_depth_m(
        self,
        goal_bbox: Tuple[float, float, float, float],
        goal_width_m: float = 7.32,
    ) -> Optional[float]:
        goal_w_px = max(1.0, goal_bbox[2] - goal_bbox[0])
        return (self.focal_px * goal_width_m) / goal_w_px

    def project_ball_3d(
        self,
        ball_x_px: float,
        ball_y_px: float,
        ball_diameter_px: float,
        goal_bbox: Optional[Tuple[float, float, float, float]] = None,
        goal_width_m: float = 7.32,
    ) -> Optional[Tuple[float, float, float]]:
        """Project 2D ball center + pixel diameter into 3D (X, Y, Z) meters."""
        depth_ball = self.estimate_depth_m(ball_diameter_px)
        if depth_ball is None:
            return None

        if goal_bbox is not None:
            gx1, gy1, gx2, gy2 = goal_bbox
            ref_cx = 0.5 * (gx1 + gx2)
            ground_y = gy2
            goal_depth = self.estimate_goal_depth_m(goal_bbox, goal_width_m=goal_width_m)
        else:
            ref_cx = self.cx
            ground_y = self.frame_height * 0.65
            goal_depth = depth_ball + 10.0

        x_m = ((ball_x_px - ref_cx) * depth_ball) / self.focal_px
        z_m = max(0.0, ((ground_y - ball_y_px) * depth_ball) / self.focal_px)
        y_m = depth_ball - (goal_depth if goal_depth is not None else depth_ball)
        return (x_m, y_m, z_m)


class SpeedEstimator:
    """Computes smoothed physical ball speed (km/h) with outlier rejection."""

    def __init__(
        self,
        fps: float,
        pixels_per_meter: float = 85.0,
        max_valid_speed_kmh: float = 200.0,
        smoothing_window: int = 4,
    ) -> None:
        self.fps = max(1.0, fps)
        self.pixels_per_meter = max(1.0, pixels_per_meter)
        self.max_valid_speed_kmh = max_valid_speed_kmh
        self._window: Deque[float] = deque(maxlen=smoothing_window)
        self._prev_xyz: Optional[Tuple[float, float, float]] = None

    def reset(self) -> None:
        self._window.clear()
        self._prev_xyz = None

    def speed_from_2d_velocity(self, vx_px: float, vy_px: float, scale_factor: float = 1.0) -> float:
        """Convert pixel/frame velocity to smoothed km/h."""
        px_per_sec = math.hypot(vx_px, vy_px) * self.fps
        meters_per_sec = (px_per_sec / self.pixels_per_meter) * scale_factor
        kmh = meters_per_sec * 3.6
        return self._push_and_smooth(kmh)

    def speed_from_3d_position(self, xyz: Optional[Tuple[float, float, float]]) -> float:
        """Convert consecutive 3D world positions (meters) to smoothed km/h."""
        if xyz is None:
            self._prev_xyz = None
            return 0.0
        if self._prev_xyz is None:
            self._prev_xyz = xyz
            return 0.0

        dx = xyz[0] - self._prev_xyz[0]
        dy = xyz[1] - self._prev_xyz[1]
        dz = xyz[2] - self._prev_xyz[2]
        self._prev_xyz = xyz

        dist_m = math.sqrt(dx * dx + dy * dy + dz * dz)
        kmh = dist_m * self.fps * 3.6
        return self._push_and_smooth(kmh)

    def _push_and_smooth(self, kmh: float) -> float:
        if kmh < 0.0 or kmh > self.max_valid_speed_kmh:
            return self._current_median()
        self._window.append(kmh)
        return self._current_median()

    def _current_median(self) -> float:
        if not self._window:
            return 0.0
        vals = sorted(self._window)
        mid = len(vals) // 2
        if len(vals) % 2 == 1:
            return vals[mid]
        return 0.5 * (vals[mid - 1] + vals[mid])


class WallZoneMapper:
    """Maps 2D pixel impact points onto a normalized [0, 1] x [0, 1] target rectangle."""

    def __init__(self, target_zone_norm: List[List[float]]) -> None:
        xs = [pt[0] for pt in target_zone_norm]
        ys = [pt[1] for pt in target_zone_norm]
        self.u_min = min(xs)
        self.u_max = max(xs)
        self.v_min = min(ys)
        self.v_max = max(ys)

    def map_point(self, x_px: float, y_px: float, width: int, height: int) -> Tuple[float, float]:
        nx = x_px / max(1, width)
        ny = y_px / max(1, height)
        u = (nx - self.u_min) / max(1e-5, self.u_max - self.u_min)
        v = (ny - self.v_min) / max(1e-5, self.v_max - self.v_min)
        return (min(max(u, 0.02), 0.98), min(max(v, 0.02), 0.98))
