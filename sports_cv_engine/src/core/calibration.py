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
        fit_window: int = 6,
    ) -> None:
        self.fps = max(1.0, fps)
        self.pixels_per_meter = max(1.0, pixels_per_meter)
        self.max_valid_speed_kmh = max_valid_speed_kmh
        self._window: Deque[float] = deque(maxlen=smoothing_window)
        # Recent 3D positions used for a least-squares velocity fit (see speed_from_3d_position)
        self._xyz_history: Deque[Tuple[float, float, float]] = deque(maxlen=max(3, fit_window))

    def reset(self) -> None:
        self._window.clear()
        self._xyz_history.clear()

    def speed_from_2d_velocity(self, vx_px: float, vy_px: float, scale_factor: float = 1.0) -> float:
        """Convert pixel/frame velocity to smoothed km/h."""
        px_per_sec = math.hypot(vx_px, vy_px) * self.fps
        meters_per_sec = (px_per_sec / self.pixels_per_meter) * scale_factor
        kmh = meters_per_sec * 3.6
        return self._push_and_smooth(kmh)

    def speed_from_3d_position(self, xyz: Optional[Tuple[float, float, float]]) -> float:
        """Convert a stream of per-frame 3D world positions (meters) to smoothed km/h.

        Monocular depth comes from the ball's pixel diameter, so a 1 px jitter in the
        detected box moves the depth estimate by tens of centimetres. Differencing two
        consecutive frames turns that jitter straight into speed spikes. Instead, fit a
        straight line through the last few positions (least squares) and use its slope,
        which averages the jitter out.
        """
        if xyz is None:
            self._xyz_history.clear()
            return 0.0
        self._xyz_history.append(xyz)
        n = len(self._xyz_history)
        if n < 3:
            return 0.0

        t_mean = (n - 1) * 0.5
        denom = sum((i - t_mean) ** 2 for i in range(n))
        slope = []
        for axis in range(3):
            vals = [p[axis] for p in self._xyz_history]
            v_mean = sum(vals) / n
            slope.append(sum((i - t_mean) * (v - v_mean) for i, v in enumerate(vals)) / denom)

        meters_per_frame = math.sqrt(slope[0] ** 2 + slope[1] ** 2 + slope[2] ** 2)
        kmh = meters_per_frame * self.fps * 3.6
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


class ShotSpeedWindow:
    """Measures a shot's speed as the peak over a short window after launch.

    The Kalman tracker and the median smoothing in SpeedEstimator both lag behind a
    sudden change of direction, so the speed reported on the frame where a launch is
    first detected still mixes in the slower pre-contact motion. On synthetic
    trajectories that under-reported fast shots by up to a third. Watching the next
    few frames and keeping the peak recovers the true launch speed.

    The window closes early if the ball reverses direction (it hit a wall, the
    ground, or the opponent's racket), so the next motion is never counted.
    """

    def __init__(self, fps: float, window_s: float = 0.2, min_frames: int = 6) -> None:
        self.window_frames = max(min_frames, int(round(window_s * max(1.0, fps))))
        self.active = False
        self.start_frame = 0
        self.peak_speed_kmh = 0.0
        self.peak_vx = 0.0
        self.peak_vy = 0.0
        self._dir: Tuple[float, float] = (0.0, 0.0)

    def start(self, frame_idx: int, speed_kmh: float, vx: float, vy: float) -> None:
        self.active = True
        self.start_frame = frame_idx
        self.peak_speed_kmh = speed_kmh
        self.peak_vx, self.peak_vy = vx, vy
        norm = math.hypot(vx, vy) or 1.0
        self._dir = (vx / norm, vy / norm)

    def update(self, frame_idx: int, speed_kmh: float, vx: float, vy: float) -> bool:
        """Feed the current frame. Returns True on the frame the window closes."""
        if not self.active:
            return False
        reversed_dir = (vx * self._dir[0] + vy * self._dir[1]) < 0.0
        if not reversed_dir and speed_kmh > self.peak_speed_kmh:
            self.peak_speed_kmh = speed_kmh
            self.peak_vx, self.peak_vy = vx, vy
        if reversed_dir or (frame_idx - self.start_frame) >= self.window_frames:
            self.active = False
            return True
        return False
