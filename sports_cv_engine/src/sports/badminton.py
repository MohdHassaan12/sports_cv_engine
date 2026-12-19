"""Badminton Smash Speed, Shot Classification, and Court Landing Heatmap Analyzer plugin."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.base_sport import BaseSportAnalyzer, SportRegistry
from ..core.calibration import ShotSpeedWindow, SpeedEstimator
from ..core.hud import (
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_ORANGE,
    ACCENT_RED,
    BG_LIGHT,
    BORDER_DARK,
    TEXT_DARK,
    TEXT_MUTED,
    draw_court_heatmap,
    draw_skeleton,
    draw_speed_bar_chart,
    draw_velocity_trail,
)
from ..core.tracker import BallKalmanTracker
from ..core.types import BallState, Detection, FrameContext, PoseResult, ShotEvent


def _classify_shot(vx: float, vy: float, speed_kmh: float,
                   wrist_above_shoulder: bool) -> str:
    """Classify badminton shot type based on shuttle velocity and player pose.

    Main categories:
    - Smash: fast downward attack (> 60 km/h, steep downward angle, wrist above shoulder)
    - Drop: slow shot angled steeply downward (< 60 km/h but steep, wrist above shoulder)
    - Clear: high deep shot to back of court (upward trajectory from overhead)
    - Drive: fast flat shot (horizontal, moderate speed)
    - Net shot: slow gentle shot near net height (low speed, low trajectory)
    - Lob/Lift: upward defensive shot from below (wrist below shoulder, upward trajectory)
    """
    angle_deg = math.degrees(math.atan2(-vy, abs(vx) + 1e-6))  # positive = upward in physics

    if wrist_above_shoulder:
        # Overhead shots
        if angle_deg < -20:  # Steeply downward
            if speed_kmh >= 60.0:
                return "smash"
            else:
                return "drop"
        elif angle_deg > 20:  # Upward / deep
            return "clear"
        else:  # Roughly flat
            if speed_kmh >= 50.0:
                return "drive"
            return "drop"
    else:
        # Underarm / sidearm shots
        if angle_deg > 15:
            return "lob"
        elif speed_kmh < 25.0:
            return "net_shot"
        else:
            return "drive"


def _wrist_above_shoulder(pose: Optional[PoseResult], dominant_hand: str) -> bool:
    """Check if the dominant wrist is above shoulder level (indicates overhead shot)."""
    if pose is None or not pose.detected:
        return False
    side = dominant_hand.lower()
    wrist = pose.landmarks_px.get(f"{side}_wrist")
    shoulder = pose.landmarks_px.get(f"{side}_shoulder")
    if not (wrist and shoulder):
        return False
    if wrist[2] < 0.25 or shoulder[2] < 0.25:
        return False
    return wrist[1] < shoulder[1]  # In image coords, y decreases upward


@SportRegistry.register("badminton")
class BadmintonAnalyzer(BaseSportAnalyzer):
    """Tracks shuttle smash speed, classifies shot types, and builds court landing heatmaps."""

    def __init__(self, config: Dict[str, Any], fps: float, width: int, height: int) -> None:
        super().__init__(config, fps, width, height)
        cal_cfg = config.get("calibration", {})
        ana_cfg = config.get("analytics", {})
        pose_cfg = config.get("pose", {})

        self.dominant_hand = str(pose_cfg.get("dominant_hand", "right")).lower()
        self.min_shot_gap = int(ana_cfg.get("min_shot_gap_frames", 12))
        self.shot_speed_thresh = float(ana_cfg.get("shot_speed_threshold_kmh", 15.0))

        self.tracker = BallKalmanTracker(
            max_missing_frames=10,
            trail_length=int(ana_cfg.get("trail_length", 18)),
        )
        self.speed_est = SpeedEstimator(
            fps=fps,
            pixels_per_meter=float(cal_cfg.get("pixels_per_meter", 75.0)),
            max_valid_speed_kmh=float(ana_cfg.get("max_valid_speed_kmh", 500.0)),  # Smashes can reach 400+ km/h
        )

        # Court zone boundaries (normalized [0,1] for half-court from net to baseline)
        # Default: front court (net), mid court, back court
        default_zone = ana_cfg.get("court_zone_norm", [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]])
        self.court_x_min = min(p[0] for p in default_zone)
        self.court_x_max = max(p[0] for p in default_zone)
        self.court_y_min = min(p[1] for p in default_zone)
        self.court_y_max = max(p[1] for p in default_zone)

        self.current_ball: Optional[BallState] = None

        # Shot tracking
        self.shot_counts: Dict[str, int] = {
            "smash": 0, "drop": 0, "clear": 0, "drive": 0,
            "net_shot": 0, "lob": 0,
        }
        self.smash_speeds: List[float] = []
        self.all_speeds: List[float] = []
        self.landing_points_norm: List[Tuple[float, float]] = []
        self.peak_smash_speed_kmh: float = 0.0
        self.last_shot_speed: Optional[float] = None
        self.last_shot_type: Optional[str] = None

        # Shot speed = peak over a short window after the hit; the shot type is
        # re-classified with that speed when the window closes.
        self.shot_window = ShotSpeedWindow(fps, window_s=float(ana_cfg.get("shot_speed_window_s", 0.2)))
        self._window_event: Optional[ShotEvent] = None

        # State machine
        self.in_rally_shot = False
        self.last_shot_frame = -self.min_shot_gap
        self.prev_vx: float = 0.0

    def _pick_best(self, detections: List[Detection], label: str) -> Optional[Detection]:
        matches = [d for d in detections if d.label == label]
        return max(matches, key=lambda d: d.confidence) if matches else None

    def _finalize_shot(self) -> None:
        """Commit the open shot: peak speed from the window, final shot type, stats."""
        ev = self._window_event
        if ev is None:
            return
        self.shot_window.active = False
        self._window_event = None
        speed = self.shot_window.peak_speed_kmh
        is_overhead = bool(ev.metadata.get("wrist_above_shoulder"))
        shot_type = _classify_shot(self.shot_window.peak_vx, self.shot_window.peak_vy, speed, is_overhead)

        ev.speed_kmh = speed
        ev.event_type = shot_type
        ev.metadata["shot_type"] = shot_type
        self.last_shot_speed = speed
        self.last_shot_type = shot_type
        self.all_speeds.append(speed)
        self.shot_counts[shot_type] = self.shot_counts.get(shot_type, 0) + 1
        if shot_type == "smash":
            self.smash_speeds.append(speed)
            self.peak_smash_speed_kmh = max(self.peak_smash_speed_kmh, speed)

    def process_frame(self, frame: np.ndarray, ctx: FrameContext) -> Dict[str, Any]:
        ball_det = self._pick_best(ctx.detections, "ball")

        measurement = ball_det.center if ball_det else None
        diam = ball_det.diameter_px if ball_det else None
        ball_state = self.tracker.update(measurement, diameter_px=diam)
        self.current_ball = ball_state

        live_speed = 0.0
        if ball_state is not None:
            live_speed = self.speed_est.speed_from_2d_velocity(ball_state.vx, ball_state.vy)
            ball_state.speed_kmh = live_speed

            if self.shot_window.active and self._window_event is not None:
                closed = self.shot_window.update(ctx.frame_idx, live_speed, ball_state.vx, ball_state.vy)
                self._window_event.speed_kmh = self.shot_window.peak_speed_kmh
                self.last_shot_speed = self.shot_window.peak_speed_kmh
                if closed:
                    self._finalize_shot()

            enough_gap = (ctx.frame_idx - self.last_shot_frame) >= self.min_shot_gap

            # Detect shot: shuttle velocity reversal or sharp acceleration
            speed_spike = live_speed >= self.shot_speed_thresh
            direction_change = (self.prev_vx * ball_state.vx < -4.0)  # Reversed direction

            if (enough_gap and speed_spike and
                (direction_change or not self.in_rally_shot)):

                self._finalize_shot()
                is_overhead = _wrist_above_shoulder(ctx.pose, self.dominant_hand)
                # Provisional type and speed; finalized when the speed window closes
                shot_type = _classify_shot(ball_state.vx, ball_state.vy, live_speed, is_overhead)

                self.in_rally_shot = True
                self.last_shot_frame = ctx.frame_idx
                self.last_shot_speed = live_speed
                self.last_shot_type = shot_type

                # Record landing point (normalized)
                landing_x = ball_state.x / max(1, ctx.width)
                landing_y = ball_state.y / max(1, ctx.height)
                landing_norm = (
                    min(max(landing_x, 0.02), 0.98),
                    min(max(landing_y, 0.02), 0.98),
                )
                self.landing_points_norm.append(landing_norm)

                ev = ShotEvent(
                    event_id=len(self.events) + 1,
                    frame_idx=ctx.frame_idx,
                    timestamp_s=ctx.frame_idx / max(1.0, ctx.fps),
                    event_type=shot_type,
                    speed_kmh=live_speed,
                    placement_norm=landing_norm,
                    impact_px=(ball_state.x, ball_state.y),
                    metadata={
                        "shot_type": shot_type,
                        "wrist_above_shoulder": is_overhead,
                        "joint_angles": ctx.pose.joint_angles.to_dict() if ctx.pose and ctx.pose.detected else {},
                    },
                )
                self.events.append(ev)
                self._window_event = ev
                self.shot_window.start(ctx.frame_idx, live_speed, ball_state.vx, ball_state.vy)

            # Reset rally shot flag when shuttle slows down
            if live_speed < 8.0:
                self.in_rally_shot = False

            self.prev_vx = ball_state.vx
        elif self.shot_window.active:
            self._finalize_shot()

        total_shots = len(self.events)
        return {
            "total_shots": total_shots,
            "last_shot_type": self.last_shot_type,
            "live_speed_kmh": round(live_speed, 1),
            "last_shot_speed_kmh": round(self.last_shot_speed, 1) if self.last_shot_speed else None,
            "peak_smash_speed_kmh": round(self.peak_smash_speed_kmh, 1),
            "shot_breakdown": dict(self.shot_counts),
        }

    def render_frame(self, frame: np.ndarray, ctx: FrameContext, telemetry: Dict[str, Any]) -> np.ndarray:
        import cv2

        hud_cfg = self.config.get("hud", {})
        video = frame.copy()
        h, w = video.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # 1. Draw ball ring
        if self.current_ball is not None:
            bx, by = int(self.current_ball.x), int(self.current_ball.y)
            cv2.circle(video, (bx, by), 14, ACCENT_BLUE, 2, cv2.LINE_AA)

        # 2. Draw skeleton
        if hud_cfg.get("show_skeleton", True):
            draw_skeleton(video, ctx.pose, color=(255, 255, 255), thickness=2)

        # 3. Draw shuttle trail
        if hud_cfg.get("show_ball_trail", True):
            draw_velocity_trail(video, self.tracker.get_trail(), fps=ctx.fps)

        # 4. Draw impact markers with shot type labels
        shot_type_colors = {
            "smash": ACCENT_RED,
            "drop": ACCENT_ORANGE,
            "clear": ACCENT_BLUE,
            "drive": ACCENT_GREEN,
            "net_shot": TEXT_MUTED,
            "lob": ACCENT_ORANGE,
        }
        for ev in self.events:
            if ev.impact_px is not None:
                ix, iy = int(ev.impact_px[0]), int(ev.impact_px[1])
                color = shot_type_colors.get(ev.event_type, BORDER_DARK)
                cv2.circle(video, (ix, iy), 8, color, 2, cv2.LINE_AA)
                cv2.putText(video, ev.event_type[:3].upper(), (ix + 10, iy + 4), font, 0.32, color, 1, cv2.LINE_AA)

        # 5. Compose bottom 4-panel dashboard
        panel_h = max(220, int(h * float(hud_cfg.get("panel_height_ratio", 0.38))))
        canvas = np.full((h + panel_h, w, 3), BG_LIGHT, dtype=np.uint8)
        canvas[:h, :w] = video

        top_row_h = int(panel_h * 0.50)
        y_mid = h + top_row_h
        half_w = w // 2
        col_w = w // 3

        # Grid borders
        cv2.line(canvas, (0, h), (w, h), BORDER_DARK, 2)
        cv2.line(canvas, (0, y_mid), (w, y_mid), BORDER_DARK, 2)
        cv2.line(canvas, (col_w, h), (col_w, y_mid), BORDER_DARK, 2)
        cv2.line(canvas, (2 * col_w, h), (2 * col_w, y_mid), BORDER_DARK, 2)
        cv2.line(canvas, (half_w, y_mid), (half_w, h + panel_h), BORDER_DARK, 2)

        pad = 16

        # Panel 1 (top-left): Total Shots
        total_shots = len(self.events)
        cv2.putText(canvas, "RALLY SHOTS", (pad, h + 28), font, 0.55, ACCENT_BLUE, 2, cv2.LINE_AA)
        cv2.putText(canvas, str(total_shots), (pad, h + int(top_row_h * 0.68)), font, 1.55, TEXT_DARK, 3, cv2.LINE_AA)

        # Panel 2 (top-center): Shot Type Breakdown
        cv2.putText(canvas, "SHOT BREAKDOWN", (col_w + pad, h + 28), font, 0.55, ACCENT_BLUE, 2, cv2.LINE_AA)
        y_off = h + 50
        for stype, count in sorted(self.shot_counts.items(), key=lambda x: -x[1]):
            if count > 0:
                cv2.putText(canvas, f"{stype}: {count}", (col_w + pad, y_off), font, 0.40, TEXT_DARK, 1, cv2.LINE_AA)
                y_off += 16

        # Panel 3 (top-right): Smash Speed
        cv2.putText(canvas, "SMASH SPEED", (2 * col_w + pad, h + 28), font, 0.55, ACCENT_BLUE, 2, cv2.LINE_AA)
        if self.smash_speeds:
            last_smash = int(round(self.smash_speeds[-1]))
            avg_smash = int(round(np.mean(self.smash_speeds)))
            peak_smash = int(round(self.peak_smash_speed_kmh))
            cv2.putText(canvas, f"{last_smash}", (2 * col_w + pad, h + int(top_row_h * 0.58)), font, 1.35, TEXT_DARK, 3, cv2.LINE_AA)
            cv2.putText(canvas, "km/h", (2 * col_w + pad + 76, h + int(top_row_h * 0.58)), font, 0.50, TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"avg: {avg_smash}  peak: {peak_smash} km/h", (2 * col_w + pad, h + int(top_row_h * 0.82)), font, 0.38, TEXT_MUTED, 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "--", (2 * col_w + pad, h + int(top_row_h * 0.58)), font, 1.35, TEXT_MUTED, 3, cv2.LINE_AA)
            cv2.putText(canvas, "km/h", (2 * col_w + pad + 46, h + int(top_row_h * 0.58)), font, 0.50, TEXT_MUTED, 1, cv2.LINE_AA)

        # Bottom Left: Speed History
        draw_speed_bar_chart(canvas, self.events, (0, y_mid, half_w, h + panel_h))

        # Bottom Right: Court Landing Heatmap
        draw_court_heatmap(canvas, self.events, (half_w, y_mid, w, h + panel_h))

        cv2.putText(
            canvas,
            f"frame {ctx.frame_idx + 1} / {max(ctx.total_frames, ctx.frame_idx + 1)}",
            (w - 135, h + panel_h - 8),
            font, 0.38, TEXT_MUTED, 1, cv2.LINE_AA,
        )

        return canvas

    def get_summary(self) -> Dict[str, Any]:
        self._finalize_shot()
        return {
            "sport": "badminton",
            "total_shots": len(self.events),
            "shot_breakdown": dict(self.shot_counts),
            "avg_speed_kmh": round(float(np.mean(self.all_speeds)), 1) if self.all_speeds else None,
            "peak_smash_speed_kmh": round(self.peak_smash_speed_kmh, 1) if self.peak_smash_speed_kmh > 0 else None,
            "avg_smash_speed_kmh": round(float(np.mean(self.smash_speeds)), 1) if self.smash_speeds else None,
            "landing_distribution": {
                "total_landings": len(self.landing_points_norm),
            },
        }
