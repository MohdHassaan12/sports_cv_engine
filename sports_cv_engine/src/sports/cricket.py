"""Cricket Bowling Speed, Pitch Map, and Batting Stance Analyzer plugin."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.base_sport import BaseSportAnalyzer, SportRegistry
from ..core.calibration import MonocularDepthCalibrator, SpeedEstimator
from ..core.hud import (
    ACCENT_GREEN,
    ACCENT_ORANGE,
    ACCENT_RED,
    BG_LIGHT,
    BORDER_DARK,
    TEXT_DARK,
    TEXT_MUTED,
    draw_crosshair_reticle,
    draw_joint_angles_table,
    draw_pitch_map,
    draw_pose_snapshot_card,
    draw_skeleton,
    draw_speed_bar_chart,
    draw_velocity_trail,
)
from ..core.tracker import BallKalmanTracker
from ..core.types import BallState, Detection, FrameContext, PoseResult, ShotEvent


def _classify_pitch_length(bounce_y_norm: float) -> str:
    """Classify delivery based on where it bounces on the pitch (normalized 0=bowler, 1=batsman).

    Standard cricket pitch lengths (ICC coaching):
    - Yorker: > 0.92 (at the batsman's feet)
    - Full: 0.72–0.92
    - Good: 0.52–0.72 (the ideal "corridor of uncertainty")
    - Short: 0.30–0.52
    - Bouncer: < 0.30 (very short)
    """
    if bounce_y_norm > 0.92:
        return "yorker"
    elif bounce_y_norm > 0.72:
        return "full"
    elif bounce_y_norm > 0.52:
        return "good"
    elif bounce_y_norm > 0.30:
        return "short"
    else:
        return "bouncer"


def _bowling_arm_angle(pose: Optional[PoseResult], bowling_arm: str) -> Optional[float]:
    """Measure the bowling arm's angle at release (shoulder-elbow-wrist angle).
    ICC rules require >= 15 degrees of flexion = illegal action.
    """
    if pose is None or not pose.detected:
        return None
    side = bowling_arm.lower()
    shoulder = pose.landmarks_px.get(f"{side}_shoulder")
    elbow = pose.landmarks_px.get(f"{side}_elbow")
    wrist = pose.landmarks_px.get(f"{side}_wrist")
    if not (shoulder and elbow and wrist):
        return None
    if shoulder[2] < 0.25 or elbow[2] < 0.25 or wrist[2] < 0.25:
        return None
    bax, bay = shoulder[0] - elbow[0], shoulder[1] - elbow[1]
    bcx, bcy = wrist[0] - elbow[0], wrist[1] - elbow[1]
    mag = math.hypot(bax, bay) * math.hypot(bcx, bcy)
    if mag < 1e-6:
        return None
    cos_val = max(-1.0, min(1.0, (bax * bcx + bay * bcy) / mag))
    return round(math.degrees(math.acos(cos_val)), 1)


@SportRegistry.register("cricket")
class CricketAnalyzer(BaseSportAnalyzer):
    """Tracks bowling speed (km/h), pitch bounce map (length classification), and batting/bowling biomechanics."""

    def __init__(self, config: Dict[str, Any], fps: float, width: int, height: int) -> None:
        super().__init__(config, fps, width, height)
        cal_cfg = config.get("calibration", {})
        ana_cfg = config.get("analytics", {})
        pose_cfg = config.get("pose", {})

        self.bowling_arm = str(pose_cfg.get("bowling_arm", "right")).lower()
        self.min_delivery_gap = int(ana_cfg.get("min_delivery_gap_frames", 25))
        self.delivery_speed_thresh = float(ana_cfg.get("delivery_speed_threshold_kmh", 20.0))
        self.pitch_length_m = float(cal_cfg.get("pitch_length_m", 20.12))

        self.tracker = BallKalmanTracker(
            max_missing_frames=12,
            trail_length=int(ana_cfg.get("trail_length", 20)),
        )
        self.calibrator = MonocularDepthCalibrator(
            frame_width=width,
            frame_height=height,
            ball_diameter_m=float(cal_cfg.get("ball_diameter_m", 0.072)),
            camera_fov_deg=float(cal_cfg.get("camera_fov_deg", 65.0)),
        )
        self.speed_est = SpeedEstimator(
            fps=fps,
            pixels_per_meter=float(cal_cfg.get("pixels_per_meter", 65.0)),
            max_valid_speed_kmh=float(ana_cfg.get("max_valid_speed_kmh", 170.0)),
        )

        self.stumps_bbox: Optional[Tuple[float, float, float, float]] = None
        self.current_ball: Optional[BallState] = None

        # Delivery tracking
        self.deliveries: int = 0
        self.delivery_speeds: List[float] = []
        self.pitch_lengths: List[str] = []
        self.bounce_points_norm: List[Tuple[float, float]] = []
        self.bowling_arm_angles: List[Optional[float]] = []
        self.peak_speed_kmh: float = 0.0
        self.last_delivery_speed: Optional[float] = None

        # State machine
        self.in_delivery = False
        self.delivery_start_frame = -self.min_delivery_gap
        self.ball_approaching = False
        self.prev_vy: float = 0.0
        self.bounce_detected = False
        self.bounce_point_px: Optional[Tuple[float, float]] = None
        self.contact_pose: Optional[PoseResult] = None
        self.last_ball_state: Optional[BallState] = None
        self.max_delivery_frames = int(ana_cfg.get("max_delivery_seconds", 2.5) * max(1.0, fps))

    def _pick_best(self, detections: List[Detection], label: str) -> Optional[Detection]:
        matches = [d for d in detections if d.label == label]
        return max(matches, key=lambda d: d.confidence) if matches else None

    def _smooth_stumps_bbox(self, det: Optional[Detection]) -> None:
        if det is None:
            return
        if self.stumps_bbox is None:
            self.stumps_bbox = det.bbox
        else:
            alpha = 0.2
            self.stumps_bbox = tuple(
                alpha * n + (1.0 - alpha) * o for n, o in zip(det.bbox, self.stumps_bbox)
            )  # type: ignore[assignment]

    def process_frame(self, frame: np.ndarray, ctx: FrameContext) -> Dict[str, Any]:
        stumps_det = self._pick_best(ctx.detections, "stumps")
        ball_det = self._pick_best(ctx.detections, "ball")

        self._smooth_stumps_bbox(stumps_det)

        measurement = ball_det.center if ball_det else None
        diam = ball_det.diameter_px if ball_det else None
        ball_state = self.tracker.update(measurement, diameter_px=diam)
        self.current_ball = ball_state

        live_speed = 0.0
        if ball_state is not None:
            live_speed = self.speed_est.speed_from_2d_velocity(ball_state.vx, ball_state.vy)
            ball_state.speed_kmh = live_speed

            enough_gap = (ctx.frame_idx - self.delivery_start_frame) >= self.min_delivery_gap

            # Detect new delivery: ball starts moving toward the batsman
            # In a side-on camera, the ball typically moves horizontally (vx)
            # In an end-on camera, it moves downward in frame (vy > 0)
            ball_moving = abs(ball_state.vx) > 2.0 or ball_state.vy > 2.0

            if (not self.in_delivery
                and enough_gap
                and ball_moving
                and live_speed >= self.delivery_speed_thresh):

                self.in_delivery = True
                self.bounce_detected = False
                self.bounce_point_px = None
                self.delivery_start_frame = ctx.frame_idx
                self.contact_pose = ctx.pose if ctx.pose and ctx.pose.detected else None

            # Track delivery in flight
            if self.in_delivery:
                if live_speed > self.peak_speed_kmh:
                    self.peak_speed_kmh = live_speed

                # Detect bounce: vertical velocity reversal (ball bounces = vy goes negative briefly)
                if not self.bounce_detected and self.prev_vy > 1.5 and ball_state.vy <= 0:
                    self.bounce_detected = True
                    self.bounce_point_px = (ball_state.x, ball_state.y)

                # End of delivery: ball has slowed significantly or moved far enough
                if (live_speed < 5.0 and
                    (ctx.frame_idx - self.delivery_start_frame) > 10):
                    self._record_delivery(ctx, ball_state)

            self.prev_vy = ball_state.vy
            self.last_ball_state = ball_state
        elif self.in_delivery and self.last_ball_state is not None:
            # Ball lost (left frame, hit bat/stumps, or detector dropout): close the delivery
            self._record_delivery(ctx, self.last_ball_state)

        # Safety net: never let a delivery stay open longer than max_delivery_frames
        if self.in_delivery and (ctx.frame_idx - self.delivery_start_frame) > self.max_delivery_frames:
            self._record_delivery(ctx, self.last_ball_state or ball_state)

        return {
            "deliveries": self.deliveries,
            "live_speed_kmh": round(live_speed, 1),
            "last_delivery_speed_kmh": round(self.last_delivery_speed, 1) if self.last_delivery_speed else None,
            "peak_speed_kmh": round(self.peak_speed_kmh, 1),
            "in_delivery": self.in_delivery,
        }

    def _record_delivery(self, ctx: FrameContext, ball_state: BallState) -> None:
        self.deliveries += 1

        # Bowling speed = peak speed during this delivery
        delivery_speed = self.peak_speed_kmh  # no artificial floor
        self.delivery_speeds.append(delivery_speed)
        self.last_delivery_speed = delivery_speed

        # Classify pitch length
        pitch_length = "unknown"
        bounce_norm: Optional[Tuple[float, float]] = None
        if self.bounce_point_px is not None:
            # Normalize bounce Y relative to frame height (top=bowler end, bottom=batsman end)
            bounce_y_norm = self.bounce_point_px[1] / max(1, ctx.height)
            bounce_x_norm = self.bounce_point_px[0] / max(1, ctx.width)
            bounce_norm = (bounce_x_norm, bounce_y_norm)
            pitch_length = _classify_pitch_length(bounce_y_norm)
            self.bounce_points_norm.append(bounce_norm)

        self.pitch_lengths.append(pitch_length)

        arm_angle = _bowling_arm_angle(self.contact_pose, self.bowling_arm)
        self.bowling_arm_angles.append(arm_angle)

        ev = ShotEvent(
            event_id=len(self.events) + 1,
            frame_idx=ctx.frame_idx,
            timestamp_s=ctx.frame_idx / max(1.0, ctx.fps),
            event_type=f"delivery_{pitch_length}",
            speed_kmh=delivery_speed,
            placement_norm=bounce_norm,
            impact_px=self.bounce_point_px,
            metadata={
                "pitch_length": pitch_length,
                "bowling_arm_angle_deg": arm_angle,
                "joint_angles": self.contact_pose.joint_angles.to_dict() if self.contact_pose and self.contact_pose.detected else {},
            },
        )
        self.events.append(ev)
        self.in_delivery = False
        self.last_ball_state = None
        self.peak_speed_kmh = 0.0  # Reset per-delivery peak

    def render_frame(self, frame: np.ndarray, ctx: FrameContext, telemetry: Dict[str, Any]) -> np.ndarray:
        import cv2

        hud_cfg = self.config.get("hud", {})
        video = frame.copy()
        h, w = video.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # 1. Draw stumps bbox (green)
        if self.stumps_bbox is not None:
            sx1, sy1, sx2, sy2 = [int(v) for v in self.stumps_bbox]
            cv2.rectangle(video, (sx1, sy1), (sx2, sy2), ACCENT_GREEN, 2)
            cv2.putText(video, "stumps", (sx1, max(18, sy1 - 6)), font, 0.55, ACCENT_GREEN, 2, cv2.LINE_AA)

        # 2. Draw ball
        if self.current_ball is not None:
            bx, by = int(self.current_ball.x), int(self.current_ball.y)
            cv2.circle(video, (bx, by), 14, ACCENT_RED, 2, cv2.LINE_AA)

        # 3. Draw skeleton
        if hud_cfg.get("show_skeleton", True):
            draw_skeleton(video, ctx.pose, color=(255, 255, 255), thickness=2)

        # 4. Draw ball trail
        if hud_cfg.get("show_ball_trail", True):
            draw_velocity_trail(video, self.tracker.get_trail(), fps=ctx.fps)

        # 5. Draw bounce point markers
        for ev in self.events:
            if ev.impact_px is not None:
                ix, iy = int(ev.impact_px[0]), int(ev.impact_px[1])
                draw_crosshair_reticle(video, (ix, iy), radius=10, color=ACCENT_ORANGE)
                cv2.putText(video, str(ev.event_id), (ix + 14, iy + 4), font, 0.38, ACCENT_ORANGE, 1, cv2.LINE_AA)

        # 6. Contact pose inset
        if self.contact_pose is not None and hud_cfg.get("show_contact_pose_inset", True):
            inset_h = max(100, int(h * 0.15))
            inset_y2 = h - 14
            inset_y1 = inset_y2 - inset_h
            pose_w = max(100, int(w * 0.24))
            draw_pose_snapshot_card(video, self.contact_pose, (14, inset_y1, 14 + pose_w, inset_y2), title="Bowling Action")

        # 7. Compose bottom 4-panel dashboard
        panel_h = max(220, int(h * float(hud_cfg.get("panel_height_ratio", 0.38))))
        canvas = np.full((h + panel_h, w, 3), BG_LIGHT, dtype=np.uint8)
        canvas[:h, :w] = video

        top_row_h = int(panel_h * 0.50)
        y_mid = h + top_row_h
        half_w = w // 2
        q_w = w // 4

        # Grid borders
        cv2.line(canvas, (0, h), (w, h), BORDER_DARK, 2)
        cv2.line(canvas, (0, y_mid), (w, y_mid), BORDER_DARK, 2)
        cv2.line(canvas, (half_w, h), (half_w, y_mid), BORDER_DARK, 2)
        cv2.line(canvas, (half_w, y_mid), (half_w, h + panel_h), BORDER_DARK, 2)

        pad = 16

        # Panel 1 (top-left): Deliveries & Speed
        cv2.putText(canvas, "BOWLING SPEED", (pad, h + 28), font, 0.55, ACCENT_ORANGE, 2, cv2.LINE_AA)
        spd_txt = f"{int(round(self.last_delivery_speed))}" if self.last_delivery_speed else "--"
        cv2.putText(canvas, spd_txt, (pad, h + int(top_row_h * 0.62)), font, 1.45, TEXT_DARK, 3, cv2.LINE_AA)
        if self.last_delivery_speed:
            cv2.putText(canvas, "km/h", (pad + 86, h + int(top_row_h * 0.62)), font, 0.55, TEXT_MUTED, 1, cv2.LINE_AA)

        if self.delivery_speeds:
            avg_spd = int(round(np.mean(self.delivery_speeds)))
            pk_spd = int(round(max(self.delivery_speeds)))
            cv2.putText(canvas, f"avg: {avg_spd} km/h  peak: {pk_spd} km/h", (pad, h + int(top_row_h * 0.82)), font, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"deliveries: {self.deliveries}", (pad, h + int(top_row_h * 0.95)), font, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)

        # Panel 2 (top-right): Pitch Length Breakdown
        cv2.putText(canvas, "PITCH LENGTH", (half_w + pad, h + 28), font, 0.55, ACCENT_ORANGE, 2, cv2.LINE_AA)
        length_counts: Dict[str, int] = {}
        for pl in self.pitch_lengths:
            length_counts[pl] = length_counts.get(pl, 0) + 1
        y_off = h + 52
        for length_type in ["yorker", "full", "good", "short", "bouncer"]:
            count = length_counts.get(length_type, 0)
            if count > 0 or self.deliveries > 0:
                cv2.putText(canvas, f"{length_type}: {count}", (half_w + pad, y_off), font, 0.42, TEXT_DARK, 1, cv2.LINE_AA)
                y_off += 18

        # Panel 3 (bottom-left): Speed History bar chart
        draw_speed_bar_chart(canvas, self.events, (0, y_mid, half_w, h + panel_h))

        # Panel 4 (bottom-right): Pitch Map
        draw_pitch_map(canvas, self.events, (half_w, y_mid, w, h + panel_h))

        cv2.putText(
            canvas,
            f"frame {ctx.frame_idx + 1} / {max(ctx.total_frames, ctx.frame_idx + 1)}",
            (w - 135, h + panel_h - 8),
            font, 0.38, TEXT_MUTED, 1, cv2.LINE_AA,
        )

        return canvas

    def get_summary(self) -> Dict[str, Any]:
        length_counts: Dict[str, int] = {}
        for pl in self.pitch_lengths:
            length_counts[pl] = length_counts.get(pl, 0) + 1

        valid_arm_angles = [a for a in self.bowling_arm_angles if a is not None]
        return {
            "sport": "cricket",
            "deliveries": self.deliveries,
            "avg_speed_kmh": round(float(np.mean(self.delivery_speeds)), 1) if self.delivery_speeds else None,
            "peak_speed_kmh": round(max(self.delivery_speeds), 1) if self.delivery_speeds else None,
            "pitch_length_breakdown": length_counts,
            "avg_bowling_arm_angle_deg": round(float(np.mean(valid_arm_angles)), 1) if valid_arm_angles else None,
        }
