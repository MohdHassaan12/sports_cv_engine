"""Basketball Shot Arc, Release Angle, and Make/Miss Analyzer plugin."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.base_sport import BaseSportAnalyzer, SportRegistry
from ..core.calibration import MonocularDepthCalibrator, ShotSpeedWindow, SpeedEstimator
from ..core.hud import (
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_ORANGE,
    ACCENT_RED,
    BG_LIGHT,
    BORDER_DARK,
    TEXT_DARK,
    TEXT_MUTED,
    draw_arc_trajectory,
    draw_crosshair_reticle,
    draw_joint_angles_table,
    draw_pose_snapshot_card,
    draw_skeleton,
    draw_speed_bar_chart,
    draw_velocity_trail,
)
from ..core.tracker import BallKalmanTracker
from ..core.types import BallState, Detection, FrameContext, PoseResult, ShotEvent


def _release_angle_deg(vx: float, vy: float) -> Optional[float]:
    """Compute release angle from horizontal (positive = upward)."""
    if abs(vx) < 0.5 and abs(vy) < 0.5:
        return None
    # In image coords y increases downward, so negate vy for physics convention
    return math.degrees(math.atan2(-vy, abs(vx) + 1e-6))


def _elbow_angle_at_release(pose: Optional[PoseResult], dominant_hand: str) -> Optional[float]:
    """Extract shooting-arm elbow flexion angle from pose landmarks."""
    if pose is None or not pose.detected:
        return None
    side = "right" if dominant_hand == "right" else "left"
    shoulder = pose.landmarks_px.get(f"{side}_shoulder")
    elbow = pose.landmarks_px.get(f"{side}_elbow")
    wrist = pose.landmarks_px.get(f"{side}_wrist")
    if not (shoulder and elbow and wrist):
        return None
    if shoulder[2] < 0.25 or elbow[2] < 0.25 or wrist[2] < 0.25:
        return None
    # Three-point angle at elbow
    bax, bay = shoulder[0] - elbow[0], shoulder[1] - elbow[1]
    bcx, bcy = wrist[0] - elbow[0], wrist[1] - elbow[1]
    mag = math.hypot(bax, bay) * math.hypot(bcx, bcy)
    if mag < 1e-6:
        return None
    cos_val = max(-1.0, min(1.0, (bax * bcx + bay * bcy) / mag))
    return round(math.degrees(math.acos(cos_val)), 1)


@SportRegistry.register("basketball")
class BasketballAnalyzer(BaseSportAnalyzer):
    """Tracks basketball shot arc, release angle, elbow flexion, and make/miss detection."""

    def __init__(self, config: Dict[str, Any], fps: float, width: int, height: int) -> None:
        super().__init__(config, fps, width, height)
        cal_cfg = config.get("calibration", {})
        ana_cfg = config.get("analytics", {})
        pose_cfg = config.get("pose", {})

        self.dominant_hand = str(pose_cfg.get("dominant_hand", "right")).lower()
        self.min_shot_gap = int(ana_cfg.get("min_shot_gap_frames", 20))
        self.launch_speed_thresh = float(ana_cfg.get("launch_speed_threshold_kmh", 8.0))
        self.arc_apex_ratio = float(ana_cfg.get("arc_apex_min_height_ratio", 0.15))

        self.tracker = BallKalmanTracker(
            max_missing_frames=10,
            trail_length=int(ana_cfg.get("trail_length", 25)),
        )
        self.calibrator = MonocularDepthCalibrator(
            frame_width=width,
            frame_height=height,
            ball_diameter_m=float(cal_cfg.get("ball_diameter_m", 0.242)),
            camera_fov_deg=float(cal_cfg.get("camera_fov_deg", 65.0)),
        )
        self.speed_est = SpeedEstimator(
            fps=fps,
            pixels_per_meter=float(cal_cfg.get("pixels_per_meter", 70.0)),
            max_valid_speed_kmh=float(ana_cfg.get("max_valid_speed_kmh", 80.0)),
        )

        self.hoop_bbox: Optional[Tuple[float, float, float, float]] = None
        self.current_ball: Optional[BallState] = None

        # Shot tracking state
        self.shots_attempted = 0
        self.shots_made = 0
        self.release_angles: List[float] = []
        self.elbow_angles: List[Optional[float]] = []
        self.shot_speeds: List[float] = []
        # Release speed/angle = values at the peak speed in a short window after release
        # (the tracker's velocity still lags on the frame release is first detected).
        self.release_window = ShotSpeedWindow(fps, window_s=float(ana_cfg.get("shot_speed_window_s", 0.2)))
        self.release_speed_kmh: Optional[float] = None
        self.peak_arc_y: Optional[float] = None  # min y during flight (highest point)
        self.in_flight = False
        self.reached_hoop = False
        self.last_ball_state: Optional[BallState] = None
        self.max_flight_frames = int(float(ana_cfg.get("max_flight_seconds", 3.0)) * max(1.0, fps))
        self.flight_start_y: float = 0.0
        self.last_shot_frame = -self.min_shot_gap
        self.prev_vy: float = 0.0
        self.contact_pose: Optional[PoseResult] = None
        self.release_angle: Optional[float] = None
        self.last_elbow_angle: Optional[float] = None
        self.arc_trail: List[Tuple[float, float]] = []

    def _pick_best(self, detections: List[Detection], label: str) -> Optional[Detection]:
        matches = [d for d in detections if d.label == label]
        return max(matches, key=lambda d: d.confidence) if matches else None

    def _smooth_hoop_bbox(self, det: Optional[Detection]) -> None:
        if det is None:
            return
        if self.hoop_bbox is None:
            self.hoop_bbox = det.bbox
        else:
            alpha = 0.2
            self.hoop_bbox = tuple(
                alpha * n + (1.0 - alpha) * o for n, o in zip(det.bbox, self.hoop_bbox)
            )  # type: ignore[assignment]

    def _is_near_hoop(self, x: float, y: float) -> bool:
        if self.hoop_bbox is None:
            return False
        hx1, hy1, hx2, hy2 = self.hoop_bbox
        # Ball center within or just above/below the hoop bbox (expanded tolerance)
        tol_x = (hx2 - hx1) * 0.3
        tol_y = (hy2 - hy1) * 0.5
        return (hx1 - tol_x) <= x <= (hx2 + tol_x) and (hy1 - tol_y) <= y <= (hy2 + tol_y)

    def _is_through_hoop(self, x: float, y: float, prev_y: float) -> bool:
        """Detect ball passing downward through the hoop plane."""
        if self.hoop_bbox is None:
            return False
        hx1, _, hx2, hy2 = self.hoop_bbox
        tol_x = (hx2 - hx1) * 0.25
        # Ball was above the bottom of hoop and now is at/below it, and horizontally inside
        return (prev_y < hy2 and y >= hy2 and (hx1 - tol_x) <= x <= (hx2 + tol_x))

    def process_frame(self, frame: np.ndarray, ctx: FrameContext) -> Dict[str, Any]:
        hoop_det = self._pick_best(ctx.detections, "hoop")
        ball_det = self._pick_best(ctx.detections, "ball")

        self._smooth_hoop_bbox(hoop_det)

        measurement = ball_det.center if ball_det else None
        diam = ball_det.diameter_px if ball_det else None
        ball_state = self.tracker.update(measurement, diameter_px=diam)
        prev_ball = self.current_ball
        self.current_ball = ball_state

        live_speed = 0.0
        if ball_state is not None:
            live_speed = self.speed_est.speed_from_2d_velocity(ball_state.vx, ball_state.vy)
            ball_state.speed_kmh = live_speed

            enough_gap = (ctx.frame_idx - self.last_shot_frame) >= self.min_shot_gap

            # Detect shot release: ball starts moving upward with enough speed
            if (not self.in_flight
                and enough_gap
                and ball_state.vy < -2.0
                and live_speed >= self.launch_speed_thresh):

                self.in_flight = True
                self.reached_hoop = False
                self.flight_start_y = ball_state.y
                self.peak_arc_y = ball_state.y
                self.arc_trail = [(ball_state.x, ball_state.y)]
                self.release_angle = _release_angle_deg(ball_state.vx, ball_state.vy)
                self.release_speed_kmh = live_speed
                self.release_window.start(ctx.frame_idx, live_speed, ball_state.vx, ball_state.vy)
                self.last_elbow_angle = _elbow_angle_at_release(ctx.pose, self.dominant_hand)
                self.contact_pose = ctx.pose if ctx.pose and ctx.pose.detected else None
                self.last_shot_frame = ctx.frame_idx

            # Track arc during flight
            if self.in_flight and self.release_window.active and ctx.frame_idx > self.last_shot_frame:
                self.release_window.update(ctx.frame_idx, live_speed, ball_state.vx, ball_state.vy)
                self.release_speed_kmh = self.release_window.peak_speed_kmh
                angle = _release_angle_deg(self.release_window.peak_vx, self.release_window.peak_vy)
                if angle is not None:
                    self.release_angle = angle

            if self.in_flight:
                self.arc_trail.append((ball_state.x, ball_state.y))
                if self.peak_arc_y is None or ball_state.y < self.peak_arc_y:
                    self.peak_arc_y = ball_state.y

                # Detect landing: ball near hoop or coming down and decelerating
                # Wait until the ball actually crosses the rim plane before judging.
                # (Previously the first frame near the hoop ended the shot, before the
                # ball could pass through, so makes were never counted.)
                prev_y_val = prev_ball.y if prev_ball else ball_state.y
                if self._is_through_hoop(ball_state.x, ball_state.y, prev_y_val):
                    self._record_shot(ctx, ball_state, made=True)
                elif self._is_near_hoop(ball_state.x, ball_state.y):
                    self.reached_hoop = True
                elif self.reached_hoop and ball_state.vy > 0:
                    # Ball was at the rim and is now falling away outside it: miss
                    self._record_shot(ctx, ball_state, made=False)
                elif ball_state.vy > 3.0 and ball_state.y > self.flight_start_y:
                    # Ball came back down past its start = miss (didn't reach hoop)
                    self._record_shot(ctx, ball_state, made=False)

            self.prev_vy = ball_state.vy
            self.last_ball_state = ball_state
        elif self.in_flight and self.last_ball_state is not None:
            # Ball lost mid-flight (left frame / occluded) without going through: miss
            self._record_shot(ctx, self.last_ball_state, made=False)

        if self.in_flight and (ctx.frame_idx - self.last_shot_frame) > self.max_flight_frames:
            self._record_shot(ctx, self.last_ball_state or ball_state, made=False)

        return {
            "shots_attempted": self.shots_attempted,
            "shots_made": self.shots_made,
            "fg_pct": round(100.0 * self.shots_made / max(1, self.shots_attempted), 1),
            "live_speed_kmh": round(live_speed, 1),
            "release_angle_deg": round(self.release_angle, 1) if self.release_angle else None,
            "elbow_angle_deg": self.last_elbow_angle,
            "in_flight": self.in_flight,
        }

    def _record_shot(self, ctx: FrameContext, ball_state: BallState, made: bool) -> None:
        self.shots_attempted += 1
        if made:
            self.shots_made += 1

        # Release speed, not the speed at the rim (no artificial floor)
        shot_speed = self.release_speed_kmh if self.release_speed_kmh is not None else ball_state.speed_kmh
        self.release_window.active = False
        self.release_speed_kmh = None
        self.shot_speeds.append(shot_speed)
        if self.release_angle is not None:
            self.release_angles.append(self.release_angle)
        self.elbow_angles.append(self.last_elbow_angle)

        arc_height_ratio = None
        if self.peak_arc_y is not None and self.flight_start_y > 0:
            arc_height_ratio = (self.flight_start_y - self.peak_arc_y) / max(1, ctx.height)

        ev = ShotEvent(
            event_id=len(self.events) + 1,
            frame_idx=ctx.frame_idx,
            timestamp_s=ctx.frame_idx / max(1.0, ctx.fps),
            event_type="make" if made else "miss",
            speed_kmh=shot_speed,
            impact_px=(ball_state.x, ball_state.y),
            metadata={
                "release_angle_deg": self.release_angle,
                "elbow_angle_deg": self.last_elbow_angle,
                "arc_height_ratio": round(arc_height_ratio, 3) if arc_height_ratio else None,
                "joint_angles": ctx.pose.joint_angles.to_dict() if ctx.pose and ctx.pose.detected else {},
            },
        )
        self.events.append(ev)
        self.in_flight = False
        self.reached_hoop = False
        self.peak_arc_y = None

    def render_frame(self, frame: np.ndarray, ctx: FrameContext, telemetry: Dict[str, Any]) -> np.ndarray:
        import cv2

        hud_cfg = self.config.get("hud", {})
        video = frame.copy()
        h, w = video.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # 1. Draw hoop bounding box (orange)
        if self.hoop_bbox is not None:
            hx1, hy1, hx2, hy2 = [int(v) for v in self.hoop_bbox]
            cv2.rectangle(video, (hx1, hy1), (hx2, hy2), ACCENT_ORANGE, 2)
            cv2.putText(video, "hoop", (hx1, max(18, hy1 - 6)), font, 0.55, ACCENT_ORANGE, 2, cv2.LINE_AA)

        # 2. Draw ball with ring
        if self.current_ball is not None:
            bx, by = int(self.current_ball.x), int(self.current_ball.y)
            cv2.circle(video, (bx, by), 18, ACCENT_ORANGE, 2, cv2.LINE_AA)

        # 3. Draw skeleton
        if hud_cfg.get("show_skeleton", True):
            draw_skeleton(video, ctx.pose, color=(255, 255, 255), thickness=2)

        # 4. Draw arc trajectory trail during flight
        if self.in_flight and len(self.arc_trail) > 1:
            draw_arc_trajectory(video, self.arc_trail, color=ACCENT_ORANGE)

        # 5. Draw ball trail
        if hud_cfg.get("show_ball_trail", True):
            draw_velocity_trail(video, self.tracker.get_trail(), fps=ctx.fps)

        # 6. Draw make/miss markers at impact points (vector glyphs—OpenCV doesn't render Unicode)
        for ev in self.events:
            if ev.impact_px is not None:
                ix, iy = int(ev.impact_px[0]), int(ev.impact_px[1])
                color = ACCENT_GREEN if ev.event_type == "make" else ACCENT_RED
                cv2.circle(video, (ix, iy), 10, color, 2, cv2.LINE_AA)
                if ev.event_type == "make":
                    cv2.line(video, (ix + 13, iy), (ix + 17, iy + 5), color, 2, cv2.LINE_AA)
                    cv2.line(video, (ix + 17, iy + 5), (ix + 25, iy - 5), color, 2, cv2.LINE_AA)
                else:
                    cv2.line(video, (ix + 13, iy - 5), (ix + 22, iy + 5), color, 2, cv2.LINE_AA)
                    cv2.line(video, (ix + 22, iy - 5), (ix + 13, iy + 5), color, 2, cv2.LINE_AA)

        # 7. Contact pose inset
        if self.contact_pose is not None and hud_cfg.get("show_contact_pose_inset", True):
            inset_h = max(100, int(h * 0.15))
            inset_y2 = h - 14
            inset_y1 = inset_y2 - inset_h
            pose_w = max(100, int(w * 0.24))
            draw_pose_snapshot_card(video, self.contact_pose, (14, inset_y1, 14 + pose_w, inset_y2), title="Release Pose")

        # 8. Compose right sidebar dashboard (3 panels)
        side_w = max(270, int(w * float(hud_cfg.get("sidebar_width_ratio", 0.40))))
        canvas = np.full((h, w + side_w, 3), BG_LIGHT, dtype=np.uint8)
        canvas[:h, :w] = video

        sec_h = h // 3
        sx = w
        pad = 16
        cv2.line(canvas, (sx, 0), (sx, h), BORDER_DARK, 2)
        cv2.line(canvas, (sx, sec_h), (w + side_w, sec_h), BORDER_DARK, 2)
        cv2.line(canvas, (sx, 2 * sec_h), (w + side_w, 2 * sec_h), BORDER_DARK, 2)

        # Panel 1: Shooting Stats
        cv2.putText(canvas, "SHOOTING", (sx + pad, 34), font, 0.58, ACCENT_ORANGE, 2, cv2.LINE_AA)
        fg_pct = round(100.0 * self.shots_made / max(1, self.shots_attempted), 1)
        cv2.putText(canvas, f"{self.shots_made}/{self.shots_attempted}", (sx + pad, int(sec_h * 0.48)), font, 1.35, TEXT_DARK, 3, cv2.LINE_AA)
        cv2.putText(canvas, f"FG%: {fg_pct:.1f}", (sx + pad, int(sec_h * 0.68)), font, 0.65, TEXT_DARK, 2, cv2.LINE_AA)
        in_flight_txt = "IN FLIGHT" if self.in_flight else "TRACKING"
        cv2.putText(canvas, in_flight_txt, (sx + pad, int(sec_h * 0.88)), font, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)

        # Panel 2: Release Mechanics
        y2 = sec_h
        cv2.putText(canvas, "RELEASE MECHANICS", (sx + pad, y2 + 30), font, 0.55, ACCENT_ORANGE, 2, cv2.LINE_AA)
        angle_txt = f"{int(round(self.release_angle))} deg" if self.release_angle else "-- deg"
        cv2.putText(canvas, angle_txt, (sx + pad, y2 + int(sec_h * 0.50)), font, 1.15, TEXT_DARK, 3, cv2.LINE_AA)
        cv2.putText(canvas, "RELEASE ANGLE", (sx + pad, y2 + int(sec_h * 0.62)), font, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)

        elbow_txt = f"{int(round(self.last_elbow_angle))} deg" if self.last_elbow_angle else "-- deg"
        cv2.putText(canvas, f"ELBOW: {elbow_txt}", (sx + pad, y2 + int(sec_h * 0.76)), font, 0.48, TEXT_DARK, 1, cv2.LINE_AA)

        if self.release_angles:
            avg_angle = round(np.mean(self.release_angles), 1)
            cv2.putText(canvas, f"AVG RELEASE: {avg_angle} deg", (sx + pad, y2 + int(sec_h * 0.90)), font, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)

        # Panel 3: Shot Speed
        y3 = 2 * sec_h
        cv2.putText(canvas, "SHOT SPEED", (sx + pad, y3 + 34), font, 0.58, ACCENT_ORANGE, 2, cv2.LINE_AA)
        if self.shot_speeds:
            last_speed = int(round(self.shot_speeds[-1]))
            avg_speed = int(round(np.mean(self.shot_speeds)))
            peak_speed = int(round(max(self.shot_speeds)))
            cv2.putText(canvas, f"{last_speed} KM/H", (sx + pad, y3 + int(sec_h * 0.52)), font, 1.20, TEXT_DARK, 3, cv2.LINE_AA)
            cv2.putText(canvas, f"AVG: {avg_speed} KM/H", (sx + pad, y3 + int(sec_h * 0.74)), font, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"PEAK: {peak_speed} KM/H", (sx + pad, y3 + int(sec_h * 0.86)), font, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "-- KM/H", (sx + pad, y3 + int(sec_h * 0.52)), font, 1.20, TEXT_MUTED, 3, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"FRAME {ctx.frame_idx + 1} / {max(ctx.total_frames, ctx.frame_idx + 1)}",
            (w + side_w - 135, h - 12),
            font, 0.38, TEXT_MUTED, 1, cv2.LINE_AA,
        )

        return canvas

    def get_summary(self) -> Dict[str, Any]:
        return {
            "sport": "basketball",
            "shots_attempted": self.shots_attempted,
            "shots_made": self.shots_made,
            "fg_pct": round(100.0 * self.shots_made / max(1, self.shots_attempted), 1),
            "avg_release_angle_deg": round(float(np.mean(self.release_angles)), 1) if self.release_angles else None,
            "avg_elbow_angle_deg": round(float(np.mean([a for a in self.elbow_angles if a is not None])), 1) if any(a is not None for a in self.elbow_angles) else None,
            "avg_shot_speed_kmh": round(float(np.mean(self.shot_speeds)), 1) if self.shot_speeds else None,
            "peak_shot_speed_kmh": round(max(self.shot_speeds), 1) if self.shot_speeds else None,
        }
