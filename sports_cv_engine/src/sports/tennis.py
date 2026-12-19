"""Tennis Stroke, Speed, and Shot Placement Analyzer plugin."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.base_sport import BaseSportAnalyzer, SportRegistry
from ..core.biomechanics import BiomechanicsCoach, BiomechanicsReport
from ..core.calibration import ShotSpeedWindow, SpeedEstimator, WallZoneMapper
from ..core.hud import (
    ACCENT_BLUE,
    BG_LIGHT,
    BORDER_DARK,
    TEXT_DARK,
    TEXT_MUTED,
    draw_shot_placement_map,
    draw_skeleton,
    draw_speed_bar_chart,
    draw_velocity_trail,
)
from ..core.tracker import BallKalmanTracker
from ..core.types import BallState, Detection, FrameContext, PoseResult, ShotEvent


# Unit vectors (image coordinates, y grows downward) for analytics.wall_direction
_WALL_DIRECTIONS: Dict[str, Tuple[float, float]] = {
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
    "up": (0.0, -1.0),
    "down": (0.0, 1.0),
}


@SportRegistry.register("tennis")
class TennisAnalyzer(BaseSportAnalyzer):
    """Tracks tennis ball speed, forehand vs. backhand strokes, shot placement, and body pose."""

    def __init__(self, config: Dict[str, Any], fps: float, width: int, height: int) -> None:
        super().__init__(config, fps, width, height)
        cal_cfg = config.get("calibration", {})
        ana_cfg = config.get("analytics", {})
        pose_cfg = config.get("pose", {})

        self.dominant_hand = str(pose_cfg.get("dominant_hand", "right")).lower()
        self.min_stroke_gap = int(ana_cfg.get("min_stroke_gap_frames", 15))
        self.impact_speed_thresh = float(ana_cfg.get("impact_speed_threshold_kmh", 25.0))
        # Image direction the ball travels when it is hit toward the wall.
        wall_dir = str(ana_cfg.get("wall_direction", "left")).lower()
        if wall_dir not in _WALL_DIRECTIONS:
            raise ValueError(
                f"analytics.wall_direction must be one of {sorted(_WALL_DIRECTIONS)}, got '{wall_dir}'"
            )
        self.wall_dir = _WALL_DIRECTIONS[wall_dir]
        self.shot_window = ShotSpeedWindow(fps, window_s=float(ana_cfg.get("shot_speed_window_s", 0.2)))
        self._window_stroke_type: Optional[str] = None
        self._window_event: Optional[ShotEvent] = None

        self.tracker = BallKalmanTracker(
            max_missing_frames=8,
            trail_length=int(ana_cfg.get("trail_length", 22)),
        )
        self.speed_est = SpeedEstimator(
            fps=fps,
            pixels_per_meter=float(cal_cfg.get("pixels_per_meter", 85.0)),
            max_valid_speed_kmh=float(ana_cfg.get("max_valid_speed_kmh", 220.0)),
        )
        default_zone = [[0.12, 0.08], [0.92, 0.08], [0.92, 0.38], [0.12, 0.38]]
        self.zone_mapper = WallZoneMapper(cal_cfg.get("target_zone_norm", default_zone))

        self.coach = BiomechanicsCoach()
        self.forehand_count = 0
        self.backhand_count = 0
        self.unclassified_count = 0
        self.forehand_speeds: List[float] = []
        self.backhand_speeds: List[float] = []
        self.form_scores: List[float] = []
        self.last_report: Optional[BiomechanicsReport] = None
        self.peak_speed_kmh = 0.0
        self.last_shot_speed_kmh: Optional[float] = None
        self.last_stroke_frame = -self.min_stroke_gap
        self.prev_toward_wall: float = 0.0
        self.ball_moving_toward_wall: bool = False
        self.awaiting_wall_impact: bool = False
        self.pending_stroke_event: Optional[ShotEvent] = None
        self.current_ball: Optional[BallState] = None

    def _pick_best_detection(self, detections: List[Detection], label: str) -> Optional[Detection]:
        matches = [d for d in detections if d.label == label]
        if not matches:
            return None
        return max(matches, key=lambda d: d.confidence)

    def _classify_stroke(self, pose: Optional[PoseResult], ball: BallState) -> str:
        """Classify forehand vs. backhand from dominant wrist relative to torso midline."""
        if pose and pose.detected:
            lh = pose.landmarks_px.get("left_hip")
            rh = pose.landmarks_px.get("right_hip")
            wrist_key = "right_wrist" if self.dominant_hand == "right" else "left_wrist"
            wrist = pose.landmarks_px.get(wrist_key)
            if lh and rh and wrist:
                torso_cx = 0.5 * (lh[0] + rh[0])
                is_right_side = wrist[0] >= torso_cx
                if self.dominant_hand == "right":
                    return "forehand" if is_right_side else "backhand"
                return "forehand" if not is_right_side else "backhand"

        # Pose not visible: do not guess. Counted separately as "unclassified".
        return "unknown"

    def _finalize_stroke_speed(self) -> None:
        """Commit the peak speed measured in the post-launch window to the session stats."""
        if self._window_stroke_type is None:
            return
        self.shot_window.active = False
        shot_speed = self.shot_window.peak_speed_kmh
        if self._window_stroke_type == "forehand":
            self.forehand_speeds.append(shot_speed)
        elif self._window_stroke_type == "backhand":
            self.backhand_speeds.append(shot_speed)
        self.peak_speed_kmh = max(self.peak_speed_kmh, shot_speed)
        self._window_stroke_type = None
        self._window_event = None

    def process_frame(self, frame: np.ndarray, ctx: FrameContext) -> Dict[str, Any]:
        ball_det = self._pick_best_detection(ctx.detections, "ball")
        measurement = ball_det.center if ball_det else None
        diam = ball_det.diameter_px if ball_det else None
        ball_state = self.tracker.update(measurement, diameter_px=diam)
        self.current_ball = ball_state

        live_speed = 0.0
        if ball_state is not None:
            live_speed = self.speed_est.speed_from_2d_velocity(ball_state.vx, ball_state.vy)
            ball_state.speed_kmh = live_speed

            # Velocity component toward the wall (pixels/frame); negative = coming back
            toward_wall = ball_state.vx * self.wall_dir[0] + ball_state.vy * self.wall_dir[1]

            # Refine the open stroke's speed with the peak seen since launch
            if self.shot_window.active and self._window_event is not None:
                closed = self.shot_window.update(ctx.frame_idx, live_speed, ball_state.vx, ball_state.vy)
                self._window_event.speed_kmh = self.shot_window.peak_speed_kmh
                self.last_shot_speed_kmh = self.shot_window.peak_speed_kmh
                if closed:
                    self._finalize_stroke_speed()

            if toward_wall < -0.5:
                self.ball_moving_toward_wall = False

            # Detect stroke launch using hysteresis so Kalman smoothing never misses the transition
            going_to_wall = toward_wall > 2.0
            enough_gap = (ctx.frame_idx - self.last_stroke_frame) >= self.min_stroke_gap

            if going_to_wall and not self.ball_moving_toward_wall and enough_gap and live_speed >= self.impact_speed_thresh:
                self.ball_moving_toward_wall = True
                stroke_type = self._classify_stroke(ctx.pose, ball_state)
                event_id = len(self.events) + 1
                # Provisional speed; refined to the peak over the next few frames
                # (no artificial floor: report what was measured).
                self._finalize_stroke_speed()
                shot_speed = live_speed
                self.shot_window.start(ctx.frame_idx, live_speed, ball_state.vx, ball_state.vy)
                self._window_stroke_type = stroke_type

                if stroke_type == "forehand":
                    self.forehand_count += 1
                elif stroke_type == "backhand":
                    self.backhand_count += 1
                else:
                    self.unclassified_count += 1

                self.last_shot_speed_kmh = shot_speed
                self.last_stroke_frame = ctx.frame_idx

                report = None
                if ctx.pose and ctx.pose.detected:
                    report = self.coach.evaluate(
                        ctx.pose.joint_angles,
                        sport="tennis",
                        stroke_type=stroke_type,
                        dominant_hand=self.dominant_hand,
                    )
                    self.last_report = report
                    self.form_scores.append(report.form_score)

                ev = ShotEvent(
                    event_id=event_id,
                    frame_idx=ctx.frame_idx,
                    timestamp_s=ctx.frame_idx / max(1.0, ctx.fps),
                    event_type=stroke_type,
                    speed_kmh=shot_speed,
                    metadata={
                        "joint_angles": ctx.pose.joint_angles.to_dict() if ctx.pose and ctx.pose.detected else {},
                        "biomechanics": report.to_dict() if report else None,
                    },
                )
                self.events.append(ev)
                self._window_event = ev
                self.pending_stroke_event = ev
                self.awaiting_wall_impact = True

            # Detect wall impact (ball reverses from moving left toward wall to rebounding right)
            if self.awaiting_wall_impact and self.pending_stroke_event is not None:
                if self.prev_toward_wall > 1.5 and toward_wall <= 0.0:
                    norm_pt = self.zone_mapper.map_point(ball_state.x, ball_state.y, ctx.width, ctx.height)
                    self.pending_stroke_event.placement_norm = norm_pt
                    self.pending_stroke_event.impact_px = (ball_state.x, ball_state.y)
                    self.awaiting_wall_impact = False
                    self.pending_stroke_event = None

            self.prev_toward_wall = toward_wall
        elif self.shot_window.active:
            # Ball lost: keep the best speed measured so far
            self._finalize_stroke_speed()

        return {
            "strokes": len(self.events),
            "forehand": self.forehand_count,
            "backhand": self.backhand_count,
            "live_speed_kmh": round(live_speed, 1),
            "last_shot_speed_kmh": round(self.last_shot_speed_kmh, 1) if self.last_shot_speed_kmh else None,
            "peak_speed_kmh": round(self.peak_speed_kmh, 1),
        }

    def render_frame(self, frame: np.ndarray, ctx: FrameContext, telemetry: Dict[str, Any]) -> np.ndarray:
        import cv2

        hud_cfg = self.config.get("hud", {})
        video = frame.copy()

        # 1. Draw skeleton overlay
        if hud_cfg.get("show_skeleton", True):
            draw_skeleton(video, ctx.pose, color=(255, 255, 255), thickness=2)

        # 2. Draw ball trajectory trail & current ball ring
        if hud_cfg.get("show_ball_trail", True):
            draw_velocity_trail(video, self.tracker.get_trail(), fps=ctx.fps)

        if self.current_ball is not None:
            bx, by = int(self.current_ball.x), int(self.current_ball.y)
            cv2.circle(video, (bx, by), 18, (220, 45, 35), 2, cv2.LINE_AA)

        # 3. Draw numbered wall-impact markers directly on the video
        if hud_cfg.get("show_impact_markers", True):
            for ev in self.events:
                if ev.impact_px is not None:
                    ix, iy = int(ev.impact_px[0]), int(ev.impact_px[1])
                    cv2.circle(video, (ix, iy), 11, BG_LIGHT, -1, cv2.LINE_AA)
                    cv2.circle(video, (ix, iy), 11, ACCENT_BLUE, 2, cv2.LINE_AA)
                    lbl = str(ev.event_id)
                    cv2.putText(video, lbl, (ix - 4 * len(lbl), iy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ACCENT_BLUE, 1, cv2.LINE_AA)

        # 4. Compose bottom 5-panel dashboard
        h, w = video.shape[:2]
        panel_h = max(240, int(h * float(hud_cfg.get("panel_height_ratio", 0.42))))
        canvas = np.full((h + panel_h, w, 3), BG_LIGHT, dtype=np.uint8)
        canvas[:h, :w] = video

        top_row_h = int(panel_h * 0.48)
        y_mid = h + top_row_h
        col_w = w // 3
        half_w = w // 2

        # Grid borders
        cv2.line(canvas, (0, h), (w, h), BORDER_DARK, 2)
        cv2.line(canvas, (0, y_mid), (w, y_mid), BORDER_DARK, 2)
        cv2.line(canvas, (col_w, h), (col_w, y_mid), BORDER_DARK, 2)
        cv2.line(canvas, (2 * col_w, h), (2 * col_w, y_mid), BORDER_DARK, 2)
        cv2.line(canvas, (half_w, y_mid), (half_w, h + panel_h), BORDER_DARK, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        # Panel 1: strokes + live form score
        cv2.putText(canvas, "strokes", (16, h + 28), font, 0.55, ACCENT_BLUE, 2, cv2.LINE_AA)
        cv2.putText(canvas, str(len(self.events)), (18, h + int(top_row_h * 0.68)), font, 1.55, TEXT_DARK, 3, cv2.LINE_AA)
        if self.last_report is not None:
            form_txt = f"form: {int(round(self.last_report.form_score))}/100 ({self.last_report.grade})"
            cv2.putText(canvas, form_txt, (16, h + int(top_row_h * 0.88)), font, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)

        # Panel 2: forehand / backhand
        cv2.putText(canvas, "forehand / backhand", (col_w + 16, h + 28), font, 0.55, ACCENT_BLUE, 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{self.forehand_count} / {self.backhand_count}",
            (col_w + 18, h + int(top_row_h * 0.72)),
            font,
            1.45,
            TEXT_DARK,
            3,
            cv2.LINE_AA,
        )

        # Panel 3: shot speed + peak + averages
        p3_x = 2 * col_w + 16
        cv2.putText(canvas, "shot speed", (p3_x, h + 28), font, 0.55, ACCENT_BLUE, 2, cv2.LINE_AA)
        spd_txt = f"{int(round(self.last_shot_speed_kmh))}" if self.last_shot_speed_kmh else "--"
        cv2.putText(canvas, spd_txt, (p3_x, h + int(top_row_h * 0.62)), font, 1.45, TEXT_DARK, 3, cv2.LINE_AA)
        if self.last_shot_speed_kmh:
            cv2.putText(canvas, "km/h", (p3_x + 86, h + int(top_row_h * 0.62)), font, 0.55, TEXT_MUTED, 1, cv2.LINE_AA)

        fh_avg = f"{int(round(np.mean(self.forehand_speeds)))} km/h" if self.forehand_speeds else "-- km/h"
        bh_avg = f"{int(round(np.mean(self.backhand_speeds)))} km/h" if self.backhand_speeds else "-- km/h"
        pk_txt = f"{int(round(self.peak_speed_kmh))} km/h" if self.peak_speed_kmh > 0 else "-- km/h"
        sub_y = h + int(top_row_h * 0.78)
        cv2.putText(canvas, f"peak: {pk_txt}", (p3_x, sub_y), font, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"forehand avg: {fh_avg}", (p3_x, sub_y + 15), font, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"backhand avg: {bh_avg}", (p3_x, sub_y + 30), font, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)

        # Bottom Left: speed history bar chart
        draw_speed_bar_chart(canvas, self.events, (0, y_mid, half_w, h + panel_h))

        # Bottom Right: shot placement map + frame counter
        draw_shot_placement_map(canvas, self.events, (half_w, y_mid, w, h + panel_h))
        cv2.putText(
            canvas,
            f"frame {ctx.frame_idx + 1} / {max(ctx.total_frames, ctx.frame_idx + 1)}",
            (w - 135, h + panel_h - 8),
            font,
            0.38,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

        return canvas

    def get_summary(self) -> Dict[str, Any]:
        self._finalize_stroke_speed()
        return {
            "sport": "tennis",
            "total_strokes": len(self.events),
            "forehand_count": self.forehand_count,
            "backhand_count": self.backhand_count,
            "unclassified_stroke_count": self.unclassified_count,
            "peak_speed_kmh": round(self.peak_speed_kmh, 1),
            "forehand_avg_kmh": round(float(np.mean(self.forehand_speeds)), 1) if self.forehand_speeds else None,
            "backhand_avg_kmh": round(float(np.mean(self.backhand_speeds)), 1) if self.backhand_speeds else None,
            "avg_form_score": round(float(np.mean(self.form_scores)), 1) if self.form_scores else None,
            "latest_biomechanics_report": self.last_report.to_dict() if self.last_report else None,
        }
