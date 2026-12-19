"""Soccer Shooting, Goal-Line Crossing, and Biomechanics Coach plugin."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.base_sport import BaseSportAnalyzer, SportRegistry
from ..core.biomechanics import BiomechanicsCoach, BiomechanicsReport
from ..core.calibration import MonocularDepthCalibrator, ShotSpeedWindow, SpeedEstimator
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
    draw_pose_snapshot_card,
    draw_skeleton,
)
from ..core.tracker import BallKalmanTracker
from ..core.types import BallState, Detection, FrameContext, PoseResult, ShotEvent


@SportRegistry.register("soccer")
class SoccerAnalyzer(BaseSportAnalyzer):
    """Detects ball/net/player, tracks 3D distance to goal line, shot speed, goal crossings, and contact pose angles."""

    def __init__(self, config: Dict[str, Any], fps: float, width: int, height: int) -> None:
        super().__init__(config, fps, width, height)
        cal_cfg = config.get("calibration", {})
        ana_cfg = config.get("analytics", {})
        pose_cfg = config.get("pose", {})

        self.player_tag = str(pose_cfg.get("player_tag", "AA"))
        self.goal_width_m = float(cal_cfg.get("goal_width_m", 7.32))
        self.goal_height_m = float(cal_cfg.get("goal_height_m", 2.44))
        self.contact_jump_kmh = float(ana_cfg.get("contact_speed_jump_kmh", 18.0))
        self.goal_tol_m = float(ana_cfg.get("goal_line_tolerance_m", 0.6))

        self.tracker = BallKalmanTracker(
            max_missing_frames=10,
            trail_length=int(ana_cfg.get("trail_length", 18)),
        )
        self.calibrator = MonocularDepthCalibrator(
            frame_width=width,
            frame_height=height,
            ball_diameter_m=float(cal_cfg.get("ball_diameter_m", 0.22)),
            camera_fov_deg=float(cal_cfg.get("camera_fov_deg", 65.0)),
        )
        max_speed = float(ana_cfg.get("max_valid_speed_kmh", 160.0))
        # 2D fallback (used when depth can't be estimated). The video pipeline may
        # auto-calibrate its pixels_per_meter from the player's height.
        self.speed_est = SpeedEstimator(
            fps=fps,
            pixels_per_meter=float(cal_cfg.get("pixels_per_meter", 60.0)),
            max_valid_speed_kmh=max_speed,
        )
        # Separate estimator for 3D speed so the two kinds of measurement never share
        # one smoothing window (they used to, which blended 2D and 3D values).
        self.speed_est_3d = SpeedEstimator(fps=fps, max_valid_speed_kmh=max_speed)
        # Kick speed = peak over a short window after contact (speed lags at contact)
        self.kick_window = ShotSpeedWindow(fps, window_s=float(ana_cfg.get("shot_speed_window_s", 0.2)))
        self._kick_event: Optional[ShotEvent] = None

        self.net_bbox: Optional[Tuple[float, float, float, float]] = None
        self.current_ball: Optional[BallState] = None
        self.current_ball_det: Optional[Detection] = None
        self.current_player_det: Optional[Detection] = None

        self.peak_shot_speed_kmh: float = 0.0
        self.current_speed_kmh: float = 0.0
        self.prev_speed_kmh: float = 0.0
        self.was_stationary: bool = True
        self.distance_to_goal_m: Optional[float] = None
        self.ball_xyz: Optional[Tuple[float, float, float]] = None

        self.coach = BiomechanicsCoach()
        self.contact_pose: Optional[PoseResult] = None
        self.contact_report: Optional[BiomechanicsReport] = None
        self.contact_frame_idx: Optional[int] = None
        self.goal_scored: bool = False
        self.goal_cross_xz: Optional[Tuple[float, float]] = None
        self.goal_cross_px: Optional[Tuple[int, int]] = None

    def _pick_best(self, detections: List[Detection], label: str) -> Optional[Detection]:
        matches = [d for d in detections if d.label == label]
        if not matches:
            return None
        return max(matches, key=lambda d: d.confidence)

    def _smooth_net_bbox(self, det: Optional[Detection]) -> None:
        if det is None:
            return
        if self.net_bbox is None:
            self.net_bbox = det.bbox
        else:
            alpha = 0.25
            self.net_bbox = tuple(
                alpha * n + (1.0 - alpha) * o for n, o in zip(det.bbox, self.net_bbox)
            )  # type: ignore[assignment]

    def _is_inside_goal_2d(self, x: float, y: float) -> bool:
        if self.net_bbox is None:
            return False
        gx1, gy1, gx2, gy2 = self.net_bbox
        return gx1 <= x <= gx2 and gy1 <= y <= gy2

    def process_frame(self, frame: np.ndarray, ctx: FrameContext) -> Dict[str, Any]:
        net_det = self._pick_best(ctx.detections, "net")
        ball_det = self._pick_best(ctx.detections, "ball")
        player_det = self._pick_best(ctx.detections, "player")

        self._smooth_net_bbox(net_det)
        self.current_ball_det = ball_det
        self.current_player_det = player_det

        measurement = ball_det.center if ball_det else None
        diam = ball_det.diameter_px if ball_det else None
        ball_state = self.tracker.update(measurement, diameter_px=diam)
        self.current_ball = ball_state

        if ball_state is not None:
            xyz = self.calibrator.project_ball_3d(
                ball_x_px=ball_state.x,
                ball_y_px=ball_state.y,
                ball_diameter_px=ball_state.diameter_px,
                goal_bbox=self.net_bbox,
                goal_width_m=self.goal_width_m,
            )
            self.ball_xyz = xyz
            ball_state.world_xyz = xyz

            # Blend 3D speed with 2D fallback for robustness
            spd_3d = self.speed_est_3d.speed_from_3d_position(xyz)
            spd_2d = self.speed_est.speed_from_2d_velocity(ball_state.vx, ball_state.vy)
            self.current_speed_kmh = spd_3d if spd_3d > 0.5 else spd_2d
            ball_state.speed_kmh = self.current_speed_kmh

            if self.current_speed_kmh > self.peak_shot_speed_kmh:
                self.peak_shot_speed_kmh = self.current_speed_kmh

            if self.kick_window.active and self._kick_event is not None:
                self.kick_window.update(ctx.frame_idx, self.current_speed_kmh, ball_state.vx, ball_state.vy)
                self._kick_event.speed_kmh = self.kick_window.peak_speed_kmh

            # Distance to goal line (meters)
            if xyz is not None:
                self.distance_to_goal_m = max(0.0, -xyz[1])
            else:
                self.distance_to_goal_m = None

            # Capture Pose at Contact on sharp kick acceleration or stationary -> launch transition
            if self.current_speed_kmh < 6.0:
                self.was_stationary = True

            sharp_jump = (self.current_speed_kmh - self.prev_speed_kmh) >= self.contact_jump_kmh
            launch_from_rest = self.was_stationary and self.current_speed_kmh >= self.contact_jump_kmh
            if (
                self.contact_pose is None
                and ctx.pose is not None
                and ctx.pose.detected
                and (sharp_jump or launch_from_rest)
            ):
                self.was_stationary = False
                self.contact_pose = ctx.pose
                self.contact_report = self.coach.evaluate(ctx.pose.joint_angles, sport="soccer")
                self.contact_frame_idx = ctx.frame_idx
                kick_ev = ShotEvent(
                    event_id=len(self.events) + 1,
                    frame_idx=ctx.frame_idx,
                    timestamp_s=ctx.frame_idx / max(1.0, ctx.fps),
                    event_type="kick_contact",
                    speed_kmh=self.current_speed_kmh,
                    impact_px=(ball_state.x, ball_state.y),
                    metadata={
                        "joint_angles": ctx.pose.joint_angles.to_dict(),
                        "biomechanics": self.contact_report.to_dict(),
                    },
                )
                self.events.append(kick_ev)
                self._kick_event = kick_ev
                self.kick_window.start(ctx.frame_idx, self.current_speed_kmh, ball_state.vx, ball_state.vy)

            # Goal-line crossing detection
            if (
                not self.goal_scored
                and xyz is not None
                and self.distance_to_goal_m is not None
                and self.distance_to_goal_m <= self.goal_tol_m
                and self._is_inside_goal_2d(ball_state.x, ball_state.y)
                and 0.0 <= xyz[2] <= self.goal_height_m + 0.35
            ):
                self.goal_scored = True
                self.goal_cross_xz = (xyz[0], xyz[2])
                self.goal_cross_px = (int(ball_state.x), int(ball_state.y))
                self.events.append(
                    ShotEvent(
                        event_id=len(self.events) + 1,
                        frame_idx=ctx.frame_idx,
                        timestamp_s=ctx.frame_idx / max(1.0, ctx.fps),
                        event_type="goal",
                        speed_kmh=self.peak_shot_speed_kmh,
                        impact_px=(ball_state.x, ball_state.y),
                        metadata={
                            "cross_x_m": round(xyz[0], 2),
                            "cross_z_m": round(xyz[2], 2),
                        },
                    )
                )

            self.prev_speed_kmh = self.current_speed_kmh
        else:
            self.ball_xyz = None
            self.distance_to_goal_m = None
            self.current_speed_kmh = 0.0

        return {
            "peak_shot_speed_kmh": round(self.peak_shot_speed_kmh, 1),
            "current_speed_kmh": round(self.current_speed_kmh, 1),
            "ball_px": round(ball_state.diameter_px, 1) if ball_state else None,
            "distance_to_goal_m": round(self.distance_to_goal_m, 2) if self.distance_to_goal_m is not None else None,
            "goal_scored": self.goal_scored,
        }

    def render_frame(self, frame: np.ndarray, ctx: FrameContext, telemetry: Dict[str, Any]) -> np.ndarray:
        import cv2

        hud_cfg = self.config.get("hud", {})
        video = frame.copy()
        h, w = video.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # 1. Draw net bounding box (green)
        if self.net_bbox is not None:
            nx1, ny1, nx2, ny2 = [int(v) for v in self.net_bbox]
            cv2.rectangle(video, (nx1, ny1), (nx2, ny2), (45, 200, 45), 2)
            cv2.putText(video, "net", (nx1, max(18, ny1 - 6)), font, 0.55, (45, 200, 45), 2, cv2.LINE_AA)

        # 2. Draw ball bounding box (blue)
        if self.current_ball is not None:
            r = max(8, int(self.current_ball.diameter_px * 0.5))
            bx, by = int(self.current_ball.x), int(self.current_ball.y)
            cv2.rectangle(video, (bx - r, by - r), (bx + r, by + r), (225, 55, 35), 2)
            cv2.putText(video, "ball", (bx - r, max(18, by - r - 6)), font, 0.55, (225, 55, 35), 2, cv2.LINE_AA)

        # 3. Draw player skeleton + red triangle pointer + tag
        if hud_cfg.get("show_skeleton", True):
            draw_skeleton(video, ctx.pose, color=(255, 255, 255), thickness=2)

        if self.current_player_det is not None:
            px1, py1, px2, _ = [int(v) for v in self.current_player_det.bbox]
            pcx = (px1 + px2) // 2
            tri = np.array([[pcx, py1 - 6], [pcx - 10, py1 - 24], [pcx + 10, py1 - 24]], dtype=np.int32)
            cv2.fillPoly(video, [tri], ACCENT_RED)
            cv2.putText(video, self.player_tag, (pcx - 14, max(20, py1 - 30)), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        # 4. Draw red target reticle where ball crossed goal line
        if self.goal_scored and self.goal_cross_px is not None:
            draw_crosshair_reticle(video, self.goal_cross_px, radius=14, color=ACCENT_RED)

        # 5. Bottom-left Contact Pose & Joint Angles inset cards (appear once ball is struck)
        if self.contact_pose is not None:
            inset_h = max(110, int(h * 0.17))
            inset_y2 = h - 14
            inset_y1 = inset_y2 - inset_h
            pose_w = max(105, int(w * 0.26))
            if hud_cfg.get("show_contact_pose_inset", True):
                draw_pose_snapshot_card(video, self.contact_pose, (14, inset_y1, 14 + pose_w, inset_y2))
            if hud_cfg.get("show_joint_angles_table", True):
                tbl_x1 = 26 + pose_w
                tbl_x2 = w - 14
                if tbl_x2 - tbl_x1 > 160:
                    draw_joint_angles_table(video, self.contact_pose.joint_angles, (tbl_x1, inset_y1, tbl_x2, inset_y2))

        # 6. Compose 3-panel right sidebar
        side_w = max(270, int(w * float(hud_cfg.get("sidebar_width_ratio", 0.43))))
        canvas = np.full((h, w + side_w, 3), BG_LIGHT, dtype=np.uint8)
        canvas[:h, :w] = video

        sec_h = h // 3
        sx = w
        cv2.line(canvas, (sx, 0), (sx, h), BORDER_DARK, 2)
        cv2.line(canvas, (sx, sec_h), (w + side_w, sec_h), BORDER_DARK, 2)
        cv2.line(canvas, (sx, 2 * sec_h), (w + side_w, 2 * sec_h), BORDER_DARK, 2)

        pad = 16
        # Section 1: SHOT SPEED
        cv2.putText(canvas, "SHOT SPEED", (sx + pad, 34), font, 0.58, ACCENT_ORANGE, 2, cv2.LINE_AA)
        pk_str = f"{int(round(self.peak_shot_speed_kmh))} KM/H" if self.peak_shot_speed_kmh > 1.0 else "-- KM/H"
        cv2.putText(canvas, pk_str, (sx + pad, int(sec_h * 0.54)), font, 1.35, TEXT_DARK, 3, cv2.LINE_AA)
        cur_str = f"{int(round(self.current_speed_kmh))} KM/H" if self.current_ball else "-- KM/H"
        px_str = f"{self.current_ball.diameter_px:.1f}" if self.current_ball else "--"
        cv2.putText(canvas, f"CURRENT SPEED: {cur_str}", (sx + pad, int(sec_h * 0.74)), font, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"BALL PX: {px_str}", (sx + pad, int(sec_h * 0.85)), font, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)

        # Section 2: BALL DISTANCE TO GOAL LINE
        y2 = sec_h
        cv2.putText(canvas, "BALL DISTANCE TO", (sx + pad, y2 + 30), font, 0.55, ACCENT_ORANGE, 2, cv2.LINE_AA)
        cv2.putText(canvas, "GOAL LINE", (sx + pad, y2 + 54), font, 0.55, ACCENT_ORANGE, 2, cv2.LINE_AA)
        dist_str = f"{self.distance_to_goal_m:.1f} M" if self.distance_to_goal_m is not None else "-- M"
        cv2.putText(canvas, dist_str, (sx + pad, y2 + int(sec_h * 0.62)), font, 1.45, TEXT_DARK, 3, cv2.LINE_AA)
        if self.ball_xyz is not None:
            coord_str = f"X: {self.ball_xyz[0]:.2f}M  Y: {self.ball_xyz[1]:.2f}M  Z: {self.ball_xyz[2]:.2f}M"
        else:
            coord_str = "COORDS: UNKNOWN"
        cv2.putText(canvas, coord_str, (sx + pad, y2 + int(sec_h * 0.82)), font, 0.39, TEXT_MUTED, 1, cv2.LINE_AA)

        # Section 3: GOAL?
        y3 = 2 * sec_h
        cv2.putText(canvas, "GOAL?", (sx + pad, y3 + 34), font, 0.58, ACCENT_ORANGE, 2, cv2.LINE_AA)
        if self.goal_scored:
            cv2.putText(canvas, "GOAL!!", (sx + pad, y3 + int(sec_h * 0.58)), font, 1.55, ACCENT_GREEN, 3, cv2.LINE_AA)
            if self.goal_cross_xz:
                cv2.putText(
                    canvas,
                    f"CROSS AT X: {self.goal_cross_xz[0]:.2f}M  Z: {self.goal_cross_xz[1]:.2f}M",
                    (sx + pad, y3 + int(sec_h * 0.76)),
                    font,
                    0.39,
                    TEXT_MUTED,
                    1,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(canvas, "NO", (sx + pad, y3 + int(sec_h * 0.58)), font, 1.55, TEXT_MUTED, 3, cv2.LINE_AA)
            cv2.putText(canvas, "CROSS DETECTOR: ACTIVE", (sx + pad, y3 + int(sec_h * 0.76)), font, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)

        if self.contact_report is not None:
            score_txt = f"FORM: {int(round(self.contact_report.form_score))}/100 ({self.contact_report.grade})"
            cv2.putText(canvas, score_txt, (sx + pad, y3 + int(sec_h * 0.87)), font, 0.46, ACCENT_ORANGE, 1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"FRAME {ctx.frame_idx + 1} / {max(ctx.total_frames, ctx.frame_idx + 1)}",
            (w + side_w - 135, h - 12),
            font,
            0.38,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

        return canvas

    def get_summary(self) -> Dict[str, Any]:
        return {
            "sport": "soccer",
            "peak_shot_speed_kmh": round(self.peak_shot_speed_kmh, 1),
            "goal_scored": self.goal_scored,
            "goal_cross_xz_m": (
                [round(self.goal_cross_xz[0], 2), round(self.goal_cross_xz[1], 2)]
                if self.goal_cross_xz
                else None
            ),
            "contact_frame": self.contact_frame_idx,
            "contact_joint_angles": (
                self.contact_pose.joint_angles.to_dict() if self.contact_pose else None
            ),
            "biomechanics_report": (
                self.contact_report.to_dict() if self.contact_report else None
            ),
        }
