"""Reusable minimalist editorial HUD drawing primitives built on OpenCV."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .pose import SKELETON_CONNECTIONS
from .types import JointAngles, PoseResult, ShotEvent

# BGR Color Palette matching the clean light-mode reference dashboards
BG_LIGHT = (245, 247, 247)       # #F7F7F5 off-white
BORDER_DARK = (30, 30, 30)       # #1E1E1E crisp hairline
TEXT_DARK = (28, 28, 28)         # #1C1C1C primary KPI text
TEXT_MUTED = (95, 95, 95)        # #5F5F5F secondary stats
ACCENT_BLUE = (180, 45, 20)      # Deep cobalt blue (tennis headers)
ACCENT_ORANGE = (35, 95, 215)    # Burnt orange (soccer headers)
ACCENT_GREEN = (55, 165, 45)     # Goal / latest marker green
ACCENT_PINK = (130, 50, 220)     # Contact pose magenta
ACCENT_RED = (40, 40, 230)       # High-speed / reticle red


def speed_to_bgr(speed_kmh: float, max_speed: float = 110.0) -> Tuple[int, int, int]:
    """Map ball speed (km/h) to a blue -> cyan -> yellow -> orange -> red gradient (BGR)."""
    ratio = min(1.0, max(0.0, speed_kmh / max(1.0, max_speed)))
    if ratio < 0.35:
        return (215, 175, 40)    # cyan-blue
    if ratio < 0.55:
        return (75, 195, 185)    # yellow-green
    if ratio < 0.72:
        return (55, 195, 235)    # amber-yellow
    if ratio < 0.88:
        return (40, 130, 245)    # orange
    return (35, 55, 235)         # hot red


def draw_skeleton(
    canvas: np.ndarray,
    pose: Optional[PoseResult],
    color: Tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
) -> None:
    if pose is None or not pose.detected:
        return
    import cv2

    lm = pose.landmarks_px
    for start_name, end_name in SKELETON_CONNECTIONS:
        p1 = lm.get(start_name)
        p2 = lm.get(end_name)
        if p1 and p2 and p1[2] >= 0.25 and p2[2] >= 0.25:
            cv2.line(canvas, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, thickness, cv2.LINE_AA)
    for _, (x, y, vis) in lm.items():
        if vis >= 0.25:
            cv2.circle(canvas, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)


def draw_velocity_trail(
    canvas: np.ndarray,
    trail: List[Tuple[float, float, float]],
    fps: float = 30.0,
) -> None:
    if len(trail) < 2:
        return
    import cv2

    for i in range(1, len(trail)):
        x1, y1, _ = trail[i - 1]
        x2, y2, v_px = trail[i]
        approx_kmh = v_px * fps * 0.045
        color = speed_to_bgr(approx_kmh)
        thickness = max(2, int(2 + 3 * (i / len(trail))))
        cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness, cv2.LINE_AA)


def draw_crosshair_reticle(
    canvas: np.ndarray, center: Tuple[int, int], radius: int = 14, color: Tuple[int, int, int] = ACCENT_RED
) -> None:
    import cv2

    cx, cy = center
    cv2.circle(canvas, (cx, cy), radius, color, 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), max(3, radius // 3), color, 2, cv2.LINE_AA)
    cv2.line(canvas, (cx - radius - 4, cy), (cx + radius + 4, cy), color, 2, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy - radius - 4), (cx, cy + radius + 4), color, 2, cv2.LINE_AA)


def draw_pose_snapshot_card(
    canvas: np.ndarray,
    pose: PoseResult,
    rect: Tuple[int, int, int, int],
    title: str = "Pose at Contact",
) -> None:
    """Render frozen magenta stick-figure snapshot inside a clean inset card."""
    import cv2

    x1, y1, x2, y2 = rect
    cv2.rectangle(canvas, (x1, y1), (x2, y2), BG_LIGHT, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), BORDER_DARK, 2)
    cv2.putText(canvas, title, (x1 + 8, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, ACCENT_ORANGE, 1, cv2.LINE_AA)

    pts = [(v[0], v[1]) for v in pose.landmarks_px.values() if v[2] >= 0.25]
    if not pts:
        return
    min_x = min(p[0] for p in pts)
    max_x = max(p[0] for p in pts)
    min_y = min(p[1] for p in pts)
    max_y = max(p[1] for p in pts)
    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)

    pad = 16
    box_w = max(10, (x2 - x1) - 2 * pad)
    box_h = max(10, (y2 - y1) - 2 * pad - 14)
    scale = min(box_w / span_x, box_h / span_y)

    def map_pt(name: str) -> Optional[Tuple[int, int]]:
        lm = pose.landmarks_px.get(name)
        if not lm or lm[2] < 0.25:
            return None
        px = int(x1 + pad + (lm[0] - min_x) * scale)
        py = int(y1 + pad + 12 + (lm[1] - min_y) * scale)
        return (px, py)

    for a, b in SKELETON_CONNECTIONS:
        pa, pb = map_pt(a), map_pt(b)
        if pa and pb:
            cv2.line(canvas, pa, pb, ACCENT_PINK, 2, cv2.LINE_AA)
    for name in pose.landmarks_px:
        p = map_pt(name)
        if p:
            cv2.circle(canvas, p, 3, ACCENT_PINK, -1, cv2.LINE_AA)


def draw_joint_angles_table(
    canvas: np.ndarray,
    angles: JointAngles,
    rect: Tuple[int, int, int, int],
) -> None:
    """Render the Left/Right joint angles table matching the soccer coaching HUD."""
    import cv2

    x1, y1, x2, y2 = rect
    cv2.rectangle(canvas, (x1, y1), (x2, y2), BG_LIGHT, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), BORDER_DARK, 2)

    w = x2 - x1
    h = y2 - y1
    col1 = x1 + int(w * 0.48)
    col2 = x1 + int(w * 0.74)
    row_h = h // 4

    for r in range(1, 4):
        ry = y1 + r * row_h
        cv2.line(canvas, (x1, ry), (x2, ry), BORDER_DARK, 1)
    cv2.line(canvas, (col1, y1), (col1, y2), BORDER_DARK, 1)
    cv2.line(canvas, (col2, y1), (col2, y2), BORDER_DARK, 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "Joint Angles", (x1 + 8, y1 + int(row_h * 0.68)), font, 0.42, ACCENT_ORANGE, 1, cv2.LINE_AA)
    cv2.putText(canvas, "Left Side", (col1 + 8, y1 + int(row_h * 0.68)), font, 0.40, ACCENT_ORANGE, 1, cv2.LINE_AA)
    cv2.putText(canvas, "Right Side", (col2 + 8, y1 + int(row_h * 0.68)), font, 0.40, ACCENT_ORANGE, 1, cv2.LINE_AA)

    def fmt(val: Optional[float]) -> str:
        return f"{int(round(val))} deg" if val is not None else "--"

    rows = [
        ("shoulder-to-hip", fmt(angles.shoulder_to_hip_left), fmt(angles.shoulder_to_hip_right)),
        ("hip-to-knee", fmt(angles.hip_to_knee_left), fmt(angles.hip_to_knee_right)),
        ("knee-to-ankle", fmt(angles.knee_to_ankle_left), fmt(angles.knee_to_ankle_right)),
    ]
    for idx, (label, left_s, right_s) in enumerate(rows, start=1):
        ry = y1 + idx * row_h + int(row_h * 0.68)
        cv2.putText(canvas, label, (x1 + 8, ry), font, 0.40, TEXT_DARK, 1, cv2.LINE_AA)
        cv2.putText(canvas, left_s, (col1 + 10, ry), font, 0.40, TEXT_DARK, 1, cv2.LINE_AA)
        cv2.putText(canvas, right_s, (col2 + 10, ry), font, 0.40, TEXT_DARK, 1, cv2.LINE_AA)


def draw_speed_bar_chart(
    canvas: np.ndarray,
    events: List[ShotEvent],
    rect: Tuple[int, int, int, int],
) -> None:
    """Render per-stroke speed history bar chart."""
    import cv2

    x1, y1, x2, y2 = rect
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "speed history", (x1 + 14, y1 + 26), font, 0.55, ACCENT_BLUE, 2, cv2.LINE_AA)

    max_spd = max([e.speed_kmh for e in events], default=0.0)
    if max_spd > 0:
        cv2.putText(canvas, f"max {int(round(max_spd))} km/h", (x2 - 120, y1 + 26), font, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)

    chart_x1, chart_y1 = x1 + 48, y1 + 46
    chart_x2, chart_y2 = x2 - 20, y2 - 34
    cv2.line(canvas, (chart_x1, chart_y1), (chart_x1, chart_y2), BORDER_DARK, 1)
    cv2.line(canvas, (chart_x1, chart_y2), (chart_x2, chart_y2), BORDER_DARK, 1)

    if not events:
        cv2.putText(canvas, "stroke #", ((chart_x1 + chart_x2) // 2 - 28, y2 - 10), font, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)
        return

    y_ceil = max(80.0, max_spd * 1.15)
    chart_w = max(20, chart_x2 - chart_x1)
    chart_h = max(20, chart_y2 - chart_y1)
    visible = events[-15:]
    bar_slot = chart_w / max(1, len(visible))
    bar_w = max(8, min(28, int(bar_slot * 0.65)))

    for i, ev in enumerate(visible):
        bh = int((ev.speed_kmh / y_ceil) * chart_h)
        bx1 = int(chart_x1 + i * bar_slot + (bar_slot - bar_w) * 0.5)
        by1 = chart_y2 - bh
        color = speed_to_bgr(ev.speed_kmh, max_speed=y_ceil)
        cv2.rectangle(canvas, (bx1, by1), (bx1 + bar_w, chart_y2), color, -1)
        cv2.putText(canvas, str(ev.event_id), (bx1 + 2, chart_y2 + 14), font, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)


def draw_shot_placement_map(
    canvas: np.ndarray,
    events: List[ShotEvent],
    rect: Tuple[int, int, int, int],
) -> None:
    """Render 2D target wall / court shot placement map with numbered impact circles."""
    import cv2

    x1, y1, x2, y2 = rect
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "shot placement", (x1 + 14, y1 + 26), font, 0.55, ACCENT_BLUE, 2, cv2.LINE_AA)

    box_x1, box_y1 = x1 + 16, y1 + 42
    box_x2, box_y2 = x2 - 16, y2 - 26
    cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), BORDER_DARK, 1)

    bw = max(10, box_x2 - box_x1)
    bh = max(10, box_y2 - box_y1)
    for idx, ev in enumerate(events):
        if ev.placement_norm is None:
            continue
        u, v = ev.placement_norm
        px = int(box_x1 + u * bw)
        py = int(box_y1 + v * bh)
        is_latest = idx == len(events) - 1
        ring_color = ACCENT_GREEN if is_latest else BORDER_DARK
        cv2.circle(canvas, (px, py), 11, BG_LIGHT, -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 11, ring_color, 2, cv2.LINE_AA)
        label = str(ev.event_id)
        cv2.putText(canvas, label, (px - 4 * len(label), py + 4), font, 0.38, ring_color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Basketball / Cricket / Badminton HUD helpers
# ---------------------------------------------------------------------------

def draw_arc_trajectory(
    canvas: np.ndarray,
    arc_points: List[Tuple[float, float]],
    color: Tuple[int, int, int] = ACCENT_ORANGE,
    thickness: int = 2,
) -> None:
    """Draw the shot arc trajectory as a polyline (basketball)."""
    if len(arc_points) < 2:
        return
    import cv2

    for i in range(1, len(arc_points)):
        pt1 = (int(arc_points[i - 1][0]), int(arc_points[i - 1][1]))
        pt2 = (int(arc_points[i][0]), int(arc_points[i][1]))
        alpha = 0.3 + 0.7 * (i / len(arc_points))
        t = max(1, int(thickness * alpha))
        cv2.line(canvas, pt1, pt2, color, t, cv2.LINE_AA)


def draw_pitch_map(
    canvas: np.ndarray,
    events: List[ShotEvent],
    rect: Tuple[int, int, int, int],
) -> None:
    """Render cricket pitch bounce map with color-coded length zones."""
    import cv2

    x1, y1, x2, y2 = rect
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "pitch map", (x1 + 14, y1 + 26), font, 0.55, ACCENT_ORANGE, 2, cv2.LINE_AA)

    # Draw stylized pitch rectangle
    pad_x, pad_y = 30, 42
    pitch_x1, pitch_y1 = x1 + pad_x, y1 + pad_y
    pitch_x2, pitch_y2 = x2 - pad_x, y2 - 26
    pitch_w = max(10, pitch_x2 - pitch_x1)
    pitch_h = max(10, pitch_y2 - pitch_y1)
    cv2.rectangle(canvas, (pitch_x1, pitch_y1), (pitch_x2, pitch_y2), BORDER_DARK, 1)

    # Draw length zone lines (horizontal guides)
    zone_boundaries = [0.30, 0.52, 0.72, 0.92]
    zone_labels = ["bouncer", "short", "good", "full", "yorker"]
    for i, boundary in enumerate(zone_boundaries):
        zy = int(pitch_y1 + boundary * pitch_h)
        cv2.line(canvas, (pitch_x1, zy), (pitch_x2, zy), TEXT_MUTED, 1)

    # Label zones on the right edge
    zone_mids = [0.15, 0.41, 0.62, 0.82, 0.96]
    for label, mid_y in zip(zone_labels, zone_mids):
        ty = int(pitch_y1 + mid_y * pitch_h + 4)
        cv2.putText(canvas, label[:3], (pitch_x2 + 4, ty), font, 0.28, TEXT_MUTED, 1, cv2.LINE_AA)

    # Length → color mapping
    length_colors = {
        "yorker": ACCENT_RED,
        "full": ACCENT_ORANGE,
        "good": ACCENT_GREEN,
        "short": ACCENT_BLUE,
        "bouncer": (180, 45, 180),  # purple-ish
    }

    for ev in events:
        if ev.placement_norm is None:
            continue
        u, v = ev.placement_norm
        px = int(pitch_x1 + u * pitch_w)
        py = int(pitch_y1 + v * pitch_h)
        pitch_length = ev.metadata.get("pitch_length", "unknown") if ev.metadata else "unknown"
        dot_color = length_colors.get(str(pitch_length), BORDER_DARK)
        cv2.circle(canvas, (px, py), 7, BG_LIGHT, -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 7, dot_color, 2, cv2.LINE_AA)
        cv2.putText(canvas, str(ev.event_id), (px - 3, py + 3), font, 0.30, dot_color, 1, cv2.LINE_AA)


def draw_court_heatmap(
    canvas: np.ndarray,
    events: List[ShotEvent],
    rect: Tuple[int, int, int, int],
) -> None:
    """Render badminton court landing heatmap with shot type color coding."""
    import cv2

    x1, y1, x2, y2 = rect
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "court heatmap", (x1 + 14, y1 + 26), font, 0.55, ACCENT_BLUE, 2, cv2.LINE_AA)

    # Draw stylized half-court rectangle
    pad_x, pad_y = 24, 42
    court_x1, court_y1 = x1 + pad_x, y1 + pad_y
    court_x2, court_y2 = x2 - pad_x, y2 - 26
    court_w = max(10, court_x2 - court_x1)
    court_h = max(10, court_y2 - court_y1)
    cv2.rectangle(canvas, (court_x1, court_y1), (court_x2, court_y2), BORDER_DARK, 1)

    # Draw court zones: net line (top), service lines, center line
    # Net line
    cv2.line(canvas, (court_x1, court_y1), (court_x2, court_y1), BORDER_DARK, 2)
    # Service line (at ~40% from net)
    svc_y = int(court_y1 + 0.40 * court_h)
    cv2.line(canvas, (court_x1, svc_y), (court_x2, svc_y), TEXT_MUTED, 1)
    # Center line
    mid_x = (court_x1 + court_x2) // 2
    cv2.line(canvas, (mid_x, court_y1), (mid_x, svc_y), TEXT_MUTED, 1)
    # Baseline
    cv2.line(canvas, (court_x1, court_y2), (court_x2, court_y2), BORDER_DARK, 2)

    # Zone labels
    cv2.putText(canvas, "net", (mid_x - 10, court_y1 + 14), font, 0.30, TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(canvas, "base", (mid_x - 12, court_y2 - 4), font, 0.30, TEXT_MUTED, 1, cv2.LINE_AA)

    # Shot type → color mapping
    shot_colors = {
        "smash": ACCENT_RED,
        "drop": ACCENT_ORANGE,
        "clear": ACCENT_BLUE,
        "drive": ACCENT_GREEN,
        "net_shot": TEXT_MUTED,
        "lob": (180, 130, 50),
    }

    for ev in events:
        if ev.placement_norm is None:
            continue
        u, v = ev.placement_norm
        px = int(court_x1 + u * court_w)
        py = int(court_y1 + v * court_h)
        shot_type = ev.event_type
        dot_color = shot_colors.get(shot_type, BORDER_DARK)
        cv2.circle(canvas, (px, py), 8, BG_LIGHT, -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 8, dot_color, 2, cv2.LINE_AA)
        cv2.putText(canvas, str(ev.event_id), (px - 3, py + 3), font, 0.28, dot_color, 1, cv2.LINE_AA)
