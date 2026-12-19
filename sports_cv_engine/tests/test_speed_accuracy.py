"""Accuracy tests on synthetic trajectories with a known true speed.

These check the speed maths, not the detector: the ball positions are generated
from a known motion, with a little pixel noise like a real detector box.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.sports  # noqa: F401,E402  (registers sport plugins)
from src.core.base_sport import SportRegistry  # noqa: E402
from src.core.calibration import ShotSpeedWindow, SpeedEstimator  # noqa: E402
from src.core.types import Detection, FrameContext  # noqa: E402

FPS = 30.0
W, H = 1280, 720


def _ball(x: float, y: float, d: float = 16.0) -> Detection:
    return Detection("ball", 0.9, (x - d / 2, y - d / 2, x + d / 2, y + d / 2))


def _tennis_config(**analytics):
    cfg = {"calibration": {"pixels_per_meter": 85.0}, "analytics": {"impact_speed_threshold_kmh": 20.0}}
    cfg["analytics"].update(analytics)
    return cfg


def _run_tennis(cfg, out_px_per_frame: float, axis: str = "x", sign: float = -1.0, seed: int = 0):
    """Ball comes back toward the player, then is hit toward the wall at a constant speed."""
    rng = np.random.default_rng(seed)
    analyzer = SportRegistry.create("tennis", config=cfg, fps=FPS, width=W, height=H)
    pos = 600.0 if axis == "x" else 500.0
    for f in range(60):
        pos += (-sign * 12.0) if f < 20 else (sign * out_px_per_frame)
        noisy = pos + rng.normal(0.0, 1.5)
        x, y = (noisy, 300.0) if axis == "x" else (640.0, noisy)
        ctx = FrameContext(f, 60, FPS, W, H, [_ball(x, y)], None)
        analyzer.process_frame(None, ctx)
    return analyzer


class TestTennisShotSpeed(unittest.TestCase):
    def test_fast_shot_speed_is_not_underestimated(self) -> None:
        # Before the post-launch speed window, a 57 km/h shot was reported as ~38 km/h.
        for px_per_frame in (30.0, 45.0, 70.0):
            truth = px_per_frame * FPS / 85.0 * 3.6
            analyzer = _run_tennis(_tennis_config(), px_per_frame)
            self.assertEqual(len(analyzer.events), 1)
            measured = analyzer.events[0].speed_kmh
            self.assertAlmostEqual(measured, truth, delta=truth * 0.06, msg=f"truth {truth:.1f}")
            self.assertAlmostEqual(analyzer.get_summary()["peak_speed_kmh"], measured, delta=0.1)

    def test_wall_direction_up(self) -> None:
        analyzer = _run_tennis(_tennis_config(wall_direction="up"), 45.0, axis="y", sign=-1.0)
        self.assertEqual(len(analyzer.events), 1)
        truth = 45.0 * FPS / 85.0 * 3.6
        self.assertAlmostEqual(analyzer.events[0].speed_kmh, truth, delta=truth * 0.06)

    def test_default_left_wall_ignores_upward_shot(self) -> None:
        analyzer = _run_tennis(_tennis_config(), 45.0, axis="y", sign=-1.0)
        self.assertEqual(len(analyzer.events), 0)

    def test_invalid_wall_direction_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SportRegistry.create("tennis", config=_tennis_config(wall_direction="sideways"), fps=FPS, width=W, height=H)


class TestShotSpeedWindow(unittest.TestCase):
    def test_keeps_peak_and_closes_after_window(self) -> None:
        win = ShotSpeedWindow(fps=30.0, window_s=0.2)
        win.start(10, 20.0, -5.0, 0.0)
        closed_at = None
        for f, spd in zip(range(11, 30), [30, 45, 50, 48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33]):
            if win.update(f, float(spd), -10.0, 0.0):
                closed_at = f
                break
        self.assertEqual(win.peak_speed_kmh, 50.0)
        self.assertEqual(closed_at, 16)

    def test_closes_when_ball_reverses(self) -> None:
        win = ShotSpeedWindow(fps=30.0)
        win.start(0, 20.0, -5.0, 0.0)
        self.assertFalse(win.update(1, 40.0, -8.0, 0.0))
        # Rebound off the wall: faster but opposite direction, must not count
        self.assertTrue(win.update(2, 90.0, 8.0, 0.0))
        self.assertEqual(win.peak_speed_kmh, 40.0)


class TestSoccer3DSpeed(unittest.TestCase):
    def test_3d_speed_with_box_jitter(self) -> None:
        # Before: 2D and 3D values shared one smoothing window and 3D speed came from
        # frame-to-frame differences, which read 54 km/h as ~62-64 km/h.
        f_px = (W / 2) / math.tan(math.radians(32.5))
        for v_ms in (15.0, 25.0):
            estimates = []
            for seed in range(10):
                rng = np.random.default_rng(seed)
                analyzer = SportRegistry.create("soccer", config={}, fps=FPS, width=W, height=H)
                lateral, depth = -3.0, 14.0
                speeds = []
                for f in range(24):
                    if f >= 5:
                        lateral += v_ms / FPS
                    d = f_px * 0.22 / depth + rng.normal(0.0, 1.0)
                    u = W / 2 + f_px * lateral / depth + rng.normal(0.0, 0.5)
                    ctx = FrameContext(f, 24, FPS, W, H, [_ball(u, 400.0, d)], None)
                    tel = analyzer.process_frame(None, ctx)
                    if f >= 14:
                        speeds.append(tel["current_speed_kmh"])
                estimates.append(float(np.median(speeds)))
            truth = v_ms * 3.6
            self.assertAlmostEqual(float(np.median(estimates)), truth, delta=truth * 0.06)

    def test_3d_speed_needs_three_points(self) -> None:
        est = SpeedEstimator(fps=30.0)
        self.assertEqual(est.speed_from_3d_position((0.0, 0.0, 0.0)), 0.0)
        self.assertEqual(est.speed_from_3d_position((0.1, 0.0, 0.0)), 0.0)
        self.assertAlmostEqual(est.speed_from_3d_position((0.2, 0.0, 0.0)), 0.1 * 30 * 3.6, places=6)
        # Losing the ball clears the history
        self.assertEqual(est.speed_from_3d_position(None), 0.0)
        self.assertEqual(est.speed_from_3d_position((5.0, 0.0, 0.0)), 0.0)


if __name__ == "__main__":
    unittest.main()
