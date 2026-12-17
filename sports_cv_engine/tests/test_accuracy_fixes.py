"""Regression tests for the accuracy bugs found in the Dec 2026 code review.

Each test feeds a scripted ball trajectory (no ML models needed) and checks that the
analyzer reports what actually happened, rather than a floor value or a guess.
"""

from __future__ import annotations

import threading
import time
import unittest
from queue import Queue
from typing import List, Optional, Tuple

import numpy as np

from src.core.base_sport import SportRegistry
from src.core.live_pipeline import measure_effective_fps
from src.core.types import Detection, FrameContext, PoseResult
import src.sports  # noqa: F401


def _ball(x: float, y: float, d: float = 12.0) -> Detection:
    return Detection(label="ball", confidence=0.9, bbox=(x - d / 2, y - d / 2, x + d / 2, y + d / 2))


def _ctx(idx: int, w: int, h: int, fps: float, dets: List[Detection], pose: Optional[PoseResult] = None) -> FrameContext:
    return FrameContext(frame_idx=idx, total_frames=0, fps=fps, width=w, height=h, detections=dets, pose=pose)


class TestTennisNoFloorsNoGuessing(unittest.TestCase):
    def test_slow_shot_reports_measured_speed_and_unknown_side(self) -> None:
        w, h, fps = 720, 720, 30.0
        cfg = {
            "calibration": {"pixels_per_meter": 85.0},
            "analytics": {"impact_speed_threshold_kmh": 5.0},
        }
        an = SportRegistry.create("tennis", config=cfg, fps=fps, width=w, height=h)
        blank = np.zeros((h, w, 3), dtype=np.uint8)
        # Ball travels toward the wall (negative x) at 10 px/frame.
        # True speed = 10 px * 30 fps / 85 px/m = 3.53 m/s = 12.7 km/h (well under the old 35 floor).
        x = 600.0
        for i in range(30):
            an.process_frame(blank, _ctx(i, w, h, fps, [_ball(x, 400.0)], pose=None))
            x -= 10.0
        summary = an.get_summary()
        self.assertEqual(summary["total_strokes"], 1)
        self.assertLess(summary["peak_speed_kmh"], 20.0)
        self.assertGreater(summary["peak_speed_kmh"], 5.0)
        # No pose visible: stroke must not be guessed as forehand or backhand
        self.assertEqual(summary["forehand_count"], 0)
        self.assertEqual(summary["backhand_count"], 0)
        self.assertEqual(summary["unclassified_stroke_count"], 1)


class TestBasketballMakes(unittest.TestCase):
    HOOP = (330.0, 300.0, 390.0, 320.0)  # x1, y1, x2, y2

    def _run(self, path: List[Tuple[float, float]]) -> dict:
        w, h, fps = 720, 1280, 30.0
        an = SportRegistry.create("basketball", config={"analytics": {"launch_speed_threshold_kmh": 3.0}}, fps=fps, width=w, height=h)
        blank = np.zeros((h, w, 3), dtype=np.uint8)
        hoop = Detection(label="hoop", confidence=0.95, bbox=self.HOOP)
        for i, (x, y) in enumerate(path):
            an.process_frame(blank, _ctx(i, w, h, fps, [hoop, _ball(x, y, 24.0)]))
        # Ball then leaves the frame
        for i in range(len(path), len(path) + 30):
            an.process_frame(blank, _ctx(i, w, h, fps, [hoop]))
        return an.get_summary()

    @staticmethod
    def _arc(x0: float, y0: float, x1: float, peak_y: float, y_end: float, n: int) -> List[Tuple[float, float]]:
        """Parabola from (x0, y0) up to peak_y, then down to y_end at x1."""
        pts = []
        for i in range(n):
            t = i / (n - 1)
            x = x0 + (x1 - x0) * t
            # quadratic through y0 at t=0, peak at t=0.5, y_end at t=1
            a = 2 * (y0 + y_end) - 4 * peak_y
            b = 4 * peak_y - 3 * y0 - y_end
            y = a * t * t + b * t + y0
            pts.append((x, y))
        return pts

    def test_ball_dropping_through_rim_counts_as_make(self) -> None:
        path = self._arc(150.0, 900.0, 360.0, 150.0, 420.0, 50)
        summary = self._run(path)
        self.assertEqual(summary["shots_attempted"], 1)
        self.assertEqual(summary["shots_made"], 1)

    def test_ball_falling_beside_rim_counts_as_miss(self) -> None:
        path = self._arc(150.0, 900.0, 560.0, 150.0, 700.0, 50)
        summary = self._run(path)
        self.assertEqual(summary["shots_attempted"], 1)
        self.assertEqual(summary["shots_made"], 0)


class TestCricketDeliveriesClose(unittest.TestCase):
    def test_delivery_closes_when_ball_is_lost(self) -> None:
        w, h, fps = 720, 1280, 30.0
        an = SportRegistry.create("cricket", config={}, fps=fps, width=w, height=h)
        blank = np.zeros((h, w, 3), dtype=np.uint8)
        y = 200.0
        for i in range(15):  # fast ball moving down the frame
            an.process_frame(blank, _ctx(i, w, h, fps, [_ball(360.0, y)]))
            y += 40.0
        for i in range(15, 60):  # ball leaves frame / hits the bat: no detections
            an.process_frame(blank, _ctx(i, w, h, fps, []))
        summary = an.get_summary()
        self.assertEqual(summary["deliveries"], 1)
        self.assertGreater(an.delivery_speeds[0], 0.0)


class TestLiveEffectiveFps(unittest.TestCase):
    def test_measures_processing_rate_not_camera_rate(self) -> None:
        q: "Queue[object]" = Queue(maxsize=1)

        def producer() -> None:  # worker that only manages ~10 results/s
            for _ in range(20):
                time.sleep(0.1)
                if q.full():
                    try:
                        q.get_nowait()
                    except Exception:
                        pass
                q.put(object())

        t = threading.Thread(target=producer, daemon=True)
        t.start()
        fps = measure_effective_fps(q, camera_fps=30.0, warmup_results=8, timeout_s=5.0)
        t.join(timeout=3.0)
        self.assertGreater(fps, 6.0)
        self.assertLess(fps, 14.0)


if __name__ == "__main__":
    unittest.main()
