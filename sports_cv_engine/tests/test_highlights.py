"""End-to-end unit tests for the automatic slow-motion highlight reel generator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.core.highlights import generate_highlight_reel, select_highlights


class TestHighlightReelGenerator(unittest.TestCase):
    def test_select_highlights_prioritizes_goals_and_deduplicates(self) -> None:
        events = [
            {"event_id": 1, "frame_idx": 15, "timestamp_s": 0.5, "event_type": "forehand", "speed_kmh": 72.0},
            {"event_id": 2, "frame_idx": 20, "timestamp_s": 0.67, "event_type": "forehand", "speed_kmh": 74.0},
            {"event_id": 3, "frame_idx": 90, "timestamp_s": 3.0, "event_type": "forehand", "speed_kmh": 112.0},
            {"event_id": 4, "frame_idx": 180, "timestamp_s": 6.0, "event_type": "goal", "speed_kmh": 89.0},
        ]
        clips = select_highlights(
            events=events,
            fps=30.0,
            total_frames=240,
            top_k=3,
            min_gap_seconds=1.0,
            chronological=False,
        )
        self.assertEqual(len(clips), 3)
        self.assertEqual(clips[0].event_type, "goal")
        self.assertEqual(clips[1].speed_kmh, 112.0)
        # Events 1 and 2 are 5 frames apart (< 1.0s), so only the faster one (74 km/h) is kept
        self.assertEqual(clips[2].speed_kmh, 74.0)

    def test_generate_highlight_reel_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vid_path = tmp_dir / "demo.mp4"
            json_path = tmp_dir / "demo.json"
            out_path = tmp_dir / "demo_highlights.mp4"

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(vid_path), fourcc, 30.0, (320, 240))
            for i in range(60):
                frame = np.full((240, 320, 3), (30 + i * 2, 80, 120), dtype=np.uint8)
                writer.write(frame)
            writer.release()

            events_payload = {
                "summary": {"sport": "soccer"},
                "events": [
                    {"event_id": 1, "frame_idx": 10, "timestamp_s": 0.33, "event_type": "kick_contact", "speed_kmh": 65.0},
                    {
                        "event_id": 2,
                        "frame_idx": 45,
                        "timestamp_s": 1.5,
                        "event_type": "goal",
                        "speed_kmh": 89.0,
                        "metadata": {"biomechanics": {"form_score": 91.5, "grade": "A"}},
                    },
                ],
            }
            json_path.write_text(json.dumps(events_payload), encoding="utf-8")

            manifest = generate_highlight_reel(
                video_path=vid_path,
                telemetry_json_path=json_path,
                output_path=out_path,
                top_k=2,
                pre_seconds=0.2,
                post_seconds=0.2,
                slowmo_factor=0.5,
                freeze_seconds=0.3,
                min_gap_seconds=0.5,
                chronological=False,
            )

            self.assertTrue(out_path.exists())
            self.assertTrue(Path(manifest["manifest_json"]).exists())
            self.assertEqual(manifest["clips"][0]["event_type"], "goal")
            self.assertEqual(manifest["clips"][0]["rank"], 1)
            self.assertGreater(manifest["total_output_frames"], 20)

            cap = cv2.VideoCapture(str(out_path))
            self.assertTrue(cap.isOpened())
            ok, first_frame = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual(first_frame.shape, (240, 320, 3))


if __name__ == "__main__":
    unittest.main()
