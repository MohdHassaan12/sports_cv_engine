"""End-to-end tests for the local web app (upload flow, live flow, file safety).

Uses the mock detector and a synthetic video, so no camera or ML model is needed.
"""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


def _make_video(path: Path, frames: int = 60, size: int = 320, fps: float = 30.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    for i in range(frames):
        img = np.full((size, size, 3), 40, dtype=np.uint8)
        cv2.circle(img, (20 + i * 4 % (size - 40), size // 2), 8, (255, 255, 255), -1)
        writer.write(img)
    writer.release()


def _wait_status(client, session_id: str, want=("done", "failed"), timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        meta = client.get(f"/api/sessions/{session_id}").json()["meta"]
        if meta["status"] in want:
            return meta
        time.sleep(0.2)
    raise AssertionError(f"session {session_id} stuck in {meta['status']}")


@unittest.skipIf(TestClient is None, "fastapi not installed")
class TestWebApp(unittest.TestCase):
    def setUp(self) -> None:
        from src.app.server import create_app

        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.app = create_app(data_dir=self.root / "data", allow_file_source=True)
        self.client = TestClient(self.app)
        self.video = self.root / "clip.mp4"
        _make_video(self.video)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_upload_produces_feedback_and_appears_in_library(self) -> None:
        with self.video.open("rb") as f:
            res = self.client.post(
                "/api/uploads",
                files={"file": ("clip.mp4", f, "video/mp4")},
                data={"sport": "tennis", "player": "tester", "session_type": "practice", "backend": "mock"},
            )
        self.assertEqual(res.status_code, 200, res.text)
        sid = res.json()["id"]
        meta = _wait_status(self.client, sid)
        self.assertEqual(meta["status"], "done", meta.get("error"))

        detail = self.client.get(f"/api/sessions/{sid}").json()
        self.assertEqual(detail["summary"]["sport"], "tennis")
        for name in ("annotated.mp4", "annotated.json", "annotated_events.csv", "annotated_frames.json", "coaching_report.md"):
            self.assertIn(name, detail["files"])
        self.assertEqual(self.client.get(f"/api/sessions/{sid}/files/annotated.mp4").status_code, 200)

        sessions = self.client.get("/api/sessions").json()["sessions"]
        self.assertEqual([s["id"] for s in sessions], [sid])

    def test_rejects_bad_input_and_unsafe_paths(self) -> None:
        with self.video.open("rb") as f:
            res = self.client.post("/api/uploads", files={"file": ("x.mp4", f)}, data={"sport": "curling"})
        self.assertEqual(res.status_code, 400)
        with self.video.open("rb") as f:
            res = self.client.post("/api/uploads", files={"file": ("x.exe", f)}, data={"sport": "tennis"})
        self.assertEqual(res.status_code, 400)
        self.assertEqual(self.client.get("/api/sessions/..%2F..%2Fetc").status_code, 404)
        self.assertEqual(self.client.get("/api/sessions/abcdef123/files/meta.json").status_code, 404)
        self.assertEqual(self.client.get("/api/sessions/abcdef123/files/..%2Fmeta.json").status_code, 404)

    def test_live_session_records_raw_and_overlaid_video_with_telemetry(self) -> None:
        live_clip = self.root / "live.mp4"
        _make_video(live_clip, frames=90)
        res = self.client.post(
            "/api/live/start",
            json={"sport": "soccer", "source": str(live_clip), "player": "tester", "backend": "mock", "downscale": None},
        )
        self.assertEqual(res.status_code, 200, res.text)
        sid = res.json()["session_id"]

        # Second start while running is refused
        busy = self.client.post("/api/live/start", json={"sport": "soccer", "source": str(live_clip), "backend": "mock"})
        self.assertEqual(busy.status_code, 409)

        deadline = time.time() + 20
        while time.time() < deadline:
            st = self.client.get("/api/live/status").json()
            if st["frames_analysed"] >= 10:
                break
            self.assertNotEqual(st["state"], "failed", st.get("error"))
            time.sleep(0.2)
        self.assertGreaterEqual(st["frames_analysed"], 10)
        self.assertGreater(st["analysis_fps"], 0)

        stop = self.client.post("/api/live/stop", json={"notes": "felt good"})
        self.assertEqual(stop.status_code, 200, stop.text)
        meta = _wait_status(self.client, sid)
        self.assertEqual(meta["status"], "done", meta.get("error"))

        detail = self.client.get(f"/api/sessions/{sid}").json()
        for name in ("raw.mp4", "annotated.mp4", "annotated.json", "annotated_frames.json", "coaching_report.md"):
            self.assertIn(name, detail["files"])
        self.assertEqual(detail["meta"]["kind"], "live")
        self.assertGreaterEqual(detail["summary"]["raw_frames"], detail["summary"]["processed_frames"])
        self.assertEqual(self.client.get("/api/live/status").json()["state"], "idle")


if __name__ == "__main__":
    unittest.main()
