"""Offline smoke tests verifying the core CV math, plugin registry, and tennis/soccer analyzers."""

from __future__ import annotations

import unittest
import numpy as np

from src.core.base_sport import SportRegistry
from src.core.calibration import MonocularDepthCalibrator, SpeedEstimator, WallZoneMapper
from src.core.detector import MockDetector
from src.core.pose import PoseEstimator
from src.core.tracker import BallKalmanTracker
from src.core.types import FrameContext
import src.sports  # noqa: F401


class TestSportsCVEngine(unittest.TestCase):
    def test_registry_has_all_five_sports(self) -> None:
        sports = SportRegistry.list_sports()
        for expected in ("tennis", "soccer", "basketball", "cricket", "badminton"):
            self.assertIn(expected, sports)

    def test_kalman_tracker_bridges_dropped_frames(self) -> None:
        tracker = BallKalmanTracker(max_missing_frames=5, trail_length=10)
        s1 = tracker.update((100.0, 200.0), diameter_px=30.0)
        s2 = tracker.update((110.0, 195.0), diameter_px=29.0)
        s3 = tracker.update(None)  # simulated missed detection
        self.assertIsNotNone(s1)
        self.assertIsNotNone(s2)
        self.assertIsNotNone(s3)
        self.assertTrue(s3.is_predicted)
        self.assertGreater(s3.x, 110.0)

    def test_kalman_tracker_rejects_teleport_outlier(self) -> None:
        tracker = BallKalmanTracker(max_missing_frames=5, trail_length=10, max_jump_px=100.0)
        tracker.update((100.0, 100.0), diameter_px=20.0)
        tracker.update((110.0, 100.0), diameter_px=20.0)
        tracker.update((120.0, 100.0), diameter_px=20.0)
        # Sudden false positive 600px away should be gated out
        s4 = tracker.update((720.0, 500.0), diameter_px=20.0)
        self.assertIsNotNone(s4)
        self.assertTrue(s4.is_predicted)
        self.assertLess(s4.x, 200.0)

    def test_auto_scale_calibrator_and_video_pipeline_e2e(self) -> None:
        import tempfile
        from pathlib import Path
        import cv2
        from src.core.calibration import AutoScaleCalibrator
        from src.core.pipeline import VideoPipeline

        cal = AutoScaleCalibrator(initial_ppm=80.0)
        ppm = cal.update_from_player((100.0, 100.0, 200.0, 450.0))  # 350px tall -> 200 px/m
        self.assertAlmostEqual(ppm, 200.0, places=1)

        with tempfile.TemporaryDirectory() as tmp:
            in_vid = Path(tmp) / "test_in.mp4"
            out_vid = Path(tmp) / "test_out.mp4"
            writer = cv2.VideoWriter(str(in_vid), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480))
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            for _ in range(25):
                writer.write(blank)
            writer.release()

            pipeline = VideoPipeline(sport="tennis", config={}, backend_override="mock")
            summary = pipeline.run(in_vid, out_vid)
            self.assertEqual(summary["processed_frames"], 25)
            self.assertTrue(out_vid.exists())
            self.assertGreater(out_vid.stat().st_size, 0)
            self.assertTrue(Path(summary["telemetry_json"]).exists())
            self.assertTrue(Path(summary["events_csv"]).exists())

    def test_monocular_depth_and_speed_estimator(self) -> None:
        cal = MonocularDepthCalibrator(frame_width=720, frame_height=1280, ball_diameter_m=0.22, camera_fov_deg=65.0)
        xyz_far = cal.project_ball_3d(360, 700, ball_diameter_px=55.0, goal_bbox=(100, 500, 520, 720))
        xyz_near = cal.project_ball_3d(340, 620, ball_diameter_px=26.0, goal_bbox=(100, 500, 520, 720))
        self.assertIsNotNone(xyz_far)
        self.assertIsNotNone(xyz_near)
        # Smaller pixel diameter => further from camera => closer to goal line (larger Y)
        self.assertGreater(xyz_near[1], xyz_far[1])

        speed_est = SpeedEstimator(fps=30.0, pixels_per_meter=80.0)
        spd = speed_est.speed_from_2d_velocity(20.0, -5.0)
        self.assertGreater(spd, 20.0)

    def test_tennis_analyzer_processes_sequence(self) -> None:
        w, h, fps = 720, 720, 30.0
        analyzer = SportRegistry.create("tennis", config={}, fps=fps, width=w, height=h)
        detector = MockDetector(sport="tennis")
        pose_est = PoseEstimator(enabled=True, mock_mode=True)
        blank = np.zeros((h, w, 3), dtype=np.uint8)

        for idx in range(90):
            dets = detector.detect(blank)
            pose = pose_est.estimate(blank, frame_idx=idx)
            ctx = FrameContext(frame_idx=idx, total_frames=90, fps=fps, width=w, height=h, detections=dets, pose=pose)
            analyzer.process_frame(blank, ctx)

        summary = analyzer.get_summary()
        self.assertEqual(summary["sport"], "tennis")
        self.assertGreaterEqual(summary["total_strokes"], 1)
        self.assertGreater(summary["peak_speed_kmh"], 0.0)

    def test_soccer_analyzer_processes_sequence(self) -> None:
        w, h, fps = 720, 1280, 30.0
        analyzer = SportRegistry.create("soccer", config={}, fps=fps, width=w, height=h)
        detector = MockDetector(sport="soccer")
        pose_est = PoseEstimator(enabled=True, mock_mode=True)
        blank = np.zeros((h, w, 3), dtype=np.uint8)

        for idx in range(70):
            dets = detector.detect(blank)
            pose = pose_est.estimate(blank, frame_idx=idx)
            ctx = FrameContext(frame_idx=idx, total_frames=70, fps=fps, width=w, height=h, detections=dets, pose=pose)
            analyzer.process_frame(blank, ctx)

        summary = analyzer.get_summary()
        self.assertEqual(summary["sport"], "soccer")
        self.assertGreater(summary["peak_shot_speed_kmh"], 0.0)
        self.assertIsNotNone(summary["contact_joint_angles"])

    # --- New sport analyzer tests ---

    def test_basketball_analyzer_processes_sequence(self) -> None:
        w, h, fps = 720, 1280, 30.0
        analyzer = SportRegistry.create("basketball", config={}, fps=fps, width=w, height=h)
        detector = MockDetector(sport="basketball")
        pose_est = PoseEstimator(enabled=True, mock_mode=True)
        blank = np.zeros((h, w, 3), dtype=np.uint8)

        for idx in range(120):
            dets = detector.detect(blank)
            pose = pose_est.estimate(blank, frame_idx=idx)
            ctx = FrameContext(frame_idx=idx, total_frames=120, fps=fps, width=w, height=h, detections=dets, pose=pose)
            telemetry = analyzer.process_frame(blank, ctx)
            # Verify render doesn't crash
            if idx % 20 == 0:
                analyzer.render_frame(blank, ctx, telemetry)

        summary = analyzer.get_summary()
        self.assertEqual(summary["sport"], "basketball")
        self.assertGreaterEqual(summary["shots_attempted"], 0)
        self.assertIn("fg_pct", summary)
        self.assertIn("avg_release_angle_deg", summary)

    def test_cricket_analyzer_processes_sequence(self) -> None:
        w, h, fps = 720, 1280, 30.0
        analyzer = SportRegistry.create("cricket", config={}, fps=fps, width=w, height=h)
        detector = MockDetector(sport="cricket")
        pose_est = PoseEstimator(enabled=True, mock_mode=True)
        blank = np.zeros((h, w, 3), dtype=np.uint8)

        for idx in range(100):
            dets = detector.detect(blank)
            pose = pose_est.estimate(blank, frame_idx=idx)
            ctx = FrameContext(frame_idx=idx, total_frames=100, fps=fps, width=w, height=h, detections=dets, pose=pose)
            telemetry = analyzer.process_frame(blank, ctx)
            if idx % 25 == 0:
                analyzer.render_frame(blank, ctx, telemetry)

        summary = analyzer.get_summary()
        self.assertEqual(summary["sport"], "cricket")
        self.assertGreaterEqual(summary["deliveries"], 0)
        self.assertIn("pitch_length_breakdown", summary)

    def test_badminton_analyzer_processes_sequence(self) -> None:
        w, h, fps = 720, 720, 30.0
        analyzer = SportRegistry.create("badminton", config={}, fps=fps, width=w, height=h)
        detector = MockDetector(sport="badminton")
        pose_est = PoseEstimator(enabled=True, mock_mode=True)
        blank = np.zeros((h, w, 3), dtype=np.uint8)

        for idx in range(80):
            dets = detector.detect(blank)
            pose = pose_est.estimate(blank, frame_idx=idx)
            ctx = FrameContext(frame_idx=idx, total_frames=80, fps=fps, width=w, height=h, detections=dets, pose=pose)
            telemetry = analyzer.process_frame(blank, ctx)
            if idx % 20 == 0:
                analyzer.render_frame(blank, ctx, telemetry)

        summary = analyzer.get_summary()
        self.assertEqual(summary["sport"], "badminton")
        self.assertGreaterEqual(summary["total_shots"], 0)
        self.assertIn("shot_breakdown", summary)

    def test_all_analyzers_render_without_crash(self) -> None:
        """Verify that render_frame produces valid canvases for all five sports."""
        sports_to_test = ["tennis", "soccer", "basketball", "cricket", "badminton"]
        for sport in sports_to_test:
            w, h, fps = 640, 640, 30.0
            analyzer = SportRegistry.create(sport, config={}, fps=fps, width=w, height=h)
            detector = MockDetector(sport=sport)
            pose_est = PoseEstimator(enabled=True, mock_mode=True)
            blank = np.zeros((h, w, 3), dtype=np.uint8)

            for idx in range(30):
                dets = detector.detect(blank)
                pose = pose_est.estimate(blank, frame_idx=idx)
                ctx = FrameContext(frame_idx=idx, total_frames=30, fps=fps, width=w, height=h, detections=dets, pose=pose)
                telemetry = analyzer.process_frame(blank, ctx)
                rendered = analyzer.render_frame(blank, ctx, telemetry)
                self.assertIsNotNone(rendered, f"{sport} render returned None on frame {idx}")
                self.assertGreater(rendered.shape[0], 0, f"{sport} render has zero height")
                self.assertGreater(rendered.shape[1], 0, f"{sport} render has zero width")

    def test_dataset_validation_and_train_config_mps_fallback(self) -> None:
        import argparse
        import sys
        import tempfile
        from pathlib import Path

        scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)

        from prepare_roboflow_dataset import validate_rfdetr_dataset
        from train_rfdetr import build_train_kwargs

        with tempfile.TemporaryDirectory() as tmp:
            coco_dir = Path(tmp) / "tennis_coco"
            (coco_dir / "train").mkdir(parents=True)
            (coco_dir / "train" / "_annotations.coco.json").write_text("{}", encoding="utf-8")
            self.assertEqual(validate_rfdetr_dataset(coco_dir), "coco")

            yolo_dir = Path(tmp) / "soccer_yolo"
            yolo_dir.mkdir(parents=True)
            (yolo_dir / "data.yaml").write_text("names: [ball, net]\n", encoding="utf-8")
            self.assertEqual(validate_rfdetr_dataset(yolo_dir), "yolo")

            ns = argparse.Namespace(
                dataset_dir=str(coco_dir),
                epochs=25,
                batch_size="auto",
                grad_accum_steps=4,
                lr=1e-4,
                output_dir=str(Path(tmp) / "out"),
                resolution=560,
                device=None,
            )
            # On MPS/CPU, batch_size='auto' must safely resolve to integer 4
            mps_kwargs = build_train_kwargs(ns, device="mps")
            self.assertEqual(mps_kwargs["batch_size"], 4)
            cuda_kwargs = build_train_kwargs(ns, device="cuda")
            self.assertEqual(cuda_kwargs["batch_size"], "auto")

    def test_biomechanics_coach_scoring_and_feedback(self) -> None:
        from src.core.biomechanics import BiomechanicsCoach
        from src.core.types import JointAngles

        coach = BiomechanicsCoach()

        # Ideal soccer strike posture
        ideal_soccer = JointAngles(
            shoulder_to_hip_left=14.0,
            shoulder_to_hip_right=10.0,
            hip_to_knee_left=34.0,
            hip_to_knee_right=40.0,
            knee_to_ankle_left=32.0,
            knee_to_ankle_right=40.0,
        )
        rep_good = coach.evaluate(ideal_soccer, sport="soccer")
        self.assertGreaterEqual(rep_good.form_score, 95.0)
        self.assertEqual(rep_good.grade, "A+")

        # Cramped tennis forehand + stiff knees
        flawed_tennis = JointAngles(
            shoulder_to_hip_left=24.0,
            shoulder_to_hip_right=22.0,
            hip_to_knee_left=6.0,
            hip_to_knee_right=8.0,
            elbow_right=95.0,
        )
        rep_fix = coach.evaluate(flawed_tennis, sport="tennis", stroke_type="forehand", dominant_hand="right")
        self.assertLess(rep_fix.form_score, 75.0)
        self.assertTrue(any("forehand" in cue.lower() for cue in rep_fix.feedback))
        self.assertTrue(any("knee" in cue.lower() for cue in rep_fix.feedback))

    def test_live_inference_worker_and_cli_helpers(self) -> None:
        from queue import Queue
        import run as cli_run
        from src.core.live_pipeline import InferenceWorker

        self.assertEqual(cli_run._resolve_source("webcam"), 0)
        self.assertEqual(cli_run._resolve_source("iphone"), 1)
        self.assertEqual(cli_run._resolve_source("2"), 2)
        self.assertEqual(cli_run._parse_resolution("1920x1080"), (1920, 1080))

        # Run InferenceWorker with downscaling (640 -> 320) and verify bboxes/pose scale back up
        in_q: Queue[np.ndarray] = Queue(maxsize=1)
        worker = InferenceWorker(
            input_queue=in_q,
            detector=MockDetector(sport="soccer"),
            pose_estimator=PoseEstimator(enabled=True, mock_mode=True),
            fps=30.0,
            width=640,
            height=480,
            inference_downscale=320,
        )
        worker.start()
        try:
            in_q.put(np.zeros((480, 640, 3), dtype=np.uint8))
            res = worker.result_queue.get(timeout=5.0)
            self.assertEqual(res.ctx.width, 640)
            self.assertEqual(res.ctx.height, 480)
            self.assertGreater(len(res.ctx.detections), 0)
            # MockDetector places net x2 at 0.72 * width (~460.8 on 640px frame)
            net = next(d for d in res.ctx.detections if d.label == "net")
            self.assertGreater(net.bbox[2], 400.0)
            self.assertTrue(res.ctx.pose is not None and res.ctx.pose.detected)
            self.assertGreaterEqual(worker.inference_ms, 0.0)
        finally:
            worker.stop()
            worker.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()


