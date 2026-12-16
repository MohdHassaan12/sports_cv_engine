"""Tests for Indian sports biomechanics, dual-end Coach/Player feedback, and session monitoring."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.biomechanics import BiomechanicsCoach
from src.core.coaching_assistant import DualFeedbackCoach
from src.core.monitoring import SessionMonitor
from src.core.types import JointAngles


class TestMonitoringAndCoaching(unittest.TestCase):
    def test_cricket_and_badminton_biomechanics(self) -> None:
        coach = BiomechanicsCoach()

        # Cricket: straight bowling arm (172 deg) vs bent arm (142 deg)
        legal_bowl = coach.evaluate(
            JointAngles(elbow_right=172.0, hip_to_knee_right=24.0, shoulder_to_hip_right=12.0),
            sport="cricket",
            stroke_type="bowl",
        )
        bent_bowl = coach.evaluate(
            JointAngles(elbow_right=142.0, hip_to_knee_right=24.0, shoulder_to_hip_right=12.0),
            sport="cricket",
            stroke_type="bowl",
        )
        self.assertGreater(legal_bowl.form_score, bent_bowl.form_score)
        self.assertEqual(legal_bowl.metrics[0].status, "optimal")
        self.assertEqual(bent_bowl.metrics[0].status, "low")

        # Badminton: optimal overhead contact vs cramped elbow
        good_smash = coach.evaluate(
            JointAngles(elbow_right=160.0, hip_to_knee_right=32.0, shoulder_to_hip_right=10.0),
            sport="badminton",
            stroke_type="smash",
        )
        self.assertGreaterEqual(good_smash.form_score, 95.0)
        self.assertEqual(good_smash.grade, "A+")

    def test_dual_feedback_and_cross_session_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "sessions.jsonl"
            monitor = SessionMonitor(store_path)
            assistant = DualFeedbackCoach(monitor=monitor)

            # Session 1: Tennis with only forehands and late fatigue drop-off
            payload_1 = {
                "summary": {
                    "sport": "tennis",
                    "forehand_count": 6,
                    "backhand_count": 0,
                    "form_score": 72.0,
                    "biomechanics": {
                        "form_score": 72.0,
                        "metrics": [
                            {
                                "name": "dominant_elbow_extension",
                                "observed_deg": 120.0,
                                "ideal_range_deg": [135.0, 168.0],
                                "score": 70.0,
                                "status": "low",
                                "cue": "Extend your hitting arm further out in front.",
                            }
                        ],
                    },
                },
                "events": [
                    {"event_id": i + 1, "event_type": "forehand", "speed_kmh": spd}
                    for i, spd in enumerate([95.0, 92.0, 90.0, 72.0, 68.0, 65.0])
                ],
            }
            res1 = assistant.analyze_session(
                payload_1,
                player_id="arjun",
                session_type="practice",
                session_id="sess_1",
                player_notes="Felt tired in the last 3 shots.",
                self_identified_mistakes=["fatigue"],
            )
            codes_1 = {m["code"] for m in res1["session"]["mistakes"]}
            self.assertIn("tennis_one_wing_bias_backhand", codes_1)
            self.assertIn("late_session_fatigue_dropoff", codes_1)
            self.assertIn("biomech_dominant_elbow_extension", codes_1)

            # Dual alignment should catch fatigue as shared and backhand/elbow as blind spots
            align = res1["session"]["dual_alignment"]
            self.assertTrue(len(align["shared_findings"]) >= 1)
            self.assertTrue(len(align["coach_cv_blind_spots_for_player"]) >= 1)

            # Coach and Player both add follow-up updates
            monitor.add_coach_review("sess_1", "Keep wrist loose and add 20 backhand feeds.", ["20-ball BH feed"])
            monitor.add_player_reflection("sess_1", "Got it, will video my backhand tomorrow.", perceived_effort=8, confidence=7)

            # Session 2: Improved form, both wings used, steady pace
            payload_2 = {
                "summary": {
                    "sport": "tennis",
                    "forehand_count": 3,
                    "backhand_count": 3,
                    "form_score": 88.0,
                    "biomechanics": {"form_score": 88.0, "metrics": []},
                },
                "events": [
                    {"event_id": i + 1, "event_type": "forehand" if i % 2 == 0 else "backhand", "speed_kmh": spd}
                    for i, spd in enumerate([88.0, 86.0, 89.0, 87.0, 85.0, 88.0])
                ],
            }
            res2 = assistant.analyze_session(
                payload_2,
                player_id="arjun",
                session_type="practice",
                session_id="sess_2",
            )
            prog = res2["progress"]
            self.assertEqual(prog["session_count"], 2)
            self.assertEqual(prog["form_score_delta"], 16.0)
            self.assertIn("tennis_one_wing_bias_backhand", prog["resolved_mistakes"])
            self.assertEqual(prog["status"], "improving")

            # Export Markdown report and HTML dashboard
            md_path = assistant.export_report_markdown(res2, Path(tmp) / "report.md")
            html_path = monitor.export_dashboard_html(Path(tmp) / "dashboard.html", player_id="arjun")
            self.assertTrue(md_path.exists())
            self.assertTrue(html_path.exists())
            self.assertIn("arjun", html_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
