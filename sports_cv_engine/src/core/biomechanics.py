"""Biomechanics form scoring (0-100) and actionable coaching feedback from MediaPipe joint angles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .types import JointAngles


@dataclass
class MetricEvaluation:
    """Single biomechanical joint/posture metric score against an optimal range."""

    name: str
    observed_deg: float
    ideal_range_deg: Tuple[float, float]
    score: float  # 0 to 100
    status: str   # "optimal" | "low" | "high"
    cue: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "observed_deg": round(self.observed_deg, 1),
            "ideal_range_deg": [self.ideal_range_deg[0], self.ideal_range_deg[1]],
            "score": round(self.score, 1),
            "status": self.status,
            "cue": self.cue,
        }


@dataclass
class BiomechanicsReport:
    """Complete contact-frame form evaluation and coaching summary."""

    sport: str
    form_score: float  # 0 to 100
    grade: str
    top_cue: str
    feedback: List[str] = field(default_factory=list)
    metrics: List[MetricEvaluation] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "sport": self.sport,
            "form_score": round(self.form_score, 1),
            "grade": self.grade,
            "top_cue": self.top_cue,
            "feedback": self.feedback,
            "metrics": [m.to_dict() for m in self.metrics],
        }


def _score_band(value: float, low: float, high: float, penalty_per_deg: float = 2.5) -> Tuple[float, str]:
    """Score a degree measurement against an ideal [low, high] band."""
    if low <= value <= high:
        return (100.0, "optimal")
    diff = (low - value) if value < low else (value - high)
    status = "low" if value < low else "high"
    return (max(0.0, 100.0 - diff * penalty_per_deg), status)


def _letter_grade(score: float) -> str:
    if score >= 92.0:
        return "A+"
    if score >= 85.0:
        return "A"
    if score >= 75.0:
        return "B"
    if score >= 62.0:
        return "C"
    return "D"


def _avg_non_none(*vals: Optional[float]) -> Optional[float]:
    valid = [abs(v) for v in vals if v is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


class BiomechanicsCoach:
    """Evaluates MediaPipe contact joint angles and produces a 0-100 form score plus coaching cues."""

    def evaluate(
        self,
        angles: JointAngles,
        sport: str,
        stroke_type: Optional[str] = None,
        dominant_hand: str = "right",
    ) -> BiomechanicsReport:
        sport_key = sport.lower()
        if sport_key == "soccer":
            return self._evaluate_soccer(angles)
        if sport_key == "tennis":
            return self._evaluate_tennis(angles, stroke_type=stroke_type, dominant_hand=dominant_hand)
        if sport_key == "cricket":
            return self._evaluate_cricket(angles, stroke_type=stroke_type, dominant_hand=dominant_hand)
        if sport_key == "badminton":
            return self._evaluate_badminton(angles, stroke_type=stroke_type, dominant_hand=dominant_hand)
        return self._evaluate_generic(angles, sport_key)

    def _evaluate_soccer(self, angles: JointAngles) -> BiomechanicsReport:
        metrics: List[MetricEvaluation] = []

        # 1. Torso lean over the ball (shoulder-to-hip)
        torso = _avg_non_none(angles.shoulder_to_hip_left, angles.shoulder_to_hip_right)
        if torso is not None:
            sc, st = _score_band(torso, 5.0, 22.0, penalty_per_deg=2.8)
            cue = (
                "Solid chest-over-ball posture at contact."
                if st == "optimal"
                else (
                    "Lean your chest slightly more over the ball to keep shots from rising."
                    if st == "low"
                    else "Keep torso steadier; excessive side/forward tilt reduces strike control."
                )
            )
            metrics.append(MetricEvaluation("torso_lean", torso, (5.0, 22.0), sc, st, cue))

        # 2. Knee drive / plant leg bend (hip-to-knee)
        knee_drive = _avg_non_none(angles.hip_to_knee_left, angles.hip_to_knee_right)
        if knee_drive is not None:
            sc, st = _score_band(knee_drive, 25.0, 48.0, penalty_per_deg=2.4)
            cue = (
                "Strong athletic knee bend for power transfer."
                if st == "optimal"
                else (
                    "Bend your plant knee more to lower your center of gravity through impact."
                    if st == "low"
                    else "Avoid over-collapsing at the knee; stay explosive through the strike."
                )
            )
            metrics.append(MetricEvaluation("hip_to_knee_drive", knee_drive, (25.0, 48.0), sc, st, cue))

        # 3. Lower-leg shin angle at strike (knee-to-ankle)
        shin = _avg_non_none(angles.knee_to_ankle_left, angles.knee_to_ankle_right)
        if shin is not None:
            sc, st = _score_band(shin, 24.0, 46.0, penalty_per_deg=2.4)
            cue = (
                "Clean lower-leg whip and follow-through alignment."
                if st == "optimal"
                else (
                    "Snap the lower leg through the ball more actively for higher exit velocity."
                    if st == "low"
                    else "Lock your ankle slightly firmer to avoid over-swinging the lower leg."
                )
            )
            metrics.append(MetricEvaluation("knee_to_ankle_whip", shin, (24.0, 46.0), sc, st, cue))

        return self._finalize("soccer", metrics)

    def _evaluate_tennis(
        self,
        angles: JointAngles,
        stroke_type: Optional[str] = None,
        dominant_hand: str = "right",
    ) -> BiomechanicsReport:
        metrics: List[MetricEvaluation] = []

        # 1. Dominant elbow extension at contact
        dom_elbow = angles.elbow_right if dominant_hand.lower() == "right" else angles.elbow_left
        if dom_elbow is None:
            dom_elbow = _avg_non_none(angles.elbow_left, angles.elbow_right)
        if dom_elbow is not None:
            sc, st = _score_band(dom_elbow, 135.0, 168.0, penalty_per_deg=2.0)
            stroke_lbl = stroke_type or "stroke"
            cue = (
                f"Well-spaced {stroke_lbl} contact extension."
                if st == "optimal"
                else (
                    f"Extend your hitting arm further out in front on your {stroke_lbl} to avoid cramped contact."
                    if st == "low"
                    else f"Keep a slight natural bend in the elbow on your {stroke_lbl} instead of locking out."
                )
            )
            metrics.append(MetricEvaluation("dominant_elbow_extension", dom_elbow, (135.0, 168.0), sc, st, cue))

        # 2. Athletic stance / knee loading
        knee_load = _avg_non_none(angles.hip_to_knee_left, angles.hip_to_knee_right)
        if knee_load is not None:
            sc, st = _score_band(knee_load, 18.0, 42.0, penalty_per_deg=2.5)
            cue = (
                "Good lower-body knee load for ground-force power."
                if st == "optimal"
                else (
                    "Bend your knees more before contact to drive power upward from your legs."
                    if st == "low"
                    else "Recover into a slightly taller balanced base after contact."
                )
            )
            metrics.append(MetricEvaluation("knee_load", knee_load, (18.0, 42.0), sc, st, cue))

        # 3. Torso stability
        torso = _avg_non_none(angles.shoulder_to_hip_left, angles.shoulder_to_hip_right)
        if torso is not None:
            sc, st = _score_band(torso, 0.0, 18.0, penalty_per_deg=2.5)
            cue = (
                "Balanced upright torso rotation through the swing."
                if st == "optimal"
                else "Keep your head and torso centered; avoid falling sideways off the shot."
            )
            metrics.append(MetricEvaluation("torso_balance", torso, (0.0, 18.0), sc, st, cue))

        return self._finalize("tennis", metrics)

    def _evaluate_cricket(
        self,
        angles: JointAngles,
        stroke_type: Optional[str] = None,
        dominant_hand: str = "right",
    ) -> BiomechanicsReport:
        """Evaluate cricket bowling/batting biomechanics (elbow legality, front-knee brace, torso alignment)."""
        metrics: List[MetricEvaluation] = []
        dom_elbow = angles.elbow_right if dominant_hand.lower() == "right" else angles.elbow_left
        if dom_elbow is None:
            dom_elbow = _avg_non_none(angles.elbow_left, angles.elbow_right)

        if dom_elbow is not None:
            is_bowl = (stroke_type or "").lower() in {"bowl", "bowling", "delivery", "fast", "spin", ""}
            if is_bowl:
                # ICC-style straight-arm bowling release check (ideal ~165-180 deg)
                sc, st = _score_band(dom_elbow, 165.0, 180.0, penalty_per_deg=3.0)
                cue = (
                    "Clean straight-arm bowling release within legal extension."
                    if st == "optimal"
                    else "Keep bowling elbow straighter through release (>=165 deg) to avoid chucking/extension faults."
                )
                metrics.append(MetricEvaluation("bowling_arm_extension", dom_elbow, (165.0, 180.0), sc, st, cue))
            else:
                sc, st = _score_band(dom_elbow, 130.0, 168.0, penalty_per_deg=2.0)
                cue = (
                    "Strong bat-swing extension through the ball."
                    if st == "optimal"
                    else "Extend top-hand elbow through the line of the ball for cleaner timing."
                )
                metrics.append(MetricEvaluation("batting_elbow_extension", dom_elbow, (130.0, 168.0), sc, st, cue))

        front_knee = _avg_non_none(angles.hip_to_knee_left, angles.hip_to_knee_right)
        if front_knee is not None:
            sc, st = _score_band(front_knee, 15.0, 38.0, penalty_per_deg=2.4)
            cue = (
                "Balanced front-knee brace for energy transfer."
                if st == "optimal"
                else (
                    "Brace your front knee firmer at delivery/impact to avoid energy leak."
                    if st == "high"
                    else "Soften your landing slightly to absorb impact smoothly."
                )
            )
            metrics.append(MetricEvaluation("front_knee_brace", front_knee, (15.0, 38.0), sc, st, cue))

        torso = _avg_non_none(angles.shoulder_to_hip_left, angles.shoulder_to_hip_right)
        if torso is not None:
            sc, st = _score_band(torso, 5.0, 24.0, penalty_per_deg=2.5)
            cue = (
                "Upright, aligned head and torso through the crease."
                if st == "optimal"
                else "Keep your head still and reduce lateral torso collapse at release."
            )
            metrics.append(MetricEvaluation("torso_alignment", torso, (5.0, 24.0), sc, st, cue))

        return self._finalize("cricket", metrics)

    def _evaluate_badminton(
        self,
        angles: JointAngles,
        stroke_type: Optional[str] = None,
        dominant_hand: str = "right",
    ) -> BiomechanicsReport:
        """Evaluate badminton overhead smash/clear/drop & lunge base biomechanics."""
        metrics: List[MetricEvaluation] = []
        dom_elbow = angles.elbow_right if dominant_hand.lower() == "right" else angles.elbow_left
        if dom_elbow is None:
            dom_elbow = _avg_non_none(angles.elbow_left, angles.elbow_right)

        if dom_elbow is not None:
            sc, st = _score_band(dom_elbow, 145.0, 175.0, penalty_per_deg=2.2)
            stroke_lbl = stroke_type or "overhead shot"
            cue = (
                f"High contact point and crisp arm extension on {stroke_lbl}."
                if st == "optimal"
                else (
                    f"Reach higher at contact on your {stroke_lbl}—avoid dropping your elbow before impact."
                    if st == "low"
                    else f"Keep a relaxed whip at the wrist/elbow on {stroke_lbl} instead of over-locking."
                )
            )
            metrics.append(MetricEvaluation("racket_arm_extension", dom_elbow, (145.0, 175.0), sc, st, cue))

        lunge_knee = _avg_non_none(angles.hip_to_knee_left, angles.hip_to_knee_right)
        if lunge_knee is not None:
            sc, st = _score_band(lunge_knee, 22.0, 48.0, penalty_per_deg=2.3)
            cue = (
                "Explosive split-step and lunge knee bend."
                if st == "optimal"
                else (
                    "Drop lower into your split-step/lunge so you can recover to center court faster."
                    if st == "low"
                    else "Avoid over-deep knee collapse on recovery; push back off the heel-to-toe."
                )
            )
            metrics.append(MetricEvaluation("lunge_recovery_base", lunge_knee, (22.0, 48.0), sc, st, cue))

        torso = _avg_non_none(angles.shoulder_to_hip_left, angles.shoulder_to_hip_right)
        if torso is not None:
            sc, st = _score_band(torso, 4.0, 20.0, penalty_per_deg=2.5)
            cue = (
                "Balanced core rotation through the shuttle strike."
                if st == "optimal"
                else "Stabilize your non-racket arm and core to prevent leaning off-balance."
            )
            metrics.append(MetricEvaluation("core_stability", torso, (4.0, 20.0), sc, st, cue))

        return self._finalize("badminton", metrics)

    def _evaluate_generic(self, angles: JointAngles, sport: str) -> BiomechanicsReport:
        metrics: List[MetricEvaluation] = []
        knee = _avg_non_none(angles.hip_to_knee_left, angles.hip_to_knee_right)
        if knee is not None:
            sc, st = _score_band(knee, 15.0, 45.0, penalty_per_deg=2.2)
            cue = "Balanced athletic knee flexion." if st == "optimal" else "Adjust knee bend for a more stable athletic base."
            metrics.append(MetricEvaluation("athletic_base", knee, (15.0, 45.0), sc, st, cue))
        return self._finalize(sport, metrics)

    def _finalize(self, sport: str, metrics: List[MetricEvaluation]) -> BiomechanicsReport:
        if not metrics:
            return BiomechanicsReport(
                sport=sport,
                form_score=0.0,
                grade="N/A",
                top_cue="Insufficient pose landmarks visible at contact.",
                feedback=["Ensure full body is visible in frame for biomechanics scoring."],
                metrics=[],
            )

        avg_score = sum(m.score for m in metrics) / len(metrics)
        # Prioritize corrective cues first (lowest scoring metric first)
        ordered = sorted(metrics, key=lambda m: m.score)
        corrective = [m.cue for m in ordered if m.status != "optimal"]
        feedback = corrective if corrective else [m.cue for m in ordered]
        top_cue = feedback[0]

        return BiomechanicsReport(
            sport=sport,
            form_score=round(avg_score, 1),
            grade=_letter_grade(avg_score),
            top_cue=top_cue,
            feedback=feedback,
            metrics=metrics,
        )
