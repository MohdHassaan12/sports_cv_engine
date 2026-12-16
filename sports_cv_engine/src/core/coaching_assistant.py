"""Dual-end (Coach + Player) analysis, mistake diagnosis, practice drills, and optional Gemini integration."""

from __future__ import annotations

import os
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .monitoring import MistakeItem, SessionMonitor, SessionRecord


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def _compute_consistency(speeds: List[float]) -> float:
    """Return a 0-100 consistency score from speed variance (higher = steadier execution)."""
    valid = [s for s in speeds if s > 0.0]
    if len(valid) < 2:
        return 80.0 if len(valid) == 1 else 0.0
    mean_v = statistics.mean(valid)
    if mean_v <= 1e-6:
        return 0.0
    cv = statistics.pstdev(valid) / mean_v
    return round(max(0.0, min(100.0, 100.0 * (1.0 - min(cv, 1.0)))), 1)


def _extract_biomech_mistakes(summary: Dict[str, Any], sport: str) -> tuple[float, List[MistakeItem]]:
    """Pull form score and biomechanical mistakes from session summary/contact_pose."""
    mistakes: List[MistakeItem] = []
    form_score = _safe_float(summary.get("form_score"), 0.0)

    # Check nested contact_pose / biomechanics dicts used by SoccerAnalyzer, etc.
    biomech = summary.get("biomechanics") or summary.get("contact_biomechanics") or {}
    if not form_score and isinstance(biomech, dict):
        form_score = _safe_float(biomech.get("form_score"), 0.0)

    metrics = biomech.get("metrics", []) if isinstance(biomech, dict) else []
    for m in metrics:
        sc = _safe_float(m.get("score"), 100.0)
        status = str(m.get("status", "optimal"))
        if status != "optimal" and sc < 85.0:
            name = str(m.get("name", "posture"))
            cue = str(m.get("cue", "Adjust joint alignment."))
            ideal = m.get("ideal_range_deg", [0, 0])
            obs = _safe_float(m.get("observed_deg"), 0.0)
            mistakes.append(
                MistakeItem(
                    code=f"biomech_{name}",
                    severity="high" if sc < 65.0 else "medium",
                    title=f"Form deviation: {name.replace('_', ' ').title()}",
                    detail=f"Observed {obs:.1f} deg vs ideal {ideal[0]}-{ideal[1]} deg ({status}). {cue}",
                    drill=f"Shadow-rep drill (3x10 slow-motion reps): {cue}",
                    source="cv_auto",
                )
            )

    if form_score == 0.0 and not metrics:
        # No pose landmarks were captured; provide a gentle setup tip rather than penalizing
        form_score = 75.0
        mistakes.append(
            MistakeItem(
                code="camera_full_body_visibility",
                severity="low",
                title="Full-body pose not consistently visible",
                detail=f"Pose landmarks were sparse for {sport}; keep full body in frame for joint-angle coaching.",
                drill="Place camera 3-5 m back at waist height so head-to-ankle stay visible.",
                source="cv_auto",
            )
        )

    return round(form_score, 1), mistakes


def _detect_sport_mistakes(
    sport: str,
    summary: Dict[str, Any],
    events: List[Dict[str, Any]],
    speeds: List[float],
    consistency: float,
) -> List[MistakeItem]:
    """Detect tactical, tempo, and sport-specific mistakes from events and telemetry."""
    mistakes: List[MistakeItem] = []
    s = sport.lower()

    if len(events) == 0:
        mistakes.append(
            MistakeItem(
                code="no_events_detected",
                severity="low",
                title="No key athletic events captured",
                detail="No shots, strokes, or deliveries were logged in this clip.",
                drill="Record at least 5-10 repetitions per practice set for reliable pattern analysis.",
                source="cv_auto",
            )
        )
        return mistakes

    # Fatigue / late-session drop-off check
    valid_speeds = [sp for sp in speeds if sp > 0.0]
    if len(valid_speeds) >= 6:
        half = len(valid_speeds) // 2
        early_avg = statistics.mean(valid_speeds[:half])
        late_avg = statistics.mean(valid_speeds[half:])
        if early_avg > 0 and (early_avg - late_avg) / early_avg > 0.15:
            mistakes.append(
                MistakeItem(
                    code="late_session_fatigue_dropoff",
                    severity="medium",
                    title="Late-session speed drop-off (fatigue)",
                    detail=f"Speed dropped from {early_avg:.1f} km/h early to {late_avg:.1f} km/h late (-{((early_avg - late_avg) / early_avg) * 100:.0f}%).",
                    drill="Use interval sets (6 reps x 4 sets with 45s rest) to maintain explosive quality under fatigue.",
                    source="cv_auto",
                )
            )

    if consistency < 70.0 and len(valid_speeds) >= 3:
        mistakes.append(
            MistakeItem(
                code="inconsistent_shot_tempo",
                severity="medium",
                title="Inconsistent execution speed",
                detail=f"Speed consistency is {consistency:.1f}% (target >= 75%). Wide pace swings reduce control.",
                drill="Tempo ladder: hit 10 consecutive reps at 75% effort focusing on identical contact timing.",
                source="cv_auto",
            )
        )

    # Sport-specific rules
    if s == "tennis":
        fh = int(summary.get("forehand_count", 0))
        bh = int(summary.get("backhand_count", 0))
        if fh + bh >= 4 and (fh == 0 or bh == 0):
            missing = "backhand" if bh == 0 else "forehand"
            mistakes.append(
                MistakeItem(
                    code=f"tennis_one_wing_bias_{missing}",
                    severity="medium",
                    title=f"Zero {missing} reps in session",
                    detail=f"All {fh + bh} strokes were on one wing; neglecting {missing} creates a match weakness.",
                    drill=f"Run a 20-ball cross-court {missing} feed before free rallying.",
                    source="cv_auto",
                )
            )
    elif s == "soccer":
        goals = int(summary.get("goals", 0))
        shots = int(summary.get("shots", len(events)))
        if shots >= 2 and goals == 0:
            mistakes.append(
                MistakeItem(
                    code="soccer_low_conversion",
                    severity="high",
                    title="0% goal conversion on tracked shots",
                    detail=f"0 goals from {shots} shot(s). Check plant-foot aim and chest-over-ball posture.",
                    drill="Target-corner drill: 10 shots aiming low corners from 11 m, focusing on plant foot pointing at target.",
                    source="cv_auto",
                )
            )
    elif s == "cricket":
        deliveries = int(summary.get("deliveries", len(events)))
        if deliveries >= 3 and consistency < 75.0:
            mistakes.append(
                MistakeItem(
                    code="cricket_line_length_variance",
                    severity="medium",
                    title="Variable bowling pace / release consistency",
                    detail="Delivery speeds varied noticeably across the spell; focus on repeatable run-up rhythm.",
                    drill="Spot-bowling: place a cone on good length (6-8 m) and hit it 4/6 balls per over.",
                    source="cv_auto",
                )
            )
    elif s == "badminton":
        smashes = sum(1 for e in events if "smash" in str(e.get("event_type", "")).lower())
        clears = sum(1 for e in events if "clear" in str(e.get("event_type", "")).lower())
        if len(events) >= 5 and smashes == 0 and clears == 0:
            mistakes.append(
                MistakeItem(
                    code="badminton_low_overhead_attack",
                    severity="low",
                    title="Few overhead attacking/clearing strokes",
                    detail="Session was dominated by flat/net shots; mix in deep clears and steep smashes.",
                    drill="Rear-court footwork: 12x shadow-lunge to backhand/forehand corner + overhead smash.",
                    source="cv_auto",
                )
            )

    return mistakes


class DualFeedbackCoach:
    """Produces both Coach-end and Player-end feedback, mistake fixes, and practice plans."""

    def __init__(self, monitor: Optional[SessionMonitor] = None) -> None:
        self.monitor = monitor or SessionMonitor()

    def analyze_session(
        self,
        telemetry_payload: Dict[str, Any],
        player_id: str = "default_player",
        session_type: str = "practice",
        session_id: Optional[str] = None,
        player_notes: Optional[str] = None,
        coach_notes: Optional[str] = None,
        self_identified_mistakes: Optional[List[str]] = None,
        use_gemini: bool = False,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Run full dual-end (Coach + Player) analysis on a session telemetry JSON payload."""
        summary = telemetry_payload.get("summary", {})
        events = telemetry_payload.get("events", [])
        sport = str(summary.get("sport", "unknown")).lower()

        speeds = [_safe_float(e.get("speed_kmh"), 0.0) for e in events]
        valid_speeds = [sp for sp in speeds if sp > 0.0]
        avg_speed = round(statistics.mean(valid_speeds), 1) if valid_speeds else _safe_float(summary.get("avg_speed_kmh"), 0.0)
        max_speed = round(max(valid_speeds), 1) if valid_speeds else _safe_float(summary.get("max_speed_kmh"), 0.0)
        consistency = _compute_consistency(speeds)

        form_score, biomech_mistakes = _extract_biomech_mistakes(summary, sport)
        tactical_mistakes = _detect_sport_mistakes(sport, summary, events, speeds, consistency)
        all_mistakes = biomech_mistakes + tactical_mistakes

        # Sort high -> medium -> low
        sev_rank = {"high": 0, "medium": 1, "low": 2}
        all_mistakes.sort(key=lambda m: sev_rank.get(m.severity, 3))

        sid = session_id or f"{sport}_{player_id}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

        # Cross-session progress context
        progress_before = self.monitor.compute_progress(player_id=player_id, sport=sport)

        # Coach-end perspective
        drills = [m.drill for m in all_mistakes[:3]]
        coach_summary = self._build_coach_summary(sport, len(events), avg_speed, max_speed, form_score, consistency, all_mistakes)
        coach_feedback: Dict[str, Any] = {
            "summary": coach_summary,
            "priority_mistakes": [m.to_dict() for m in all_mistakes[:3]],
            "drills": drills,
            "coach_notes": coach_notes or "",
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        # Player-end self-analysis perspective
        player_reflection = self._build_player_guidance(
            sport=sport,
            avg_speed=avg_speed,
            max_speed=max_speed,
            form_score=form_score,
            consistency=consistency,
            mistakes=all_mistakes,
            progress_before=progress_before,
            player_notes=player_notes,
            self_identified_mistakes=self_identified_mistakes,
        )

        # Dual-end alignment (reconciling Coach/CV findings vs Player self-identified issues)
        dual_alignment = self._reconcile_both_ends(all_mistakes, self_identified_mistakes or [])

        # Optional Gemini / Decisions API enrichment
        gemini_insights: Optional[Dict[str, Any]] = None
        if use_gemini:
            gemini_insights = self._try_gemini_enrichment(
                sport=sport,
                summary=summary,
                mistakes=[m.to_dict() for m in all_mistakes],
                player_notes=player_notes or "",
                coach_notes=coach_notes or "",
            )
            if gemini_insights:
                coach_feedback["gemini_insights"] = gemini_insights

        record = SessionRecord(
            session_id=sid,
            timestamp_iso=datetime.now(timezone.utc).isoformat(),
            player_id=player_id,
            sport=sport,
            session_type=session_type,
            input_video=str(summary.get("input_video", "")),
            telemetry_json=str(summary.get("telemetry_json", "")),
            total_events=len(events),
            avg_speed_kmh=avg_speed,
            max_speed_kmh=max_speed,
            form_score=form_score,
            consistency_score=consistency,
            mistakes=[m.to_dict() for m in all_mistakes],
            coach_feedback=coach_feedback,
            player_reflection=player_reflection,
            dual_alignment=dual_alignment,
        )

        if persist:
            self.monitor.upsert_session(record)
            progress_after = self.monitor.compute_progress(player_id=player_id, sport=sport)
        else:
            progress_after = progress_before

        return {
            "session": record.to_dict(),
            "progress": progress_after,
            "gemini_insights": gemini_insights,
        }

    def _build_coach_summary(
        self,
        sport: str,
        total_events: int,
        avg_speed: float,
        max_speed: float,
        form_score: float,
        consistency: float,
        mistakes: List[MistakeItem],
    ) -> str:
        top_issue = mistakes[0].title if mistakes else "No major faults detected"
        return (
            f"[{sport.upper()} COACH] {total_events} events | Form {form_score:.1f}/100 | "
            f"Consistency {consistency:.1f}% | Avg/Max {avg_speed:.1f}/{max_speed:.1f} km/h. "
            f"Top priority: {top_issue}."
        )

    def _build_player_guidance(
        self,
        sport: str,
        avg_speed: float,
        max_speed: float,
        form_score: float,
        consistency: float,
        mistakes: List[MistakeItem],
        progress_before: Dict[str, Any],
        player_notes: Optional[str],
        self_identified_mistakes: Optional[List[str]],
    ) -> Dict[str, Any]:
        strengths: List[str] = []
        if form_score >= 80.0:
            strengths.append(f"Strong mechanics ({form_score:.1f}/100 form score).")
        if consistency >= 75.0:
            strengths.append(f"Steady execution tempo ({consistency:.1f}% consistency).")
        if max_speed > 0.0:
            strengths.append(f"Peak velocity reached {max_speed:.1f} km/h (avg {avg_speed:.1f} km/h).")
        if not strengths:
            strengths.append("Completed baseline tracking session—now you have measurable targets.")

        prev_form = progress_before.get("form_score_latest")
        if prev_form is not None:
            delta = round(form_score - float(prev_form), 1)
            trend_msg = (
                f"Form moved {delta:+} points vs your last {sport} session ({prev_form} -> {form_score})."
            )
        else:
            trend_msg = "First tracked session—future sessions will measure your speed and form gains against today."

        next_focus = mistakes[0].drill if mistakes else "Maintain current form and gradually increase intensity by 5%."
        return {
            "what_went_well": strengths,
            "progress_vs_last_session": trend_msg,
            "mistakes_to_fix": [
                {"title": m.title, "how_to_fix": m.drill} for m in mistakes[:3]
            ],
            "next_session_focus": next_focus,
            "self_check_questions": [
                "Did my body feel balanced at contact/release on my best 3 reps?",
                "Where did fatigue first change my timing or posture?",
            ],
            "self_notes": player_notes or "",
            "self_identified_mistakes": self_identified_mistakes or [],
        }

    def _reconcile_both_ends(
        self,
        cv_mistakes: List[MistakeItem],
        player_issues: List[str],
    ) -> Dict[str, Any]:
        """Compare CV/Coach findings with Player self-identified issues to surface blind spots."""
        cv_titles = [m.title for m in cv_mistakes]
        matched: List[str] = []
        blind_spots: List[str] = []

        lowered_player = [p.lower() for p in player_issues]
        for m in cv_mistakes:
            words = [w for w in re.findall(r"[a-z0-9]+", m.title.lower()) if len(w) > 3]
            if any(any(w in p for w in words) for p in lowered_player):
                matched.append(m.title)
            else:
                blind_spots.append(m.title)

        return {
            "shared_findings": matched,
            "coach_cv_blind_spots_for_player": blind_spots[:3],
            "player_only_concerns": [
                p for p in player_issues
                if not any(any(w in p.lower() for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 3) for t in cv_titles)
            ],
        }

    def _try_gemini_enrichment(
        self,
        sport: str,
        summary: Dict[str, Any],
        mistakes: List[Dict[str, Any]],
        player_notes: str,
        coach_notes: str,
    ) -> Optional[Dict[str, Any]]:
        """Optional Gemini / Decisions API enrichment when GEMINI_API_KEY and google-genai are available."""
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            return None
        try:
            from google import genai  # type: ignore
        except ImportError:
            return None

        client = genai.Client(api_key=api_key)
        prompt_context = {
            "sport": sport,
            "summary": summary,
            "detected_mistakes": mistakes[:5],
            "player_notes": player_notes,
            "coach_notes": coach_notes,
        }

        # Prefer Decisions API (gemini-decision-1) if exposed in installed google-genai SDK
        if hasattr(client, "decisions"):
            try:
                resp = client.decisions.create(
                    model="gemini-decision-1",
                    input=str(prompt_context),
                    questions=[
                        {
                            "id": "needs_technique_reset",
                            "type": "noul",
                            "question": "Does the telemetry show a technique/biomechanics issue that should be fixed before adding speed?",
                        },
                        {
                            "id": "primary_focus_area",
                            "type": "choice",
                            "question": "Which training pillar should the next practice prioritize?",
                            "choices": ["biomechanics_form", "consistency_tempo", "power_speed", "tactical_placement"],
                        },
                    ],
                )
                return {"backend": "gemini-decision-1", "decisions": str(resp)}
            except Exception:
                pass

        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=(
                    "You are an elite sports coach and player-development analyst. "
                    "Given this JSON telemetry, provide 2 concise coach cues and 2 concise player self-practice tips:\n"
                    f"{prompt_context}"
                ),
            )
            return {"backend": "gemini-2.5-flash", "advice": getattr(resp, "text", str(resp))}
        except Exception:
            return None

    def export_report_markdown(self, analysis: Dict[str, Any], output_path: str | Path) -> Path:
        """Write a human-readable Markdown dual-end coaching & self-analysis report."""
        s = analysis["session"]
        prog = analysis["progress"]
        cf = s.get("coach_feedback", {})
        pr = s.get("player_reflection", {})
        align = s.get("dual_alignment", {})

        lines: List[str] = [
            f"# Dual-End Coaching & Player Self-Analysis Report",
            f"",
            f"- **Session ID:** `{s['session_id']}`",
            f"- **Player:** `{s['player_id']}` | **Sport:** `{s['sport']}` | **Type:** `{s['session_type']}`",
            f"- **Metrics:** Events `{s['total_events']}` | Form `{s['form_score']}/100` | Consistency `{s['consistency_score']}%` | Avg/Max Speed `{s['avg_speed_kmh']}/{s['max_speed_kmh']} km/h`",
            f"",
            f"## 1. Coach-End Analysis & Monitoring",
            f"{cf.get('summary', '')}",
            f"",
            f"### Priority Mistakes & Prescribed Drills",
        ]
        for m in s.get("mistakes", []):
            lines.append(f"- **[{m['severity'].upper()}] {m['title']}**: {m['detail']}")
            lines.append(f"  - *Drill:* {m['drill']}")
        if cf.get("coach_notes"):
            lines.append(f"\n**Coach Notes:** {cf['coach_notes']}")

        lines.extend([
            f"",
            f"## 2. Player-End Self-Analysis & Practice Plan",
            f"- **Progress vs Last Session:** {pr.get('progress_vs_last_session', '')}",
            f"- **Next Session Focus:** {pr.get('next_session_focus', '')}",
            f"- **What Went Well:**",
        ])
        for item in pr.get("what_went_well", []):
            lines.append(f"  - {item}")
        if pr.get("self_notes"):
            lines.append(f"- **Player Self-Notes:** {pr['self_notes']}")

        lines.extend([
            f"",
            f"## 3. Two-Way Alignment (Coach ↔ Player)",
            f"- **Shared Findings:** {', '.join(align.get('shared_findings', [])) or 'None'}",
            f"- **CV/Coach Blind Spots for Player:** {', '.join(align.get('coach_cv_blind_spots_for_player', [])) or 'None'}",
            f"- **Player-Only Concerns:** {', '.join(align.get('player_only_concerns', [])) or 'None'}",
            f"",
            f"## 4. Multi-Session Monitoring Trend",
            f"- **Sessions Tracked:** {prog.get('session_count', 1)} | **Status:** `{prog.get('status', 'baseline')}`",
            f"- **Resolved Mistakes:** {', '.join(prog.get('resolved_mistakes', [])) or 'None yet'}",
            f"- **Recurring Mistakes:** {', '.join(prog.get('recurring_mistakes', [])) or 'None'}",
        ])

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out
