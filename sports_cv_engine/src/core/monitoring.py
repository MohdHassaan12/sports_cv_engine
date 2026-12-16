"""Persistent session monitoring store, cross-session trend engine, and HTML dashboard."""

from __future__ import annotations

import html
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class MistakeItem:
    """Structured mistake detected by CV telemetry or coach/player review."""

    code: str
    severity: str  # "high" | "medium" | "low"
    title: str
    detail: str
    drill: str
    occurrences: int = 1
    source: str = "cv_auto"  # "cv_auto" | "coach" | "player" | "gemini_decisions"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SessionRecord:
    """Single monitored practice or match session stored in the monitoring log."""

    session_id: str
    timestamp_iso: str
    player_id: str
    sport: str
    session_type: str = "practice"  # "practice" | "match"
    input_video: str = ""
    telemetry_json: str = ""
    total_events: int = 0
    avg_speed_kmh: float = 0.0
    max_speed_kmh: float = 0.0
    form_score: float = 0.0
    consistency_score: float = 0.0
    mistakes: List[Dict[str, Any]] = field(default_factory=list)
    coach_feedback: Dict[str, Any] = field(default_factory=dict)
    player_reflection: Dict[str, Any] = field(default_factory=dict)
    dual_alignment: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SessionMonitor:
    """Manages persistent session history, progress deltas, and HTML monitoring dashboards."""

    def __init__(self, store_path: str | Path = "outputs/monitoring/sessions.jsonl") -> None:
        self.store_path = Path(store_path)

    def load_sessions(
        self,
        player_id: Optional[str] = None,
        sport: Optional[str] = None,
    ) -> List[SessionRecord]:
        if not self.store_path.exists():
            return []
        records: List[SessionRecord] = []
        with self.store_path.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                data = json.loads(raw)
                rec = SessionRecord(**data)
                if player_id and rec.player_id != player_id:
                    continue
                if sport and rec.sport.lower() != sport.lower():
                    continue
                records.append(rec)
        return records

    def save_all(self, records: List[SessionRecord]) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with self.store_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    def upsert_session(self, record: SessionRecord) -> SessionRecord:
        """Insert or update a session record by session_id."""
        records = self.load_sessions()
        replaced = False
        for i, existing in enumerate(records):
            if existing.session_id == record.session_id:
                records[i] = record
                replaced = True
                break
        if not replaced:
            records.append(record)
        self.save_all(records)
        return record

    def get_session(self, session_id: str) -> Optional[SessionRecord]:
        for rec in self.load_sessions():
            if rec.session_id == session_id:
                return rec
        return None

    def add_coach_review(
        self,
        session_id: str,
        coach_notes: str,
        focus_drills: Optional[List[str]] = None,
        reviewer: str = "head_coach",
    ) -> SessionRecord:
        """Attach coach-end review notes and drills to an existing session."""
        rec = self.get_session(session_id)
        if rec is None:
            raise KeyError(f"Session '{session_id}' not found in {self.store_path}")
        cf = dict(rec.coach_feedback)
        cf["coach_notes"] = coach_notes
        if focus_drills:
            existing_drills = list(cf.get("drills", []))
            for d in focus_drills:
                if d not in existing_drills:
                    existing_drills.append(d)
            cf["drills"] = existing_drills
        cf["reviewed_by"] = reviewer
        cf["reviewed_at"] = datetime.now(timezone.utc).isoformat()
        rec.coach_feedback = cf
        return self.upsert_session(rec)

    def add_player_reflection(
        self,
        session_id: str,
        self_notes: str,
        perceived_effort: int = 7,
        confidence: int = 7,
        self_identified_mistakes: Optional[List[str]] = None,
    ) -> SessionRecord:
        """Attach player-end self-analysis and perceived effort/confidence to a session."""
        rec = self.get_session(session_id)
        if rec is None:
            raise KeyError(f"Session '{session_id}' not found in {self.store_path}")
        pr = dict(rec.player_reflection)
        pr["self_notes"] = self_notes
        pr["perceived_effort"] = max(1, min(10, int(perceived_effort)))
        pr["confidence"] = max(1, min(10, int(confidence)))
        if self_identified_mistakes is not None:
            pr["self_identified_mistakes"] = self_identified_mistakes
        pr["submitted_at"] = datetime.now(timezone.utc).isoformat()
        rec.player_reflection = pr
        return self.upsert_session(rec)

    def compute_progress(
        self,
        player_id: str,
        sport: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute cross-session deltas, recurring mistakes, and improvement velocity."""
        sessions = self.load_sessions(player_id=player_id, sport=sport)
        if not sessions:
            return {
                "player_id": player_id,
                "sport": sport or "all",
                "session_count": 0,
                "message": "No sessions recorded yet.",
            }

        latest = sessions[-1]
        if len(sessions) == 1:
            return {
                "player_id": player_id,
                "sport": sport or latest.sport,
                "session_count": 1,
                "latest_session_id": latest.session_id,
                "form_score_latest": latest.form_score,
                "form_score_delta": 0.0,
                "avg_speed_delta_kmh": 0.0,
                "consistency_delta": 0.0,
                "recurring_mistakes": [m.get("code") for m in latest.mistakes],
                "resolved_mistakes": [],
                "status": "baseline_established",
            }

        prev = sessions[-2]
        prev_codes = {m.get("code") for m in prev.mistakes if m.get("code")}
        latest_codes = {m.get("code") for m in latest.mistakes if m.get("code")}

        resolved = sorted(prev_codes - latest_codes)
        recurring = sorted(prev_codes & latest_codes)
        new_issues = sorted(latest_codes - prev_codes)

        best_form = max(s.form_score for s in sessions)
        best_speed = max(s.max_speed_kmh for s in sessions)

        return {
            "player_id": player_id,
            "sport": sport or latest.sport,
            "session_count": len(sessions),
            "latest_session_id": latest.session_id,
            "previous_session_id": prev.session_id,
            "form_score_latest": round(latest.form_score, 1),
            "form_score_delta": round(latest.form_score - prev.form_score, 1),
            "avg_speed_latest_kmh": round(latest.avg_speed_kmh, 1),
            "avg_speed_delta_kmh": round(latest.avg_speed_kmh - prev.avg_speed_kmh, 1),
            "consistency_latest": round(latest.consistency_score, 1),
            "consistency_delta": round(latest.consistency_score - prev.consistency_score, 1),
            "personal_best_form": round(best_form, 1),
            "personal_best_speed_kmh": round(best_speed, 1),
            "resolved_mistakes": resolved,
            "recurring_mistakes": recurring,
            "new_mistakes": new_issues,
            "status": "improving" if latest.form_score >= prev.form_score else "needs_focus",
        }

    def export_dashboard_html(
        self,
        output_path: str | Path = "outputs/monitoring/dashboard.html",
        player_id: Optional[str] = None,
        sport: Optional[str] = None,
    ) -> Path:
        """Render a self-contained HTML monitoring dashboard with Coach & Player views."""
        sessions = self.load_sessions(player_id=player_id, sport=sport)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        rows_html = []
        for s in reversed(sessions):
            mistakes_txt = ", ".join(html.escape(str(m.get("title", ""))) for m in s.mistakes[:3]) or "None"
            coach_note = html.escape(str(s.coach_feedback.get("coach_notes") or s.coach_feedback.get("summary") or "—"))
            player_note = html.escape(str(s.player_reflection.get("self_notes") or s.player_reflection.get("next_session_focus") or "—"))
            rows_html.append(
                f"<tr>"
                f"<td><code>{html.escape(s.session_id)}</code><br><small>{html.escape(s.session_type)}</small></td>"
                f"<td>{html.escape(s.player_id)}</td>"
                f"<td>{html.escape(s.sport)}</td>"
                f"<td>{s.total_events}</td>"
                f"<td>{s.avg_speed_kmh:.1f} / {s.max_speed_kmh:.1f} km/h</td>"
                f"<td><b>{s.form_score:.1f}</b></td>"
                f"<td>{s.consistency_score:.1f}%</td>"
                f"<td>{mistakes_txt}</td>"
                f"<td>{coach_note}</td>"
                f"<td>{player_note}</td>"
                f"</tr>"
            )

        progress = self.compute_progress(
            player_id=player_id or (sessions[-1].player_id if sessions else "default_player"),
            sport=sport,
        )

        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Sports CV Monitoring &amp; Dual-End Coaching Dashboard</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
    h1, h2 {{ color: #f8fafc; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 24px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }}
    .card .label {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; }}
    .card .val {{ font-size: 24px; font-weight: 700; margin-top: 6px; color: #38bdf8; }}
    table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; font-size: 13px; vertical-align: top; }}
    th {{ background: #0b1220; color: #94a3b8; font-weight: 600; }}
    code {{ color: #a5f3fc; }}
  </style>
</head>
<body>
  <h1>Sports CV Monitoring &amp; Dual-End Coaching Dashboard</h1>
  <div class="cards">
    <div class="card"><div class="label">Player</div><div class="val">{html.escape(str(progress.get("player_id", "—")))}</div></div>
    <div class="card"><div class="label">Sessions Tracked</div><div class="val">{progress.get("session_count", 0)}</div></div>
    <div class="card"><div class="label">Latest Form Score</div><div class="val">{progress.get("form_score_latest", 0.0)} ({progress.get("form_score_delta", 0.0):+})</div></div>
    <div class="card"><div class="label">Avg Speed Delta</div><div class="val">{progress.get("avg_speed_delta_kmh", 0.0):+} km/h</div></div>
    <div class="card"><div class="label">Resolved Mistakes</div><div class="val">{len(progress.get("resolved_mistakes", []))}</div></div>
  </div>
  <h2>Session Log (Coach View &amp; Player Self-Analysis)</h2>
  <table>
    <thead>
      <tr>
        <th>Session</th><th>Player</th><th>Sport</th><th>Events</th>
        <th>Avg / Max Speed</th><th>Form</th><th>Consistency</th>
        <th>Top Mistakes</th><th>Coach Feedback</th><th>Player Self-Analysis</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html) if rows_html else '<tr><td colspan="10">No sessions recorded yet.</td></tr>'}
    </tbody>
  </table>
</body>
</html>
"""
        out.write_text(html_doc, encoding="utf-8")
        return out
