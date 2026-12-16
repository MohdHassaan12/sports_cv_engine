#!/usr/bin/env python3
"""CLI for the Dual-End (Coach + Player) Monitoring & Practice Improvement System."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly as `python scripts/coach_monitor.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.coaching_assistant import DualFeedbackCoach
from src.core.monitoring import SessionMonitor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Manage Sports CV Monitoring, Coach Reviews, and Player Self-Analysis"
    )
    parser.add_argument(
        "--store",
        type=str,
        default="outputs/monitoring/sessions.jsonl",
        help="Path to monitoring sessions JSONL store",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. Analyze an existing telemetry JSON
    p_an = sub.add_parser("analyze", help="Run dual-end Coach + Player analysis on a telemetry JSON")
    p_an.add_argument("--telemetry", required=True, help="Path to <run>.json telemetry file")
    p_an.add_argument("--player", default="default_player", help="Player ID")
    p_an.add_argument("--session-type", choices=["practice", "match"], default="practice")
    p_an.add_argument("--player-notes", default=None, help="Player self-reflection notes")
    p_an.add_argument("--coach-notes", default=None, help="Coach review notes")
    p_an.add_argument(
        "--self-mistakes",
        nargs="*",
        default=None,
        help="Mistakes the player noticed themselves (space-separated strings)",
    )
    p_an.add_argument("--use-gemini", action="store_true", help="Use Gemini / Decisions API if GEMINI_API_KEY is set")
    p_an.add_argument("--report-out", default=None, help="Optional Markdown report output path")

    # 2. Player self-reflection on an existing session
    p_pl = sub.add_parser("player-reflect", help="Submit player self-analysis for a monitored session")
    p_pl.add_argument("--session-id", required=True, help="Target session ID")
    p_pl.add_argument("--notes", required=True, help="What you felt went well / struggled with")
    p_pl.add_argument("--effort", type=int, default=7, help="Perceived effort 1-10")
    p_pl.add_argument("--confidence", type=int, default=7, help="Confidence 1-10")
    p_pl.add_argument("--mistakes", nargs="*", default=None, help="Mistakes you noticed")

    # 3. Coach review on an existing session
    p_co = sub.add_parser("coach-review", help="Submit coach review notes & drills for a monitored session")
    p_co.add_argument("--session-id", required=True, help="Target session ID")
    p_co.add_argument("--notes", required=True, help="Coach technical/tactical feedback")
    p_co.add_argument("--drills", nargs="*", default=None, help="Additional prescribed drills")
    p_co.add_argument("--reviewer", default="head_coach", help="Coach identifier")

    # 4. Cross-session progress
    p_pr = sub.add_parser("progress", help="Show player progress & mistake resolution across sessions")
    p_pr.add_argument("--player", required=True, help="Player ID")
    p_pr.add_argument("--sport", default=None, help="Optional sport filter")

    # 5. Export HTML dashboard
    p_da = sub.add_parser("dashboard", help="Generate HTML monitoring dashboard")
    p_da.add_argument("--player", default=None, help="Optional player ID filter")
    p_da.add_argument("--sport", default=None, help="Optional sport filter")
    p_da.add_argument("--out", default="outputs/monitoring/dashboard.html", help="Output HTML path")

    args = parser.parse_args()
    monitor = SessionMonitor(args.store)
    coach = DualFeedbackCoach(monitor=monitor)

    if args.cmd == "analyze":
        with Path(args.telemetry).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        res = coach.analyze_session(
            telemetry_payload=payload,
            player_id=args.player,
            session_type=args.session_type,
            player_notes=args.player_notes,
            coach_notes=args.coach_notes,
            self_identified_mistakes=args.self_mistakes,
            use_gemini=args.use_gemini,
            persist=True,
        )
        if args.report_out:
            coach.export_report_markdown(res, args.report_out)
        print(json.dumps(res, indent=2))
    elif args.cmd == "player-reflect":
        rec = monitor.add_player_reflection(
            session_id=args.session_id,
            self_notes=args.notes,
            perceived_effort=args.effort,
            confidence=args.confidence,
            self_identified_mistakes=args.mistakes,
        )
        print(json.dumps(rec.to_dict(), indent=2))
    elif args.cmd == "coach-review":
        rec = monitor.add_coach_review(
            session_id=args.session_id,
            coach_notes=args.notes,
            focus_drills=args.drills,
            reviewer=args.reviewer,
        )
        print(json.dumps(rec.to_dict(), indent=2))
    elif args.cmd == "progress":
        print(json.dumps(monitor.compute_progress(player_id=args.player, sport=args.sport), indent=2))
    elif args.cmd == "dashboard":
        out = monitor.export_dashboard_html(output_path=args.out, player_id=args.player, sport=args.sport)
        print(f"Dashboard written to: {out}")


if __name__ == "__main__":
    main()
