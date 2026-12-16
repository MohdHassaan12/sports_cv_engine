#!/usr/bin/env python3
"""CLI entry point for the Multi-Sport Computer Vision Engine.

Supports both file-based processing (--input) and live camera coaching (--source).

Live camera examples (macOS):
    # Built-in MacBook webcam
    .venv/bin/python run.py --sport tennis --source 0

    # iPhone Continuity Camera on tripod (auto-detected via Apple ID)
    .venv/bin/python run.py --sport soccer --source 1 --resolution 1920x1080

    # Live with local RF-DETR for zero network latency
    .venv/bin/python run.py --sport basketball --source 1 --backend rfdetr --downscale 640

Hotkeys (live mode window):
    q       quit
    r       reset all stats
    SPACE   freeze / unfreeze the contact pose snapshot
    s       save a PNG screenshot
    v       start / stop MP4 recording + JSON/CSV telemetry export
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from src.core.base_sport import SportRegistry
import src.sports  # noqa: F401  (registers all sport plugins)


def _load_dotenv_if_present(env_path: Path) -> None:
    try:
        from dotenv import load_dotenv

        if env_path.exists():
            load_dotenv(env_path)
    except ImportError:
        pass


def _load_config(sport: str, custom_config: str | None) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required. Run: pip install -r requirements.txt") from exc

    if custom_config:
        cfg_path = Path(custom_config)
    else:
        base_dir = Path(__file__).resolve().parent
        primary = base_dir / "configs" / f"{sport}.yaml"
        template = base_dir / "configs" / "templates" / f"{sport}.yaml"
        cfg_path = primary if primary.exists() else template

    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found for sport '{sport}': {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _parse_resolution(value: str | None) -> tuple[int, int] | None:
    """Parse '1920x1080' or '1280x720' into (width, height)."""
    if not value:
        return None
    parts = value.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution '{value}'. Use WIDTHxHEIGHT, e.g. 1920x1080")
    return (int(parts[0]), int(parts[1]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Sport Computer Vision Engine (RF-DETR + MediaPipe + OpenCV)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    # Mode selection
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--input", type=str, help="Path to input video (.mp4 / .mov) for file processing")
    mode.add_argument(
        "--source",
        type=str,
        default=None,
        help=(
            "Live camera source: integer index (0=webcam, 1=iPhone Continuity Camera) "
            "or 'webcam'/'iphone' shorthand"
        ),
    )

    parser.add_argument("--sport", type=str, help="Sport plugin to run (tennis, soccer, basketball, cricket, badminton)")
    parser.add_argument("--output", type=str, help="Path to annotated output video (.mp4) [file mode]")
    parser.add_argument("--config", type=str, default=None, help="Optional custom YAML config path")
    parser.add_argument(
        "--backend",
        type=str,
        choices=["roboflow", "rfdetr", "mock"],
        default=None,
        help="Override detector backend (default comes from YAML config)",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Override Roboflow model_id (e.g., my-soccer-model/1)",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for quick tests [file mode]")
    parser.add_argument(
        "--max-width",
        type=int,
        default=1280,
        help="Max processing width in pixels for file mode (0 = native resolution, default: 1280)",
    )
    parser.add_argument("--list-sports", action="store_true", help="List all registered sport plugins and exit")
    parser.add_argument("--list-cameras", action="store_true", help="Probe and list available camera indices (webcam / iPhone) and exit")

    # Live camera options
    live_group = parser.add_argument_group("live camera options")
    live_group.add_argument(
        "--resolution",
        type=str,
        default=None,
        help="Requested camera resolution, e.g. 1920x1080 (default: camera native)",
    )
    live_group.add_argument(
        "--downscale",
        type=int,
        default=None,
        help=(
            "Downscale frame width for inference (e.g. 640). "
            "Reduces detection latency while keeping full-res display. "
            "Landmarks are automatically scaled back up."
        ),
    )
    live_group.add_argument(
        "--output-dir",
        type=str,
        default="outputs/live",
        help="Directory for live snapshots, recordings, and telemetry (default: outputs/live)",
    )

    # Monitoring & dual-end coaching options
    coach_group = parser.add_argument_group("monitoring & dual-end coaching options")
    coach_group.add_argument("--player", type=str, default="default_player", help="Player ID for session monitoring")
    coach_group.add_argument(
        "--session-type",
        type=str,
        choices=["practice", "match"],
        default="practice",
        help="Session type (practice or match)",
    )
    coach_group.add_argument("--player-notes", type=str, default=None, help="Optional player self-reflection notes")
    coach_group.add_argument("--coach-notes", type=str, default=None, help="Optional coach review notes")
    coach_group.add_argument("--use-gemini", action="store_true", help="Enrich coaching insights via Gemini / Decisions API if GEMINI_API_KEY is set")
    coach_group.add_argument("--no-monitor", action="store_true", help="Disable automatic session monitoring & coaching report generation")

    return parser.parse_args()


def _resolve_source(source_str: str) -> int:
    """Convert source string to camera index."""
    aliases = {
        "webcam": 0,
        "macbook": 0,
        "builtin": 0,
        "iphone": 1,
        "continuity": 1,
        "phone": 1,
    }
    lowered = source_str.strip().lower()
    if lowered in aliases:
        return aliases[lowered]
    try:
        return int(source_str)
    except ValueError:
        raise ValueError(
            f"Invalid --source '{source_str}'. "
            "Use an integer (0=webcam, 1=iPhone) or a name: webcam, iphone"
        )


def main() -> None:
    _load_dotenv_if_present(Path(__file__).resolve().parent / ".env")
    args = parse_args()

    if args.list_sports:
        print("Registered sports:", ", ".join(SportRegistry.list_sports()))
        return

    if args.list_cameras:
        from src.core.live_pipeline import list_available_cameras

        cams = list_available_cameras()
        if not cams:
            print("No cameras detected. Check macOS Camera permissions for your terminal/IDE.")
        else:
            print("Available cameras:")
            for c in cams:
                print(f"  --source {c['index']}  ({c['width']}x{c['height']} @ {c['fps']} FPS)")
        return

    if not args.sport:
        raise SystemExit("Please provide --sport (or use --list-sports).")

    sport = args.sport.lower()
    config = _load_config(sport, args.config)

    # ---- Live camera mode ----
    if args.source is not None:
        from src.core.live_pipeline import LivePipeline

        source_idx = _resolve_source(args.source)
        resolution = _parse_resolution(args.resolution)

        print(f"╔══════════════════════════════════════════════════════╗")
        print(f"║  Sports CV Engine — {sport.upper():^14s} LIVE MODE       ║")
        print(f"╠══════════════════════════════════════════════════════╣")
        print(f"║  Camera: source {source_idx}" + " " * (38 - len(str(source_idx))) + "║")
        if resolution:
            res_str = f"{resolution[0]}×{resolution[1]}"
            print(f"║  Resolution: {res_str}" + " " * (40 - len(res_str)) + "║")
        if args.downscale:
            print(f"║  Inference downscale: {args.downscale}px" + " " * (31 - len(str(args.downscale))) + "║")
        print(f"║                                                      ║")
        print(f"║  Hotkeys: q=quit r=reset SPACE=freeze s=snap v=rec   ║")
        print(f"╚══════════════════════════════════════════════════════╝")

        pipeline = LivePipeline(
            sport=sport,
            config=config,
            source=source_idx,
            resolution=resolution,
            inference_downscale=args.downscale,
            output_dir=args.output_dir,
            backend_override=args.backend,
            model_id_override=args.model_id,
        )
        summary = pipeline.run()
        print("\n--- Live Session Summary ---")
        print(json.dumps(summary, indent=2))
        return

    # ---- File processing mode ----
    if not args.input:
        raise SystemExit(
            "Please provide --input <video> for file processing or --source <camera> for live mode.\n"
            "Examples:\n"
            "  .venv/bin/python run.py --sport tennis --input video.mp4\n"
            "  .venv/bin/python run.py --sport tennis --source 0\n"
            "  .venv/bin/python run.py --sport soccer --source iphone --resolution 1920x1080"
        )

    from src.core.pipeline import VideoPipeline

    in_path = Path(args.input)
    out_path = Path(args.output) if args.output else Path("outputs") / f"{in_path.stem}_{sport}_annotated.mp4"

    pipeline = VideoPipeline(
        sport=sport,
        config=config,
        backend_override=args.backend,
        model_id_override=args.model_id,
        max_width=args.max_width,
    )
    summary = pipeline.run(input_path=in_path, output_path=out_path, max_frames=args.max_frames)

    if not args.no_monitor:
        from src.core.coaching_assistant import DualFeedbackCoach
        from src.core.monitoring import SessionMonitor

        telemetry_path = Path(summary["telemetry_json"])
        with telemetry_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        monitor = SessionMonitor(out_path.parent / "monitoring" / "sessions.jsonl")
        coach = DualFeedbackCoach(monitor=monitor)
        analysis = coach.analyze_session(
            telemetry_payload=payload,
            player_id=args.player,
            session_type=args.session_type,
            player_notes=args.player_notes,
            coach_notes=args.coach_notes,
            use_gemini=args.use_gemini,
            persist=True,
        )
        report_md = coach.export_report_markdown(
            analysis, out_path.with_name(f"{out_path.stem}_coaching_report.md")
        )
        report_json = out_path.with_name(f"{out_path.stem}_coaching_report.json")
        report_json.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
        dash_path = monitor.export_dashboard_html(
            out_path.parent / "monitoring" / "dashboard.html",
            player_id=args.player,
            sport=sport,
        )
        summary["session_id"] = analysis["session"]["session_id"]
        summary["coaching_report_md"] = str(report_md)
        summary["coaching_report_json"] = str(report_json)
        summary["monitoring_dashboard"] = str(dash_path)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
