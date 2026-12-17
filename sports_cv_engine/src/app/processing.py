"""Background processing for uploaded videos, plus shared post-processing
(coaching report + browser-playable video) used by uploads and live sessions."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

from ..core.config import load_sport_config
from .store import SessionStore


def make_browser_playable(src: Path, dst: Path) -> bool:
    """Re-encode to H.264 + faststart so every browser can play it.

    OpenCV often writes 'mp4v' (MPEG-4 Part 2), which Chrome and Safari will not play.
    Needs ffmpeg on PATH (macOS: `brew install ffmpeg`). Returns False if unavailable.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not src.exists():
        return False
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", str(dst),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=1800)
        return dst.exists()
    except (subprocess.SubprocessError, OSError):
        return False


def write_coaching_report(
    store: SessionStore,
    session_id: str,
    payload: Dict[str, Any],
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    from ..core.coaching_assistant import DualFeedbackCoach
    from ..core.monitoring import SessionMonitor

    meta = store.read_meta(session_id) or {}
    d = store.dir_for(session_id)
    monitor = SessionMonitor(store.root.parent / "monitoring" / "sessions.jsonl")
    coach = DualFeedbackCoach(monitor=monitor)
    analysis = coach.analyze_session(
        telemetry_payload=payload,
        player_id=meta.get("player") or "default_player",
        session_type=meta.get("session_type") or "practice",
        session_id=session_id,
        player_notes=notes,
        persist=True,
    )
    coach.export_report_markdown(analysis, d / "coaching_report.md")
    (d / "coaching_report.json").write_text(json.dumps(analysis, indent=2, default=str), encoding="utf-8")
    return analysis


def finalize_session(store: SessionStore, session_id: str, notes: Optional[str] = None) -> None:
    """Coaching report + web-playable video, shared by uploads and live sessions."""
    d = store.dir_for(session_id)
    telem = d / "annotated.json"
    if telem.exists():
        payload = json.loads(telem.read_text(encoding="utf-8"))
        try:
            write_coaching_report(store, session_id, payload, notes=notes)
        except Exception as exc:  # report is a bonus; never fail the whole session on it
            store.update_meta(session_id, coaching_error=str(exc))
    store.update_meta(session_id, status="encoding", progress=0.97)
    playable = make_browser_playable(d / "annotated.mp4", d / "annotated_web.mp4")
    store.update_meta(session_id, web_video=playable)


def run_upload_job(
    store: SessionStore,
    session_id: str,
    input_path: Path,
    backend: Optional[str] = None,
    max_width: int = 1280,
    notes: Optional[str] = None,
) -> None:
    from ..core.pipeline import VideoPipeline

    meta = store.read_meta(session_id) or {}
    sport = meta["sport"]
    d = store.dir_for(session_id)

    def on_progress(done: int, total: int) -> None:
        frac = (done / total) if total else 0.0
        store.update_meta(session_id, status="processing", progress=round(min(0.95, frac * 0.95), 3), frames_done=done)

    try:
        store.update_meta(session_id, status="processing", progress=0.0)
        config = load_sport_config(sport)
        pipeline = VideoPipeline(sport=sport, config=config, backend_override=backend, max_width=max_width)
        summary = pipeline.run(input_path=input_path, output_path=d / "annotated.mp4", progress_cb=on_progress)
        store.update_meta(session_id, status="reporting", progress=0.95, processed_frames=summary.get("processed_frames"))
        finalize_session(store, session_id, notes=notes)
        store.update_meta(session_id, status="done", progress=1.0)
    except Exception as exc:
        store.update_meta(
            session_id,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc()[-4000:],
        )


def start_upload_job(store: SessionStore, session_id: str, input_path: Path, **kwargs: Any) -> threading.Thread:
    t = threading.Thread(
        target=run_upload_job,
        args=(store, session_id, input_path),
        kwargs=kwargs,
        daemon=True,
        name=f"upload-{session_id}",
    )
    t.start()
    return t
