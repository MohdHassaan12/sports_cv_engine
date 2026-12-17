"""FastAPI server for the local sports feedback web app.

Start it with ``python serve.py`` and open http://127.0.0.1:8000 .
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..core.base_sport import SportRegistry
from .. import sports as _sports  # noqa: F401  (registers sport plugins)
from .processing import start_upload_job
from .store import SERVABLE_FILES, SessionStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
SESSION_TYPES = {"practice", "match", "drill"}
BACKENDS = {"auto", "roboflow", "rfdetr", "mock"}


class LiveStartRequest(BaseModel):
    sport: str
    source: str = "0"
    player: str = "default_player"
    session_type: str = "practice"
    title: str = ""
    backend: str = "auto"
    resolution: Optional[str] = None
    downscale: Optional[int] = 640


class LiveStopRequest(BaseModel):
    notes: Optional[str] = None


def _check_sport(sport: str) -> str:
    sport = sport.lower().strip()
    if sport not in SportRegistry.list_sports():
        raise HTTPException(400, f"Unknown sport '{sport}'")
    return sport


def _check_choice(value: str, allowed: set, name: str) -> str:
    value = value.lower().strip()
    if value not in allowed:
        raise HTTPException(400, f"{name} must be one of {sorted(allowed)}")
    return value


def _parse_source(source: str):
    aliases = {"webcam": 0, "iphone": 1}
    s = source.strip().lower()
    if s in aliases:
        return aliases[s]
    if s.isdigit():
        return int(s)
    raise HTTPException(400, "source must be a camera index such as 0 (webcam) or 1 (iPhone)")


def create_app(data_dir: str | Path = "data", allow_file_source: bool = False) -> FastAPI:
    """Build the app. allow_file_source lets tests replay a video file as the 'camera'."""
    store = SessionStore(Path(data_dir) / "sessions")
    app = FastAPI(title="Sports CV feedback")
    live_lock = threading.Lock()
    state: Dict[str, Any] = {"live": None}

    # ------------------------------------------------------------------ meta
    @app.get("/api/sports")
    def list_sports():
        return {"sports": SportRegistry.list_sports()}

    @app.get("/api/cameras")
    def list_cameras():
        from ..core.live_pipeline import list_available_cameras

        live = state["live"]
        if live is not None and live.state in ("starting", "calibrating", "live"):
            raise HTTPException(409, "Stop the live session before scanning cameras")
        return {"cameras": list_available_cameras()}

    # ------------------------------------------------------------------ uploads
    @app.post("/api/uploads")
    def upload_video(
        file: UploadFile = File(...),
        sport: str = Form(...),
        player: str = Form("default_player"),
        session_type: str = Form("practice"),
        title: str = Form(""),
        backend: str = Form("auto"),
        notes: str = Form(""),
    ):
        sport = _check_sport(sport)
        session_type = _check_choice(session_type, SESSION_TYPES, "session_type")
        backend = _check_choice(backend, BACKENDS, "backend")
        ext = Path(file.filename or "").suffix.lower() or ".mp4"
        if ext not in ALLOWED_VIDEO_EXT:
            raise HTTPException(400, f"Unsupported file type {ext}. Use one of {sorted(ALLOWED_VIDEO_EXT)}")

        meta = store.new_session("upload", sport, player.strip() or "default_player", session_type, title.strip())
        dest = store.dir_for(meta["id"]) / f"input{ext}"
        with dest.open("wb") as out:
            shutil.copyfileobj(file.file, out, length=1024 * 1024)
        store.update_meta(meta["id"], original_filename=Path(file.filename or "").name, backend=backend)
        start_upload_job(
            store, meta["id"], dest,
            backend=None if backend == "auto" else backend,
            notes=notes or None,
        )
        return store.read_meta(meta["id"])

    # ------------------------------------------------------------------ library
    @app.get("/api/sessions")
    def sessions():
        return {"sessions": store.list_sessions()}

    @app.get("/api/sessions/{session_id}")
    def session_detail(session_id: str):
        try:
            detail = store.load_detail(session_id)
        except ValueError:
            raise HTTPException(404, "Not found")
        if detail is None:
            raise HTTPException(404, "Not found")
        return detail

    @app.get("/api/sessions/{session_id}/files/{name}")
    def session_file(session_id: str, name: str):
        try:
            path = store.file_path(session_id, name)
        except ValueError:
            path = None
        if path is None:
            raise HTTPException(404, "Not found")
        return FileResponse(path, media_type=SERVABLE_FILES[name], filename=name)

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str):
        live = state["live"]
        if live is not None and live.session_id == session_id and live.state in ("starting", "calibrating", "live"):
            raise HTTPException(409, "Stop the live session first")
        try:
            d = store.dir_for(session_id)
        except ValueError:
            raise HTTPException(404, "Not found")
        if not d.exists():
            raise HTTPException(404, "Not found")
        meta = store.read_meta(session_id) or {}
        if meta.get("status") in ("queued", "processing", "reporting", "encoding"):
            raise HTTPException(409, "Session is still processing")
        shutil.rmtree(d)
        return {"deleted": session_id}

    # ------------------------------------------------------------------ live
    @app.post("/api/live/start")
    def live_start(req: LiveStartRequest):
        from .live_session import LiveSession

        sport = _check_sport(req.sport)
        session_type = _check_choice(req.session_type, SESSION_TYPES, "session_type")
        backend = _check_choice(req.backend, BACKENDS, "backend")
        if allow_file_source and Path(req.source).is_file():
            source: Any = str(req.source)
        else:
            source = _parse_source(req.source)
        resolution = None
        if req.resolution:
            try:
                w, h = req.resolution.lower().split("x")
                resolution = (int(w), int(h))
            except ValueError:
                raise HTTPException(400, "resolution must look like 1920x1080")

        with live_lock:
            cur = state["live"]
            if cur is not None and cur.state in ("starting", "calibrating", "live"):
                raise HTTPException(409, "A live session is already running")
            meta = store.new_session("live", sport, req.player.strip() or "default_player", session_type, req.title.strip())
            store.update_meta(meta["id"], camera_source=str(req.source), backend=backend)
            live = LiveSession(
                store, meta["id"], source,
                backend=None if backend == "auto" else backend,
                resolution=resolution,
                inference_downscale=req.downscale,
            )
            live.start()
            state["live"] = live
        return live.status()

    @app.get("/api/live/status")
    def live_status():
        live = state["live"]
        if live is None:
            return {"state": "idle"}
        return live.status()

    @app.post("/api/live/reset")
    def live_reset():
        live = state["live"]
        if live is None:
            raise HTTPException(409, "No live session")
        live.reset_stats()
        return live.status()

    @app.post("/api/live/stop")
    def live_stop(req: LiveStopRequest = LiveStopRequest()):
        with live_lock:
            live = state["live"]
            if live is None:
                raise HTTPException(409, "No live session")
            meta = live.stop(notes=req.notes)
            state["live"] = None
        return meta

    @app.get("/api/live/stream")
    def live_stream():
        live = state["live"]
        if live is None:
            raise HTTPException(409, "No live session")
        return StreamingResponse(live.mjpeg_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    # ------------------------------------------------------------------ UI
    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.state.store = store
    app.state.live = state
    return app
