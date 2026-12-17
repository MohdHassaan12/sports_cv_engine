"""On-disk session library shared by uploaded videos and live camera sessions.

Layout (one folder per session)::

    data/sessions/<session_id>/
        meta.json               id, kind (upload|live), sport, player, status, progress, ...
        input.<ext> | raw.mp4   the original footage (upload) or raw camera recording (live)
        annotated.mp4           video with the sport HUD drawn on it
        annotated.json          {"summary": ..., "events": [...]}
        annotated_events.csv    one row per stroke / shot / delivery
        annotated_frames.json   per-frame telemetry
        coaching_report.md/json coach + player feedback
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

SESSION_ID_RE = re.compile(r"^[a-z0-9_-]{6,64}$")

# Only these files can be downloaded through the API (prevents path traversal).
SERVABLE_FILES = {
    "annotated.mp4": "video/mp4",
    "annotated_web.mp4": "video/mp4",
    "raw.mp4": "video/mp4",
    "annotated.json": "application/json",
    "annotated_events.csv": "text/csv",
    "annotated_frames.json": "application/json",
    "coaching_report.md": "text/markdown",
    "coaching_report.json": "application/json",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SessionStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def new_session(self, kind: str, sport: str, player: str, session_type: str, title: str = "") -> Dict[str, Any]:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        session_id = f"{stamp}-{uuid.uuid4().hex[:6]}"
        meta = {
            "id": session_id,
            "kind": kind,
            "sport": sport,
            "player": player,
            "session_type": session_type,
            "title": title or f"{sport.title()} {session_type}",
            "created_at": _now(),
            "status": "queued",
            "progress": 0.0,
            "error": None,
        }
        self.dir_for(session_id).mkdir(parents=True, exist_ok=False)
        self.write_meta(session_id, meta)
        return meta

    def dir_for(self, session_id: str) -> Path:
        if not SESSION_ID_RE.match(session_id):
            raise ValueError("invalid session id")
        return self.root / session_id

    def meta_path(self, session_id: str) -> Path:
        return self.dir_for(session_id) / "meta.json"

    def read_meta(self, session_id: str) -> Optional[Dict[str, Any]]:
        path = self.meta_path(session_id)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def write_meta(self, session_id: str, meta: Dict[str, Any]) -> None:
        path = self.meta_path(session_id)
        tmp = path.with_suffix(".tmp")
        with self._lock:
            tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            tmp.replace(path)

    def update_meta(self, session_id: str, **changes: Any) -> Dict[str, Any]:
        meta = self.read_meta(session_id) or {}
        meta.update(changes)
        meta["updated_at"] = _now()
        self.write_meta(session_id, meta)
        return meta

    def list_sessions(self) -> List[Dict[str, Any]]:
        out = []
        for d in self.root.iterdir():
            if d.is_dir() and SESSION_ID_RE.match(d.name):
                meta = self.read_meta(d.name)
                if meta:
                    out.append(meta)
        out.sort(key=lambda m: m.get("created_at", ""), reverse=True)
        return out

    def load_detail(self, session_id: str) -> Optional[Dict[str, Any]]:
        meta = self.read_meta(session_id)
        if meta is None:
            return None
        d = self.dir_for(session_id)
        detail: Dict[str, Any] = {"meta": meta, "summary": None, "events": [], "coaching": None, "files": []}
        telem = d / "annotated.json"
        if telem.exists():
            payload = json.loads(telem.read_text(encoding="utf-8"))
            detail["summary"] = payload.get("summary")
            detail["events"] = payload.get("events", [])
        coaching = d / "coaching_report.json"
        if coaching.exists():
            detail["coaching"] = json.loads(coaching.read_text(encoding="utf-8"))
        detail["files"] = [name for name in SERVABLE_FILES if (d / name).exists()]
        return detail

    def file_path(self, session_id: str, name: str) -> Optional[Path]:
        if name not in SERVABLE_FILES:
            return None
        path = self.dir_for(session_id) / name
        return path if path.exists() else None
