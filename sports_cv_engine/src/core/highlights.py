"""Automatic highlight reel generator: selects top-speed shots & goals and renders slow-motion clips with contact freeze frames."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Priority multipliers so scoring events (goals, baskets, wickets) rank above routine shots
EVENT_PRIORITY_BONUS: Dict[str, float] = {
    "goal": 1000.0,
    "make": 1000.0,
    "basket": 1000.0,
    "wicket": 1000.0,
    "smash": 150.0,
    "forehand": 50.0,
    "backhand": 50.0,
    "kick_contact": 40.0,
}


@dataclass
class HighlightClip:
    """Selected highlight window around a high-value athletic event."""

    rank: int
    event_id: int
    event_type: str
    frame_idx: int
    timestamp_s: float
    speed_kmh: float
    start_frame: int
    end_frame: int
    form_score: Optional[float] = None
    form_grade: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "event_id": self.event_id,
            "event_type": self.event_type,
            "frame_idx": self.frame_idx,
            "timestamp_s": round(self.timestamp_s, 3),
            "speed_kmh": round(self.speed_kmh, 1),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "form_score": self.form_score,
            "form_grade": self.form_grade,
        }


def _score_event(ev: Dict[str, Any]) -> float:
    ev_type = str(ev.get("event_type", "")).lower()
    speed = float(ev.get("speed_kmh", 0.0) or 0.0)
    bonus = EVENT_PRIORITY_BONUS.get(ev_type, 0.0)
    return bonus + speed


def select_highlights(
    events: List[Dict[str, Any]],
    fps: float,
    total_frames: int,
    top_k: int = 3,
    pre_seconds: float = 1.2,
    post_seconds: float = 1.5,
    min_gap_seconds: float = 2.0,
    chronological: bool = True,
) -> List[HighlightClip]:
    """Select the top-K non-overlapping highlights (prioritizing goals/makes, then peak shot speed)."""
    if not events or top_k <= 0:
        return []

    ranked = sorted(events, key=_score_event, reverse=True)
    min_gap_frames = int(round(min_gap_seconds * max(1.0, fps)))
    pre_frames = int(round(pre_seconds * max(1.0, fps)))
    post_frames = int(round(post_seconds * max(1.0, fps)))

    chosen: List[Tuple[int, Dict[str, Any]]] = []
    for ev in ranked:
        f_idx = int(ev.get("frame_idx", 0))
        if any(abs(f_idx - int(prev.get("frame_idx", 0))) < min_gap_frames for _, prev in chosen):
            continue
        chosen.append((len(chosen) + 1, ev))
        if len(chosen) >= top_k:
            break

    if chronological:
        chosen.sort(key=lambda pair: int(pair[1].get("frame_idx", 0)))

    clips: List[HighlightClip] = []
    max_frame = max(0, total_frames - 1)
    for rank, ev in chosen:
        f_idx = max(0, min(max_frame, int(ev.get("frame_idx", 0))))
        start_f = max(0, f_idx - pre_frames)
        end_f = min(max_frame, f_idx + post_frames)

        meta = ev.get("metadata") or {}
        bio = meta.get("biomechanics") if isinstance(meta, dict) else None
        form_score = bio.get("form_score") if isinstance(bio, dict) else None
        form_grade = bio.get("grade") if isinstance(bio, dict) else None

        clips.append(
            HighlightClip(
                rank=rank,
                event_id=int(ev.get("event_id", rank)),
                event_type=str(ev.get("event_type", "highlight")),
                frame_idx=f_idx,
                timestamp_s=float(ev.get("timestamp_s", f_idx / max(1.0, fps))),
                speed_kmh=float(ev.get("speed_kmh", 0.0) or 0.0),
                start_frame=start_f,
                end_frame=end_f,
                form_score=float(form_score) if form_score is not None else None,
                form_grade=str(form_grade) if form_grade is not None else None,
            )
        )
    return clips


def _draw_highlight_banner(frame: np.ndarray, clip: HighlightClip, is_freeze: bool = False) -> np.ndarray:
    import cv2

    out = frame.copy()
    h, w = out.shape[:2]
    bar_h = 44

    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (24, 24, 24), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

    font = cv2.FONT_HERSHEY_SIMPLEX
    ev_label = clip.event_type.replace("_", " ").upper()
    parts = [f"HIGHLIGHT #{clip.rank}", ev_label]
    if clip.speed_kmh > 0:
        parts.append(f"{int(round(clip.speed_kmh))} KM/H")
    if clip.form_score is not None:
        grade_part = f" ({clip.form_grade})" if clip.form_grade else ""
        parts.append(f"FORM {int(round(clip.form_score))}/100{grade_part}")

    banner_text = "  |  ".join(parts)
    cv2.putText(out, banner_text, (14, 28), font, 0.56, (245, 245, 245), 2, cv2.LINE_AA)

    if is_freeze:
        tag = "IMPACT FREEZE"
        cv2.putText(out, tag, (max(14, w - 165), 28), font, 0.52, (40, 210, 255), 2, cv2.LINE_AA)

    return out


def generate_highlight_reel(
    video_path: str | Path,
    telemetry_json_path: str | Path,
    output_path: str | Path,
    top_k: int = 3,
    pre_seconds: float = 1.2,
    post_seconds: float = 1.5,
    slowmo_factor: float = 0.5,
    freeze_seconds: float = 0.6,
    min_gap_seconds: float = 2.0,
    chronological: bool = True,
) -> Dict[str, Any]:
    """Build a slow-motion highlight reel MP4 from an annotated video and its exported JSON events."""
    import cv2

    vid_path = Path(video_path)
    json_path = Path(telemetry_json_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not vid_path.exists():
        raise FileNotFoundError(f"Video file not found: {vid_path}")
    if not json_path.exists():
        raise FileNotFoundError(f"Telemetry JSON file not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    events = payload.get("events", [])

    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {vid_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    clips = select_highlights(
        events=events,
        fps=fps,
        total_frames=total_frames,
        top_k=top_k,
        pre_seconds=pre_seconds,
        post_seconds=post_seconds,
        min_gap_seconds=min_gap_seconds,
        chronological=chronological,
    )
    if not clips:
        cap.release()
        raise ValueError(f"No highlightable events found in {json_path}")

    repeat_count = max(1, int(round(1.0 / max(0.1, min(1.0, slowmo_factor)))))
    freeze_frames = max(0, int(round(freeze_seconds * fps)))
    fade_frames = max(1, int(round(0.25 * fps)))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    written_frames = 0

    try:
        for clip_idx, clip in enumerate(clips):
            cap.set(cv2.CAP_PROP_POS_FRAMES, clip.start_frame)
            last_banner_frame: Optional[np.ndarray] = None

            for f_num in range(clip.start_frame, clip.end_frame + 1):
                ok, frame = cap.read()
                if not ok:
                    break

                is_contact = f_num == clip.frame_idx
                annotated = _draw_highlight_banner(frame, clip, is_freeze=False)
                last_banner_frame = annotated

                for _ in range(repeat_count):
                    writer.write(annotated)
                    written_frames += 1

                if is_contact and freeze_frames > 0:
                    frozen = _draw_highlight_banner(frame, clip, is_freeze=True)
                    for _ in range(freeze_frames):
                        writer.write(frozen)
                        written_frames += 1

            # Brief dark fade transition between clips
            if clip_idx < len(clips) - 1 and last_banner_frame is not None:
                for step in range(1, fade_frames + 1):
                    alpha = max(0.0, 1.0 - (step / fade_frames))
                    faded = (last_banner_frame.astype(np.float32) * alpha).astype(np.uint8)
                    writer.write(faded)
                    written_frames += 1
    finally:
        cap.release()
        writer.release()

    manifest = {
        "source_video": str(vid_path),
        "telemetry_json": str(json_path),
        "highlight_video": str(out_path),
        "fps": round(fps, 2),
        "slowmo_factor": slowmo_factor,
        "freeze_seconds": freeze_seconds,
        "total_output_frames": written_frames,
        "duration_seconds": round(written_frames / max(1.0, fps), 2),
        "clips": [c.to_dict() for c in clips],
    }

    manifest_path = out_path.with_name(f"{out_path.stem}_manifest.json")
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    manifest["manifest_json"] = str(manifest_path)
    return manifest
