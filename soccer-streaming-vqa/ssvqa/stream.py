"""Frame access that enforces the challenge's streaming rule.

At question time t a method may only use video up to and including t. Every frame
request in this project goes through `StreamingVideo`, which refuses timestamps after
the current cutoff. This makes the temporal rule a property of the code rather than
a promise in the technical report. Audio is never decoded.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


class FutureFrameError(RuntimeError):
    """Raised when code asks for a frame after the current question time."""


@dataclass
class StreamingVideo:
    path: Path
    cutoff_ms: int = 0
    frame_width: int = 640   # downscale for VLM input; 720p source

    def advance(self, t_ms: int) -> None:
        """Move the cutoff forward to the next question time. It never moves back."""
        self.cutoff_ms = max(self.cutoff_ms, int(t_ms))

    def frame(self, t_ms: int, out: Path) -> Path:
        """Decode one frame at t_ms (video time inside this half) to a JPEG file."""
        if t_ms > self.cutoff_ms:
            raise FutureFrameError(f"frame at {t_ms} ms requested but cutoff is {self.cutoff_ms} ms")
        if t_ms < 0:
            t_ms = 0
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            cmd = [
                "ffmpeg", "-loglevel", "error", "-y",
                "-ss", f"{t_ms / 1000:.3f}", "-i", str(self.path),
                "-an",                       # never touch the audio stream
                "-frames:v", "1",
                "-vf", f"scale={self.frame_width}:-2",
                "-q:v", "3", str(out),
            ]
            subprocess.run(cmd, check=True)
        return out

    def window(self, center_ms: int, before_s: float, after_s: float, n: int,
               cache_dir: Path) -> list[Path]:
        """n evenly spaced frames from center-before to center+after, clipped at the cutoff."""
        start = max(0, center_ms - int(before_s * 1000))
        end = min(self.cutoff_ms, center_ms + int(after_s * 1000))
        if end < start:
            start = end
        if n <= 1:
            times = [end]
        else:
            step = (end - start) / (n - 1)
            times = [int(start + i * step) for i in range(n)]
        stem = self.path.parent.name + "_" + self.path.stem
        return [self.frame(t, cache_dir / stem / f"{t:09d}.jpg") for t in times]
