from pathlib import Path

import pytest

from ssvqa.stream import FutureFrameError, StreamingVideo


def test_future_frame_is_refused(tmp_path):
    s = StreamingVideo(Path("missing.mkv"))
    s.advance(10_000)
    with pytest.raises(FutureFrameError):
        s.frame(10_001, tmp_path / "x.jpg")


def test_cutoff_never_moves_back():
    s = StreamingVideo(Path("missing.mkv"))
    s.advance(50_000)
    s.advance(20_000)
    assert s.cutoff_ms == 50_000


def test_window_is_clipped_at_cutoff(tmp_path, monkeypatch):
    s = StreamingVideo(Path("missing.mkv"))
    s.advance(30_000)
    seen = []
    monkeypatch.setattr(s, "frame", lambda t, out: seen.append(t) or out)
    s.window(29_000, before_s=4, after_s=4, n=5, cache_dir=tmp_path)
    assert max(seen) <= 30_000 and min(seen) == 25_000
