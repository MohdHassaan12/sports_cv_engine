"""Sport-specific analyzer plugins registered with SportRegistry."""

from . import badminton, basketball, cricket, soccer, tennis

# Keep upcoming.py importable but its generic stubs are superseded by the
# full implementations in basketball.py, cricket.py, and badminton.py which
# re-register the same sport keys and therefore take precedence.

__all__ = ["tennis", "soccer", "basketball", "cricket", "badminton"]
