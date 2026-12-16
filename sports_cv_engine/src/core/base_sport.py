"""Plugin interface and registry for multi-sport computer vision analyzers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Type

import numpy as np

from .types import FrameContext, ShotEvent


class BaseSportAnalyzer(ABC):
    """Abstract base class implemented by every sport plugin (tennis, soccer, basketball, etc.)."""

    sport_name: str = "base"

    def __init__(self, config: Dict[str, Any], fps: float, width: int, height: int) -> None:
        self.config = config
        self.fps = fps
        self.width = width
        self.height = height
        self.events: List[ShotEvent] = []

    @abstractmethod
    def process_frame(self, frame: np.ndarray, ctx: FrameContext) -> Dict[str, Any]:
        """Update internal sport state for the current frame and return per-frame telemetry."""

    @abstractmethod
    def render_frame(self, frame: np.ndarray, ctx: FrameContext, telemetry: Dict[str, Any]) -> np.ndarray:
        """Draw overlays and compose the analytics HUD for the current frame."""

    @abstractmethod
    def get_summary(self) -> Dict[str, Any]:
        """Return session-level summary metrics exported to JSON/CSV."""


class SportRegistry:
    """Registry mapping sport keys (e.g. 'tennis', 'soccer') to analyzer classes."""

    _analyzers: Dict[str, Type[BaseSportAnalyzer]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Type[BaseSportAnalyzer]], Type[BaseSportAnalyzer]]:
        def decorator(analyzer_cls: Type[BaseSportAnalyzer]) -> Type[BaseSportAnalyzer]:
            cls._analyzers[name.lower()] = analyzer_cls
            analyzer_cls.sport_name = name.lower()
            return analyzer_cls

        return decorator

    @classmethod
    def create(
        cls,
        name: str,
        config: Dict[str, Any],
        fps: float,
        width: int,
        height: int,
    ) -> BaseSportAnalyzer:
        key = name.lower()
        if key not in cls._analyzers:
            available = ", ".join(sorted(cls._analyzers.keys()))
            raise ValueError(f"Unknown sport '{name}'. Available sports: {available}")
        return cls._analyzers[key](config=config, fps=fps, width=width, height=height)

    @classmethod
    def list_sports(cls) -> List[str]:
        return sorted(cls._analyzers.keys())
