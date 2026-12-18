"""Sport config loading shared by the CLI and the web app."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_sport_config(sport: str, custom_config: Optional[str] = None) -> Dict[str, Any]:
    """Load configs/<sport>.yaml, falling back to configs/templates/<sport>.yaml."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required. Run: pip install -r requirements.txt") from exc

    if custom_config:
        cfg_path = Path(custom_config)
    else:
        primary = PROJECT_ROOT / "configs" / f"{sport}.yaml"
        template = PROJECT_ROOT / "configs" / "templates" / f"{sport}.yaml"
        cfg_path = primary if primary.exists() else template

    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found for sport '{sport}': {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
