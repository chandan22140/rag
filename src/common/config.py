from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path or os.getenv("DOMAIN_RAG_CONFIG", "configs/finance.yaml"))
    text = config_path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ValueError("Non-JSON YAML requires the optional PyYAML package") from exc
        value = yaml.safe_load(text)
        if not isinstance(value, dict):
            raise ValueError(f"Configuration {config_path} must contain an object")
        return value


def ensure_parent(path: str | Path) -> Path:
    result = Path(path)
    result.parent.mkdir(parents=True, exist_ok=True)
    return result

