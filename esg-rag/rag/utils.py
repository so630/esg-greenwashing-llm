"""General-purpose filesystem, serialization, configuration, and logging helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML mapping from disk."""
    with Path(path).open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def resolve_path(config_path: str | Path, configured_path: str) -> Path:
    """Resolve a configured path relative to the configuration file."""
    path = Path(configured_path)
    return path.resolve() if path.is_absolute() else (Path(config_path).parent / path).resolve()


def ensure_directory(path: str | Path) -> Path:
    """Create a directory and return its resolved path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory.resolve()


def read_json(path: str | Path) -> Any:
    """Read JSON data from disk."""
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: str | Path, data: Any) -> None:
    """Write human-readable UTF-8 JSON, creating parent directories as needed."""
    output_path = Path(path)
    ensure_directory(output_path.parent)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def configure_logging(level: str = "INFO") -> None:
    """Configure concise process-wide logging for command-line entry points."""
    logging.basicConfig(level=getattr(logging, level.upper()), format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
