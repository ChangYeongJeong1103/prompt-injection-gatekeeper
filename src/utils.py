"""Utilities: config loading, timing, basic validation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config file into a dict."""

    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class Timer:
    """Simple context-manager timer for latency measurement."""

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.end = time.perf_counter()
        self.elapsed_ms = (self.end - self.start) * 1000.0


def validate_source(source: str, allowed_sources: list[str]) -> None:
    """Validate `source` to keep IO contract strict and debuggable."""

    if source not in allowed_sources:
        raise ValueError(f"Invalid source='{source}'. Must be one of {allowed_sources}.")
