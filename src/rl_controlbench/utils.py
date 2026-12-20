"""Small shared helpers for deterministic seeding and JSON serialization."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def spawn_seeds(seed: int, n: int) -> list[int]:
    """Derive ``n`` independent uint32 seeds deterministically from ``seed``."""
    if n < 1:
        raise ValueError("n must be positive")
    normalized = int(seed) % (2**63)
    children = np.random.SeedSequence(normalized).spawn(n)
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in children]


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def dumps_json(value: Any, *, indent: int | None = 2) -> str:
    return json.dumps(value, ensure_ascii=False, indent=indent, default=json_default)


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target
