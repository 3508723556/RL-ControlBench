"""Optional Stable-Baselines3 policy adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .base import Policy

SB3_ALGORITHMS = ("ppo", "sac", "td3", "ddpg")


class SB3Policy(Policy):
    def __init__(self, model: Any, *, name: str = "sb3") -> None:
        self.model = model
        self.name = name

    def act(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        action, _ = self.model.predict(obs, deterministic=True)
        result = np.asarray(action, dtype=float).reshape(-1)
        if result.shape != (1,) or not np.all(np.isfinite(result)):
            raise ValueError("SB3 model must return one finite scalar action")
        return result


def load_sb3_policy(
    algo: str, path: str | Path, *, name: str | None = None, device: str = "auto"
) -> SB3Policy:
    key = algo.lower()
    if key not in SB3_ALGORITHMS:
        raise ValueError(f"Unsupported SB3 algorithm {algo!r}; choose from {SB3_ALGORITHMS}")
    try:
        import stable_baselines3 as sb3
    except ImportError as exc:
        raise ImportError(
            "Stable-Baselines3 is not installed. Install extras with: "
            "pip install -e '.[rl]'"
        ) from exc
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"SB3 model not found: {model_path}. Train one with: rlcb train-sb3 --algo {key} ..."
        )
    model_cls = getattr(sb3, key.upper())
    model = model_cls.load(str(model_path), device=device)
    return SB3Policy(model, name=name or key)
