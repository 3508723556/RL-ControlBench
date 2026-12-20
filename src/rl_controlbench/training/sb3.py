"""Optional Stable-Baselines3 training for PPO, SAC, TD3 and DDPG."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from ..controllers.sb3_adapter import SB3_ALGORITHMS
from ..envs import make_env

DEFAULT_ALGO_KWARGS: dict[str, dict[str, Any]] = {
    "ppo": {
        "n_steps": 512,
        "batch_size": 64,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "learning_rate": 3e-4,
        "ent_coef": 0.0,
        "policy_kwargs": {"net_arch": [64, 64]},
    },
    "sac": {
        "buffer_size": 50_000,
        "learning_starts": 200,
        "batch_size": 64,
        "gamma": 0.99,
        "tau": 0.005,
        "train_freq": 1,
        "gradient_steps": 1,
        "policy_kwargs": {"net_arch": [64, 64]},
    },
    "td3": {
        "buffer_size": 50_000,
        "learning_starts": 200,
        "batch_size": 64,
        "gamma": 0.99,
        "tau": 0.005,
        "train_freq": 1,
        "gradient_steps": 1,
        "policy_kwargs": {"net_arch": [64, 64]},
    },
    "ddpg": {
        "buffer_size": 50_000,
        "learning_starts": 200,
        "batch_size": 64,
        "gamma": 0.99,
        "tau": 0.005,
        "train_freq": 1,
        "gradient_steps": 1,
        "policy_kwargs": {"net_arch": [64, 64]},
    },
}


def _merge_kwargs(algo: str, overrides: dict[str, Any] | None) -> dict[str, Any]:
    merged = copy.deepcopy(DEFAULT_ALGO_KWARGS[algo])
    for key, value in (overrides or {}).items():
        if key == "policy_kwargs" and isinstance(value, dict):
            merged.setdefault("policy_kwargs", {}).update(value)
        else:
            merged[key] = value
    return merged


def train_sb3(
    algo: str,
    *,
    env_id: str = "double_integrator",
    timesteps: int = 20_000,
    seed: int = 0,
    out_path: str | Path | None = None,
    env_kwargs: dict[str, Any] | None = None,
    algo_kwargs: dict[str, Any] | None = None,
    device: str = "auto",
    verbose: int = 0,
) -> Path:
    key = str(algo).lower()
    if key not in SB3_ALGORITHMS:
        raise ValueError(f"Unsupported SB3 algorithm {algo!r}; choose from {SB3_ALGORITHMS}")
    if timesteps < 1:
        raise ValueError("timesteps must be positive")
    try:
        import stable_baselines3 as sb3
    except ImportError as exc:
        raise ImportError(
            "Stable-Baselines3 is not installed. Install extras with: pip install -e '.[rl]'"
        ) from exc
    env = make_env(env_id, **(env_kwargs or {}))
    kwargs = _merge_kwargs(key, algo_kwargs)
    model_cls = getattr(sb3, key.upper())
    model = model_cls("MlpPolicy", env, seed=int(seed), device=device, verbose=verbose, **kwargs)
    model.learn(total_timesteps=int(timesteps), progress_bar=False)
    destination = Path(out_path or f"models/{key}_{env_id}.zip")
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(destination))
    return destination
