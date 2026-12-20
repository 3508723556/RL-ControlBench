"""Built-in control environments and their registry."""
from __future__ import annotations

from typing import Any

from .base import ControlEnv
from .double_integrator import DoubleIntegratorEnv
from .inverted_pendulum import InvertedPendulumEnv
from .mujoco_pendulum import MuJoCoInvertedPendulumEnv
from .spring_damper import SpringDamperEnv

ENV_REGISTRY: dict[str, type[Any]] = {
    DoubleIntegratorEnv.env_id: DoubleIntegratorEnv,
    SpringDamperEnv.env_id: SpringDamperEnv,
    InvertedPendulumEnv.env_id: InvertedPendulumEnv,
    MuJoCoInvertedPendulumEnv.env_id: MuJoCoInvertedPendulumEnv,
}

__all__ = [
    "ControlEnv",
    "DoubleIntegratorEnv",
    "SpringDamperEnv",
    "InvertedPendulumEnv",
    "MuJoCoInvertedPendulumEnv",
    "ENV_REGISTRY",
    "make_env",
]


def make_env(env_id: str, **kwargs: Any) -> Any:
    """Instantiate a built-in environment by its registry id."""
    if env_id not in ENV_REGISTRY:
        raise KeyError(
            f"Unknown environment {env_id!r}; available: {sorted(ENV_REGISTRY)}"
        )
    return ENV_REGISTRY[env_id](**kwargs)
