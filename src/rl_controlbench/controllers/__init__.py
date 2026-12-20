"""Policy construction and controller exports."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .base import CallablePolicy, Policy
from .lqr import LQRController
from .mlp import MLPPolicy
from .pid import PIDController
from .sb3_adapter import SB3_ALGORITHMS, SB3Policy, load_sb3_policy

CLASSICAL_ALGORITHMS = ("pid", "lqr")
ALL_ALGORITHMS = ("pid", "lqr", "ppo", "sac", "td3", "ddpg", "cem", "world_model", "world_model_mpc")
__all__ = [
    "ALL_ALGORITHMS",
    "CLASSICAL_ALGORITHMS",
    "SB3_ALGORITHMS",
    "CallablePolicy",
    "LQRController",
    "MLPPolicy",
    "PIDController",
    "Policy",
    "SB3Policy",
    "make_policy",
    "load_sb3_policy",
]


def _unpack(spec: str | Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    if isinstance(spec, str):
        return spec.lower(), {}
    if not isinstance(spec, Mapping) or "name" not in spec:
        raise ValueError("policy spec must be a string or a mapping with a 'name'")
    params = spec.get("params") or {}
    extra = {k: v for k, v in spec.items() if k not in {"name", "params", "envs"}}
    if not isinstance(params, Mapping):
        raise ValueError("policy params must be a mapping")
    return str(spec["name"]).lower(), {**params, **extra}


def make_policy(spec: str | Mapping[str, Any], env: Any) -> Policy:
    """Create a policy for ``env`` from a config spec."""
    name, params = _unpack(spec)
    if name == "pid":
        clean = {k: v for k, v in params.items() if k != "label"}
        merged = {**env.default_pid_params(), **clean}
        merged.setdefault("dt", env.dt)
        return PIDController(**merged)
    if name == "lqr":
        clean = {k: v for k, v in params.items() if k != "label"}
        a_matrix, b_matrix = env.linearize()
        defaults = env.default_lqr_weights()
        merged = {
            "a_matrix": a_matrix,
            "b_matrix": b_matrix,
            "q": clean.get("q", defaults["q"]),
            "r": clean.get("r", defaults["r"]),
            "u_eq": env.equilibrium_control(),
        }
        merged.update({k: v for k, v in clean.items() if k not in {"q", "r"}})
        return LQRController(**merged)
    if name in ("cem", "mlp"):
        path = params.get("weights_path") or params.get("model_path")
        if not path:
            raise ValueError("CEM/MLP policy requires 'weights_path'")
        return MLPPolicy.from_file(path, name=str(params.get("label", name)))
    if name in ("world_model", "world_model_policy"):
        path = params.get("model_path")
        if not path:
            raise ValueError("world_model policy requires 'model_path'")
        from ..embodied.world_model_policy import WorldModelPolicy

        return WorldModelPolicy(
            path, device=str(params.get("device", "auto")),
            name=str(params.get("label", name)),
        )
    if name in ("world_model_mpc", "wm_mpc"):
        path = params.get("model_path")
        if not path:
            raise ValueError("world_model_mpc policy requires 'model_path'")
        from ..embodied.world_model import WorldModelMPCPolicy

        kwargs = {
            k: v for k, v in params.items()
            if k not in {"model_path", "label", "device"}
        }
        if "state_weights" in kwargs and isinstance(kwargs["state_weights"], list):
            kwargs["state_weights"] = tuple(kwargs["state_weights"])
        return WorldModelMPCPolicy(
            path, device=str(params.get("device", "auto")),
            name=str(params.get("label", name)), **kwargs,
        )
    if name in SB3_ALGORITHMS:
        path = params.get("model_path")
        if not path:
            raise ValueError(f"Policy {name!r} requires 'model_path'")
        return load_sb3_policy(
            name, path, name=str(params.get("label", name)),
            device=str(params.get("device", "auto")),
        )
    raise ValueError(f"Unknown policy {name!r}; available: {ALL_ALGORITHMS}")
