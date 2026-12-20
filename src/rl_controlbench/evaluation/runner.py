"""Experiment runner with deterministic, policy-common random numbers."""
from __future__ import annotations

import hashlib
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import __version__
from ..controllers import make_policy
from ..envs import make_env
from ..robustness import RobustControlEnv
from ..utils import dumps_json, utc_now
from .aggregation import summarize_episodes
from .config import ExperimentConfig
from .evaluator import run_episode


@dataclass
class RunResult:
    run_dir: Path
    episodes: pd.DataFrame
    summary: pd.DataFrame
    manifest: dict[str, Any]


def _episode_seed(seed: int, env_idx: int, cond_idx: int) -> int:
    sequence = np.random.SeedSequence([int(seed), int(env_idx), int(cond_idx)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _policy_label(spec: dict[str, Any]) -> str:
    return str(spec.get("label") or spec["name"])


def _safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(text))


def run_experiment(
    config: ExperimentConfig,
    out_dir: str | Path,
    *,
    make_artifacts: bool = True,
    overwrite: bool = False,
    max_episodes: int | None = None,
) -> RunResult:
    run_dir = Path(out_dir)
    if run_dir.exists() and any(run_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory {run_dir} is not empty; pass --overwrite or choose a new directory"
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[int, Any, int, dict[str, Any]]] = []
    for env_idx, env_spec in enumerate(config.environments):
        for p_idx, policy_spec in enumerate(config.policies):
            allowed = policy_spec.get("envs")
            if allowed is not None and env_spec.name not in allowed:
                continue
            pairs.append((env_idx, env_spec, p_idx, policy_spec))
    if not pairs:
        raise ValueError("No environment/policy pairs apply to this configuration")
    total_episodes = len(pairs) * len(config.conditions) * len(config.seeds)
    if max_episodes is not None and total_episodes > max_episodes:
        raise ValueError(f"Planned {total_episodes} episodes exceeds limit {max_episodes}")

    rows: list[dict[str, Any]] = []
    trajectories: dict[str, dict[str, np.ndarray]] = {}
    save_trajectories = bool(config.output.get("save_trajectories", True))
    for env_idx, env_spec, p_idx, policy_spec in pairs:
        policy_label = _policy_label(policy_spec)
        probe = make_env(env_spec.name, **env_spec.kwargs)
        for cond in config.conditions:
            if cond.delay_steps > probe.n_steps:
                raise ValueError(
                    f"Condition {cond.name!r} delay {cond.delay_steps} exceeds "
                    f"{env_spec.name} horizon of {probe.n_steps} steps"
                )
        for cond_idx, cond in enumerate(config.conditions):
            factor, factor_value = config.sweep_meta.get(cond.name, ("", None))
            for replicate in config.seeds:
                env = make_env(env_spec.name, **env_spec.kwargs)
                wrapper = RobustControlEnv(env, condition=cond)
                policy = make_policy(policy_spec, env)
                ep_seed = _episode_seed(replicate, env_idx, cond_idx)
                base_metadata = {
                    "env": env_spec.name,
                    "policy": policy_label,
                    "condition": cond.name,
                    "sweep_factor": factor,
                    "sweep_value": "" if factor_value is None else factor_value,
                    "seed": int(replicate),
                    "episode_seed": ep_seed,
                    "delay_steps": int(cond.delay_steps),
                    "delay_jitter": int(cond.delay_jitter),
                    "obs_noise_std": float(cond.obs_noise_std),
                    "action_noise_std": float(cond.action_noise_std),
                    "disturbance_kind": cond.disturbance.kind,
                    "disturbance_amplitude": float(cond.disturbance.amplitude),
                }
                record = run_episode(wrapper, policy, ep_seed, metadata=base_metadata)
                traj_key = (
                    f"{env_idx}_{_safe_name(env_spec.name)}__p{p_idx}_{_safe_name(policy_label)}"
                    f"__{_safe_name(cond.name)}__s{replicate}"
                )
                row = {
                    **record.metadata,
                    "perturbation_factors": dumps_json(wrapper.perturbation_factors, indent=None),
                    "applied_parameters": dumps_json(wrapper.applied_parameters, indent=None),
                    "trajectory_key": traj_key,
                    **record.metrics,
                }
                rows.append(row)
                if save_trajectories:
                    trajectories[traj_key] = record.trajectory

    episodes = pd.DataFrame(rows)
    leading = [
        "env", "policy", "condition", "sweep_factor", "sweep_value", "seed", "episode_seed",
        "delay_steps", "delay_jitter", "obs_noise_std", "action_noise_std", "disturbance_kind",
        "disturbance_amplitude", "perturbation_factors", "applied_parameters", "trajectory_key",
    ]
    ordered = [c for c in leading if c in episodes.columns] + [
        c for c in episodes.columns if c not in leading
    ]
    episodes = episodes[ordered]
    summary = summarize_episodes(episodes)

    episodes.to_csv(run_dir / "episodes.csv", index=False, encoding="utf-8")
    summary.to_csv(run_dir / "summary.csv", index=False, encoding="utf-8")
    (run_dir / "config.resolved.json").write_text(
        dumps_json(config.to_dict()), encoding="utf-8"
    )
    if save_trajectories:
        flat = {
            f"{key}::{name}": array
            for key, arrays in trajectories.items()
            for name, array in arrays.items()
        }
        np.savez_compressed(run_dir / "trajectories.npz", **flat)

    manifest: dict[str, Any] = {
        "experiment": config.name,
        "description": config.description,
        "rl_controlbench_version": __version__,
        "created_utc": utc_now(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed_list": list(config.seeds),
        "n_episodes": int(len(episodes)),
        "n_environments": len(config.environments),
        "n_policies": len({r["policy"] for r in rows}),
        "n_conditions": len(config.conditions),
        "config_sha256": hashlib.sha256(
            dumps_json(config.to_dict(), indent=None).encode("utf-8")
        ).hexdigest(),
        "outputs": [],
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(dumps_json(manifest), encoding="utf-8")

    if make_artifacts:
        from .outputs import build_outputs

        manifest = build_outputs(run_dir)
    return RunResult(run_dir=run_dir, episodes=episodes, summary=summary, manifest=manifest)
