"""MuJoCo Hopper locomotion support for policy robustness and world-model rollout evaluation.

This module extends RL-ControlBench beyond the 2-D cart-pole world-model demo to a
legged MuJoCo locomotion task (Gymnasium ``Hopper-v5``).  It provides:

* a mass-perturbable Hopper wrapper;
* optional SAC policy training via Stable-Baselines3;
* dynamics-ensemble world-model training from Hopper trajectories;
* multi-step rollout-error evaluation under observation noise, action noise,
  action delay and mass shift;
* policy-level locomotion metrics (survival steps, fall rate, mean forward
  velocity, return, control energy).
"""
from __future__ import annotations

import base64
import html as html_lib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd

from .. import __version__
from ..utils import dumps_json, ensure_dir, utc_now
from .world_model import fit_dynamics_ensemble, load_world_model, resolve_device, save_world_model
from .world_model_eval import (
    WorldModelCondition,
    evaluate_rollouts,
    summarize_world_model_rows,
)


@dataclass(frozen=True)
class HopperCondition:
    name: str
    obs_noise_std: float = 0.0
    action_noise_std: float = 0.0
    action_delay_steps: int = 0
    mass_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.obs_noise_std < 0 or self.action_noise_std < 0:
            raise ValueError("noise stds must be non-negative")
        if self.action_delay_steps < 0:
            raise ValueError("action_delay_steps must be non-negative")
        if self.mass_scale <= 0:
            raise ValueError("mass_scale must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LOCOMOTION_ENV_SPECS: dict[str, dict[str, Any]] = {
    "hopper": {"gym_id": "Hopper-v5", "obs_dim": 11, "action_dim": 3, "label": "Hopper"},
    "walker2d": {"gym_id": "Walker2d-v5", "obs_dim": 17, "action_dim": 6, "label": "Walker2d"},
    "ant": {"gym_id": "Ant-v5", "obs_dim": 105, "action_dim": 8, "label": "Ant"},
    "humanoid": {"gym_id": "Humanoid-v5", "obs_dim": 348, "action_dim": 17, "label": "Humanoid"},
}


def resolve_locomotion_env(env_name: str) -> tuple[str, dict[str, Any]]:
    key = str(env_name).strip().lower()
    if key.endswith("-v5"):
        key = key[:-3]
    if key in LOCOMOTION_ENV_SPECS:
        return key, LOCOMOTION_ENV_SPECS[key]
    raise ValueError(f"Unknown locomotion environment {env_name!r}; choose from {sorted(LOCOMOTION_ENV_SPECS)}")


def default_locomotion_conditions() -> list[HopperCondition]:
    return default_hopper_conditions()


def default_hopper_conditions() -> list[HopperCondition]:
    return [
        HopperCondition("nominal"),
        HopperCondition("obs_noise_0.02", obs_noise_std=0.02),
        HopperCondition("obs_noise_0.05", obs_noise_std=0.05),
        HopperCondition("action_noise_0.2", action_noise_std=0.2),
        HopperCondition("action_delay_2", action_delay_steps=2),
        HopperCondition("mass_0.9", mass_scale=0.9),
        HopperCondition("mass_1.1", mass_scale=1.1),
    ]


class HopperPerturbedEnv(gym.Wrapper):
    """Gymnasium MuJoCo locomotion wrapper scaling all body masses by ``mass_scale``."""

    def __init__(self, env: gym.Env, *, mass_scale: float = 1.0) -> None:
        super().__init__(env)
        if mass_scale <= 0:
            raise ValueError("mass_scale must be positive")
        self.mass_scale = float(mass_scale)
        self._base_mass = np.array(env.unwrapped.model.body_mass, dtype=float, copy=True)
        self._apply_mass()

    def _apply_mass(self) -> None:
        self.env.unwrapped.model.body_mass[:] = self._base_mass * self.mass_scale

    def reset(self, **kwargs):
        self._apply_mass()
        return self.env.reset(**kwargs)


LocomotionPerturbedEnv = HopperPerturbedEnv


def make_locomotion_env(
    env_name: str = "hopper",
    *,
    mass_scale: float = 1.0,
    max_episode_steps: int = 1000,
    terminate_when_unhealthy: bool = True,
) -> gym.Env:
    """Create a mass-perturbable MuJoCo locomotion environment."""
    _, spec = resolve_locomotion_env(env_name)
    env = gym.make(
        spec["gym_id"],
        max_episode_steps=int(max_episode_steps),
        terminate_when_unhealthy=bool(terminate_when_unhealthy),
    )
    return HopperPerturbedEnv(env, mass_scale=mass_scale)


def make_hopper_env(
    *,
    mass_scale: float = 1.0,
    max_episode_steps: int = 1000,
    terminate_when_unhealthy: bool = True,
) -> gym.Env:
    """Create a mass-perturbable ``Hopper-v5`` environment."""
    return make_locomotion_env(
        "hopper", mass_scale=mass_scale, max_episode_steps=max_episode_steps,
        terminate_when_unhealthy=terminate_when_unhealthy,
    )


def _require_sb3():
    try:
        import stable_baselines3 as sb3
    except ImportError as exc:
        raise ImportError(
            "Stable-Baselines3 is required for locomotion policies; install with: pip install -e '.[rl,mujoco]'"
        ) from exc
    return sb3


def train_locomotion_policy(
    env_name: str = "hopper",
    *,
    timesteps: int = 120_000,
    seed: int = 0,
    out_path: str | Path | None = None,
    device: str = "auto",
    env_kwargs: dict[str, Any] | None = None,
) -> Path:
    """Train a Stable-Baselines3 SAC policy on a MuJoCo locomotion environment."""
    sb3 = _require_sb3()
    if timesteps < 1:
        raise ValueError("timesteps must be positive")
    canonical, spec = resolve_locomotion_env(env_name)
    env = gym.make(spec["gym_id"], max_episode_steps=1000, **(env_kwargs or {}))
    model = sb3.SAC(
        "MlpPolicy", env, seed=int(seed), device=device, verbose=0,
        buffer_size=300_000, learning_starts=5_000, batch_size=256,
        gamma=0.99, tau=0.005, train_freq=1, gradient_steps=1,
        learning_rate=3e-4, policy_kwargs={"net_arch": [256, 256]},
    )
    model.learn(total_timesteps=int(timesteps), progress_bar=False)
    destination = Path(out_path or f"models/sac_{canonical}.zip")
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(destination))
    env.close()
    return destination


def train_sac_hopper(
    *,
    timesteps: int = 120_000,
    seed: int = 0,
    out_path: str | Path = "models/sac_hopper.zip",
    device: str = "auto",
    env_kwargs: dict[str, Any] | None = None,
) -> Path:
    """Train a Stable-Baselines3 SAC policy on ``Hopper-v5``."""
    return train_locomotion_policy(
        "hopper", timesteps=timesteps, seed=seed, out_path=out_path,
        device=device, env_kwargs=env_kwargs,
    )


def load_hopper_policy(path: str | Path, *, algo: str = "sac", device: str = "auto"):
    """Load a trained SB3 locomotion policy."""
    sb3 = _require_sb3()
    model_path = Path(path).expanduser()
    if not model_path.exists():
        raise FileNotFoundError(f"Locomotion policy not found: {model_path}")
    model_cls = getattr(sb3, str(algo).upper())
    return model_cls.load(str(model_path), device=device)


def _policy_action(policy, observation: np.ndarray, rng: np.random.Generator, noise_std: float, action_dim: int) -> np.ndarray:
    if policy is None:
        action = rng.uniform(-1.0, 1.0, size=action_dim)
    else:
        raw, _ = policy.predict(observation, deterministic=True)
        action = np.asarray(raw, dtype=float).reshape(-1)
        if action.shape != (action_dim,):
            raise ValueError(f"Hopper policy returned action shape {action.shape}, expected ({action_dim},)")
    if noise_std > 0:
        action = action + rng.normal(0.0, noise_std, size=action.shape)
    return np.clip(action, -1.0, 1.0).astype(np.float32)


def _run_hopper_episode(
    env: gym.Env,
    policy,
    *,
    seed: int,
    max_steps: int,
    action_explore_std: float = 0.0,
    obs_noise_std: float = 0.0,
    action_noise_std: float = 0.0,
    action_delay_steps: int = 0,
) -> dict[str, Any]:
    action_dim = int(env.action_space.shape[0])
    rng = np.random.default_rng(int(seed) + 101)
    obs, _ = env.reset(seed=int(seed))
    history = np.zeros((int(action_delay_steps), action_dim), dtype=float)
    states = [np.asarray(obs, dtype=np.float32).copy()]
    raw_actions: list[np.ndarray] = []
    applied_actions: list[np.ndarray] = []
    velocities: list[float] = []
    total_reward = 0.0
    fell = False
    steps = 0
    for step in range(int(max_steps)):
        policy_obs = np.asarray(obs, dtype=np.float64)
        if obs_noise_std > 0:
            policy_obs = policy_obs + rng.normal(0.0, obs_noise_std, size=policy_obs.shape)
        raw_action = _policy_action(policy, policy_obs, rng, action_explore_std, action_dim)
        if action_delay_steps > 0:
            delayed = history[0].copy()
            history[:-1] = history[1:]
            history[-1] = raw_action
        else:
            delayed = raw_action.copy()
        applied = delayed
        if action_noise_std > 0:
            applied = np.clip(delayed + rng.normal(0.0, action_noise_std, size=delayed.shape), -1.0, 1.0)
        applied = np.asarray(applied, dtype=np.float32)
        next_obs, reward, terminated, truncated, info = env.step(applied)
        raw_actions.append(raw_action.copy())
        applied_actions.append(applied.copy())
        states.append(np.asarray(next_obs, dtype=np.float32).copy())
        total_reward += float(reward)
        if "x_velocity" in info:
            velocities.append(float(info["x_velocity"]))
        steps += 1
        if terminated or truncated:
            fell = bool(terminated and steps < max_steps)
            break
        obs = next_obs
    return {
        "states": np.asarray(states, dtype=np.float32),
        "raw_actions": np.asarray(raw_actions, dtype=np.float32).reshape(-1, action_dim),
        "applied_actions": np.asarray(applied_actions, dtype=np.float32).reshape(-1, action_dim),
        "steps": int(steps),
        "fell": bool(fell),
        "return": float(total_reward),
        "mean_x_velocity": float(np.mean(velocities)) if velocities else 0.0,
        "control_energy": float(np.sum(np.square(applied_actions))) if applied_actions else 0.0,
    }


def _collect_transitions(
    policy,
    *,
    env_name: str = "hopper",
    episodes: int,
    max_steps: int,
    seed: int,
    mass_scale: float = 1.0,
    action_explore_std: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    env = make_locomotion_env(
        env_name, mass_scale=mass_scale, max_episode_steps=max_steps, terminate_when_unhealthy=False
    )
    states, actions, next_states = [], [], []
    try:
        for episode in range(int(episodes)):
            result = _run_hopper_episode(
                env, policy, seed=seed + episode, max_steps=max_steps,
                action_explore_std=action_explore_std,
            )
            episode_states = result["states"]
            episode_actions = result["applied_actions"]
            if len(episode_actions) < 2:
                continue
            states.append(episode_states[:-1])
            actions.append(episode_actions)
            next_states.append(episode_states[1:])
    finally:
        env.close()
    if not states:
        raise RuntimeError("no locomotion transitions collected")
    return (
        np.concatenate(states, axis=0).astype(np.float32),
        np.concatenate(actions, axis=0).astype(np.float32),
        np.concatenate(next_states, axis=0).astype(np.float32),
    )


def train_locomotion_world_model(
    env_name: str = "hopper",
    *,
    policy_path: str | Path | None = None,
    episodes: int = 60,
    max_steps: int = 200,
    epochs: int = 30,
    hidden: int = 256,
    ensemble_size: int = 5,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    seed: int = 0,
    device: str = "auto",
    out_path: str | Path | None = None,
    action_explore_std: float = 0.1,
    input_noise_std: float = 0.0,
    state_noise_std: float = 0.0,
    state_std_floor: float = 1e-3,
) -> dict[str, Any]:
    """Collect locomotion trajectories with a policy (or random actions) and train a world model."""
    canonical, _ = resolve_locomotion_env(env_name)
    policy = load_hopper_policy(policy_path, device=device) if policy_path else None
    started = time.time()
    states, actions, next_states = _collect_transitions(
        policy, env_name=canonical, episodes=episodes, max_steps=max_steps, seed=seed,
        action_explore_std=action_explore_std,
    )
    collect_s = time.time() - started
    checkpoint = fit_dynamics_ensemble(
        states, actions, next_states,
        epochs=epochs, hidden=hidden, ensemble_size=ensemble_size, batch_size=batch_size,
        learning_rate=learning_rate, seed=seed, device=device,
        input_noise_std=input_noise_std, state_noise_std=state_noise_std,
        state_std_floor=state_std_floor,
    )
    env_id = f"mujoco_{canonical}"
    checkpoint["env_id"] = env_id
    checkpoint["training_config"] = {
        "env_id": env_id, "policy_path": str(policy_path) if policy_path else None,
        "episodes": int(episodes), "max_steps": int(max_steps), "epochs": int(epochs),
        "hidden": int(hidden), "ensemble_size": int(ensemble_size), "batch_size": int(batch_size),
        "learning_rate": float(learning_rate), "seed": int(seed),
        "action_explore_std": float(action_explore_std),
        "input_noise_std": float(input_noise_std),
        "state_noise_std": float(state_noise_std),
        "state_std_floor": float(state_std_floor),
    }
    out = save_world_model(checkpoint, out_path or f"models/world_model_{env_id}.pt")
    return {
        "out_path": str(out),
        "n_transitions": int(len(states)),
        "val_loss": float(checkpoint["val_loss"]),
        "collect_s": round(collect_s, 2),
        "total_s": round(time.time() - started, 2),
        "device": str(resolve_device(device)),
    }


def train_hopper_world_model(
    *,
    policy_path: str | Path | None = None,
    episodes: int = 60,
    max_steps: int = 200,
    epochs: int = 30,
    hidden: int = 256,
    ensemble_size: int = 5,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    seed: int = 0,
    device: str = "auto",
    out_path: str | Path = "models/world_model_mujoco_hopper.pt",
    action_explore_std: float = 0.1,
    input_noise_std: float = 0.0,
    state_noise_std: float = 0.0,
    state_std_floor: float = 1e-3,
) -> dict[str, Any]:
    """Hopper-specific wrapper for :func:`train_locomotion_world_model`."""
    return train_locomotion_world_model(
        "hopper", policy_path=policy_path, episodes=episodes, max_steps=max_steps,
        epochs=epochs, hidden=hidden, ensemble_size=ensemble_size, batch_size=batch_size,
        learning_rate=learning_rate, seed=seed, device=device, out_path=out_path,
        action_explore_std=action_explore_std, input_noise_std=input_noise_std,
        state_noise_std=state_noise_std, state_std_floor=state_std_floor,
    )


def _write_hopper_rollout_plot(summary: pd.DataFrame, run_dir: Path, prefix: str = "hopper") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = ensure_dir(run_dir / "plots")
    fig, ax = plt.subplots(figsize=(7.6, 4.3), layout="constrained")
    palette = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#222222")
    for idx, (condition, group) in enumerate(summary.groupby("condition", sort=False)):
        group = group.sort_values("horizon")
        color = palette[idx % len(palette)]
        ax.plot(group["horizon"], group["nmse_mean"], marker="o", markersize=4,
                linewidth=1.7, color=color, label=condition)
        low = np.clip(group["nmse_ci95_low"].to_numpy(dtype=float), 1e-9, None)
        high = np.clip(group["nmse_ci95_high"].to_numpy(dtype=float), 1e-9, None)
        ax.fill_between(group["horizon"], low, high, color=color, alpha=0.12, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel("Open-loop rollout horizon (steps)")
    ax.set_ylabel("Normalized state MSE (log scale)")
    ax.set_title("Locomotion world-model rollout error under input / dynamics shifts")
    ax.legend(fontsize=7.5, ncol=2)
    path = plot_dir / f"{prefix}_rollout_error_vs_horizon.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return f"plots/{prefix}_rollout_error_vs_horizon.png"


def _write_hopper_policy_plot(policy_summary: pd.DataFrame, run_dir: Path, prefix: str = "hopper") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = ensure_dir(run_dir / "plots")
    conditions = policy_summary["condition"].astype(str).tolist()
    x = np.arange(len(conditions))
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), layout="constrained")
    axes[0].bar(x, policy_summary["mean_survival_steps"], color="#0072B2", width=0.62)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(conditions, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("Mean survival steps")
    axes[0].set_title("Policy survival under shifts")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(x, policy_summary["mean_x_velocity"], color="#009E73", width=0.62)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(conditions, rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("Mean forward velocity")
    axes[1].set_title("Policy forward velocity under shifts")
    axes[1].grid(axis="y", alpha=0.25)
    path = plot_dir / f"{prefix}_policy_robustness.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return f"plots/{prefix}_policy_robustness.png"


def run_locomotion_benchmark(
    env_name: str = "hopper",
    *,
    policy_path: str | Path,
    world_model_path: str | Path,
    out_dir: str | Path | None = None,
    conditions: list[HopperCondition] | None = None,
    episodes: int = 8,
    episode_steps: int = 200,
    starts: int = 10,
    horizons: tuple[int, ...] = (1, 5, 10, 20),
    policy_episodes: int = 5,
    policy_steps: int = 1000,
    seed: int = 0,
    device: str = "auto",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Evaluate a MuJoCo locomotion world model's rollout error and policy robustness under shifts."""
    canonical, spec = resolve_locomotion_env(env_name)
    env_id = f"mujoco_{canonical}"
    label = str(spec["label"])
    out_dir = out_dir or (Path("runs") / f"{canonical}-world-model")
    run_dir = Path(out_dir)
    if run_dir.exists() and any(run_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory {run_dir} is not empty; pass --overwrite")
    run_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    conditions = conditions or default_locomotion_conditions()
    horizons = tuple(int(h) for h in horizons)
    if not horizons or min(horizons) < 1:
        raise ValueError("horizons must contain positive integers")
    max_h = max(horizons)
    if episode_steps <= max_h + 2:
        raise ValueError("episode_steps must exceed max(horizons) + 2")
    target_device = resolve_device(device)
    model, checkpoint = load_world_model(world_model_path, device=str(target_device))
    if int(checkpoint["obs_dim"]) != int(spec["obs_dim"]) or int(checkpoint["action_dim"]) != int(spec["action_dim"]):
        raise ValueError(
            f"{label} world model must have obs_dim={spec['obs_dim']} and action_dim={spec['action_dim']}"
        )
    policy = load_hopper_policy(policy_path, device=str(target_device))

    rollout_rows: list[dict[str, Any]] = []
    for condition in conditions:
        env = make_locomotion_env(
            canonical, mass_scale=condition.mass_scale, max_episode_steps=episode_steps,
            terminate_when_unhealthy=False,
        )
        wm_condition = WorldModelCondition(
            condition.name, obs_noise_std=condition.obs_noise_std,
            action_noise_std=condition.action_noise_std,
            action_delay_steps=condition.action_delay_steps,
            mass_scale=condition.mass_scale,
        )
        try:
            for episode in range(int(episodes)):
                episode_seed = seed + episode
                trajectory = _run_hopper_episode(
                    env, policy, seed=episode_seed, max_steps=episode_steps,
                    action_explore_std=0.15,
                )
                states = trajectory["states"]
                actions = trajectory["raw_actions"]
                usable_max_h = min(max_h, len(states) - 2, len(actions) - 1)
                if usable_max_h < min(horizons):
                    continue
                local_horizons = tuple(h for h in horizons if h <= usable_max_h)
                low_start = max(condition.action_delay_steps, 1)
                high_start = len(states) - max(local_horizons) - 1
                if high_start < low_start:
                    continue
                n_starts = max(1, min(int(starts), high_start - low_start + 1))
                starts_list = sorted({
                    int(v) for v in np.linspace(low_start, high_start, num=n_starts, dtype=int)
                })
                rows = evaluate_rollouts(
                    model, checkpoint, states, actions, starts_list,
                    horizons=local_horizons, condition=wm_condition,
                    seed=episode_seed, device=str(target_device), action_dim=int(spec["action_dim"]),
                )
                for row in rows:
                    row.update({"episode": int(episode), "seed": int(episode_seed)})
                rollout_rows.extend(rows)
        finally:
            env.close()
    if not rollout_rows:
        raise RuntimeError(f"{label} world-model evaluation produced no rollout samples")
    rollouts = pd.DataFrame(rollout_rows)
    rollout_summary = summarize_world_model_rows(rollout_rows)
    rollouts.to_csv(run_dir / "world_model_rollouts.csv", index=False, encoding="utf-8")
    rollout_summary.to_csv(run_dir / "world_model_summary.csv", index=False, encoding="utf-8")

    policy_rows: list[dict[str, Any]] = []
    for condition in conditions:
        env = make_locomotion_env(
            canonical, mass_scale=condition.mass_scale, max_episode_steps=policy_steps,
            terminate_when_unhealthy=True,
        )
        try:
            for episode in range(int(policy_episodes)):
                result = _run_hopper_episode(
                    env, policy, seed=seed + episode, max_steps=policy_steps,
                    obs_noise_std=condition.obs_noise_std,
                    action_noise_std=condition.action_noise_std,
                    action_delay_steps=condition.action_delay_steps,
                )
                policy_rows.append({
                    "condition": condition.name,
                    "episode": int(episode),
                    "seed": int(seed + episode),
                    "steps": int(result["steps"]),
                    "fell": bool(result["fell"]),
                    "episode_return": float(result["return"]),
                    "mean_x_velocity": float(result["mean_x_velocity"]),
                    "control_energy": float(result["control_energy"]),
                    "obs_noise_std": condition.obs_noise_std,
                    "action_noise_std": condition.action_noise_std,
                    "action_delay_steps": condition.action_delay_steps,
                    "mass_scale": condition.mass_scale,
                })
        finally:
            env.close()
    policy_episodes_df = pd.DataFrame(policy_rows)
    policy_summary = (
        policy_episodes_df.groupby("condition", sort=False)
        .agg(
            n=("steps", "size"),
            mean_survival_steps=("steps", "mean"),
            fall_rate=("fell", "mean"),
            mean_x_velocity=("mean_x_velocity", "mean"),
            mean_episode_return=("episode_return", "mean"),
            mean_control_energy=("control_energy", "mean"),
        )
        .reset_index()
    )
    policy_episodes_df.to_csv(run_dir / "policy_episodes.csv", index=False, encoding="utf-8")
    policy_summary.to_csv(run_dir / "policy_summary.csv", index=False, encoding="utf-8")

    rollout_plot = _write_hopper_rollout_plot(rollout_summary, run_dir, prefix=canonical)
    policy_plot = _write_hopper_policy_plot(policy_summary, run_dir, prefix=canonical)

    rollout_table = rollout_summary.to_html(index=False, border=0, escape=True, float_format=lambda v: f"{v:.4g}")
    policy_table = policy_summary.to_html(index=False, border=0, escape=True, float_format=lambda v: f"{v:.4g}")
    img_rollout = base64.b64encode((run_dir / rollout_plot).read_bytes()).decode("ascii")
    img_policy = base64.b64encode((run_dir / policy_plot).read_bytes()).decode("ascii")
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>{html_lib.escape(label)} World Model & Policy Robustness</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1150px;margin:2rem auto;padding:0 1rem;color:#1f2933}}
table{{border-collapse:collapse;width:100%;font-size:.82rem}}th,td{{border-bottom:1px solid #e4e7eb;padding:.4rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}
</style></head><body><h1>{html_lib.escape(label)} 足式运动：世界模型预测与策略鲁棒性</h1>
<p>MuJoCo <code>{spec['gym_id']}</code>；动力学集成（{spec['obs_dim']} 维观测、{spec['action_dim']} 维动作）在 SAC 行为策略采集的轨迹上训练；
世界模型 rollout 在观测噪声、动作噪声、2 步动作延迟与质量 0.9/1.1 倍摄动下评测；策略在相同条件下评测生存步数、跌倒率、前进速度、回报与控制能耗。</p>
<div class="note">这是单一种子行为策略与有限回合数的 locomotion 基线；世界模型用于开环预测误差评测，尚未在该环境上训练模型内策略或 MPC 控制器。</div>
<h2>世界模型多步 rollout 误差</h2><img src="data:image/png;base64,{img_rollout}" alt="{html_lib.escape(label)} rollout error">
{rollout_table}
<h2>策略鲁棒性（locomotion 指标）</h2><img src="data:image/png;base64,{img_policy}" alt="{html_lib.escape(label)} policy robustness">
{policy_table}
<p>数据：<code>world_model_rollouts.csv</code>、<code>world_model_summary.csv</code>、<code>policy_episodes.csv</code>、<code>policy_summary.csv</code>。</p>
</body></html>"""
    (run_dir / "report.html").write_text(html_text, encoding="utf-8")
    manifest = {
        "experiment": f"{canonical}-world-model-benchmark",
        "created_utc": utc_now(),
        "rl_controlbench_version": __version__,
        "env_id": env_id,
        "policy_path": str(Path(policy_path).expanduser()),
        "world_model_path": str(Path(world_model_path).expanduser()),
        "checkpoint_val_loss": float(checkpoint.get("val_loss", float("nan"))),
        "conditions": [c.to_dict() for c in conditions],
        "n_rollout_rows": int(len(rollouts)),
        "n_policy_episodes": int(len(policy_episodes_df)),
        "seed": int(seed),
        "outputs": {
            "world_model_rollouts": "world_model_rollouts.csv",
            "world_model_summary": "world_model_summary.csv",
            "policy_episodes": "policy_episodes.csv",
            "policy_summary": "policy_summary.csv",
            "rollout_plot": rollout_plot,
            "policy_plot": policy_plot,
            "report": "report.html",
        },
    }
    (run_dir / "manifest.json").write_text(dumps_json(manifest), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "rollout_summary": rollout_summary,
        "policy_summary": policy_summary,
        "manifest": manifest,
    }


def run_hopper_benchmark(
    *,
    policy_path: str | Path,
    world_model_path: str | Path,
    out_dir: str | Path = "runs/hopper-world-model",
    conditions: list[HopperCondition] | None = None,
    episodes: int = 8,
    episode_steps: int = 200,
    starts: int = 10,
    horizons: tuple[int, ...] = (1, 5, 10, 20),
    policy_episodes: int = 5,
    policy_steps: int = 1000,
    seed: int = 0,
    device: str = "auto",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Hopper-specific wrapper for :func:`run_locomotion_benchmark`."""
    return run_locomotion_benchmark(
        "hopper", policy_path=policy_path, world_model_path=world_model_path,
        out_dir=out_dir, conditions=conditions, episodes=episodes,
        episode_steps=episode_steps, starts=starts, horizons=horizons,
        policy_episodes=policy_episodes, policy_steps=policy_steps,
        seed=seed, device=device, overwrite=overwrite,
    )
