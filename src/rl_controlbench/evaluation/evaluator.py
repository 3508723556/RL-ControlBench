"""Single-episode rollout and metric collection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..controllers.base import Policy
from ..robustness.wrapper import RobustControlEnv
from .metrics import compute_episode_metrics


@dataclass
class EpisodeRecord:
    metadata: dict[str, Any]
    metrics: dict[str, Any]
    trajectory: dict[str, np.ndarray]


def run_episode(
    env: RobustControlEnv,
    policy: Policy,
    seed: int,
    metadata: dict[str, Any] | None = None,
) -> EpisodeRecord:
    """Roll out one policy for one fixed-horizon episode."""
    policy.reset(seed=seed)
    obs, info = env.reset(seed=seed, options={"condition": env.condition})

    times = [0.0]
    states = [np.asarray(info["state"], dtype=float).copy()]
    errors = [float(info["error"])]
    true_obs = [np.asarray(info["true_observation"], dtype=float).copy()]
    controls: list[float] = []
    actions: list[float] = []
    disturbances: list[float] = []
    rewards: list[float] = []
    fell = False
    diverged = False

    horizon = env.env.n_steps
    for _ in range(horizon):
        raw_action = policy.act(obs)
        obs, reward, terminated, truncated, step_info = env.step(raw_action)
        times.append(float(step_info["time"]))
        states.append(np.asarray(step_info["state"], dtype=float).copy())
        errors.append(float(step_info["error"]))
        true_obs.append(np.asarray(step_info["true_observation"], dtype=float).copy())
        controls.append(float(step_info["control"]))
        actions.append(float(step_info["applied_action"]))
        disturbances.append(float(step_info["disturbance"]))
        rewards.append(float(reward))
        fell = fell or bool(step_info.get("fell", False))
        diverged = diverged or bool(step_info.get("diverged", False))
        if terminated or truncated:
            break

    control_array = np.asarray(controls, dtype=float)
    metrics = compute_episode_metrics(
        np.asarray(errors, dtype=float),
        control_array,
        dt=env.env.dt,
        tolerance=env.env.tolerance,
        settle_dwell_s=env.env.settle_dwell_s,
        fell=fell,
        diverged=diverged,
    )
    trajectory = {
        "time": np.asarray(times, dtype=float),
        "state": np.asarray(states, dtype=float),
        "observation": np.asarray(true_obs, dtype=float),
        "error": np.asarray(errors, dtype=float),
        "action": np.asarray(actions, dtype=float),
        "control": control_array,
        "disturbance": np.asarray(disturbances, dtype=float),
        "reward": np.asarray(rewards, dtype=float),
    }
    return EpisodeRecord(metadata=dict(metadata or {}), metrics=metrics, trajectory=trajectory)
