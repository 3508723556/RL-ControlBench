"""Trajectory reconstruction and seed-mean time-series figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .helpers import baseline_conditions, save_figure
from .style import policy_color, setup_style


def load_trajectories(run_dir: str | Path) -> dict[str, dict[str, np.ndarray]]:
    path = Path(run_dir) / "trajectories.npz"
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        result: dict[str, dict[str, np.ndarray]] = {}
        for key in data.files:
            if "::" not in key:
                continue
            traj_key, array_name = key.split("::", 1)
            result.setdefault(traj_key, {})[array_name] = np.asarray(data[key])
        return result


def _mean_band(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = stack.shape[0]
    mean = stack.mean(axis=0)
    if n < 2:
        return mean, mean, mean
    std = stack.std(axis=0, ddof=1)
    half = stats.t.ppf(0.975, n - 1) * std / np.sqrt(n)
    return mean, mean - half, mean + half


def plot_nominal_trajectories(
    episodes: pd.DataFrame, trajectories: dict[str, dict[str, np.ndarray]],
    config, run_dir: Path,
) -> dict[str, str]:
    if episodes.empty or not trajectories:
        return {}
    setup_style()
    baselines = baseline_conditions(episodes, [c.name for c in config.conditions])
    envs = list(baselines)
    fig, axes = plt.subplots(len(envs), 1, figsize=(8.2, max(2.8, 2.9 * len(envs))),
                             squeeze=False, layout="constrained")
    for row, env in enumerate(envs):
        ax = axes[row, 0]
        sub = episodes[
            (episodes["env"].astype(str) == env)
            & (episodes["condition"].astype(str) == baselines[env])
        ]
        policies = list(dict.fromkeys(sub["policy"].astype(str)))
        for idx, policy in enumerate(policies):
            part = sub[sub["policy"].astype(str) == policy]
            series = []
            time = None
            for key in part["trajectory_key"].astype(str):
                traj = trajectories.get(key)
                if not traj or "error" not in traj:
                    continue
                series.append(traj["error"])
                time = traj["time"]
            if not series or time is None:
                continue
            min_len = min(len(item) for item in series)
            stack = np.stack([item[:min_len] for item in series])
            mean, low, high = _mean_band(stack)
            color = policy_color(policy, idx)
            ax.plot(time[:min_len], mean, color=color, linewidth=1.8, label=policy)
            if len(series) > 1 and ("sampling" not in part or part["sampling"].eq("randomized").all()):
                ax.fill_between(time[:min_len], low, high, color=color, alpha=0.16, linewidth=0)
        ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
        ax.set_title(f"{env} - {baselines[env]}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Tracking error")
        if policies:
            ax.legend(loc="best")
    name = "trajectories_nominal"
    return {name: save_figure(fig, run_dir, name)}
