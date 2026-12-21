"""World-model rollout prediction evaluation under input and dynamics shifts."""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import __version__
from ..evaluation.aggregation import mean_ci95
from ..utils import dumps_json, ensure_dir, utc_now
from .world_model import load_world_model, resolve_device


@dataclass(frozen=True)
class WorldModelCondition:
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


@dataclass
class WorldModelEvalConfig:
    model_path: str = "models/world_model_mujoco_pendulum.pt"
    env_id: str = "mujoco_inverted_pendulum"
    n_episodes: int = 8
    episode_steps: int = 80
    n_starts: int = 10
    horizons: tuple[int, ...] = (1, 5, 10, 20)
    seed: int = 0
    reset_noise_scale: float = 0.1
    action_explore_noise_std: float = 0.15
    device: str = "auto"
    conditions: list[WorldModelCondition] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "env_id": self.env_id,
            "n_episodes": self.n_episodes,
            "episode_steps": self.episode_steps,
            "n_starts": self.n_starts,
            "horizons": list(self.horizons),
            "seed": self.seed,
            "reset_noise_scale": self.reset_noise_scale,
            "action_explore_noise_std": self.action_explore_noise_std,
            "device": self.device,
            "conditions": [c.to_dict() for c in self.conditions],
        }


def default_conditions() -> list[WorldModelCondition]:
    return [
        WorldModelCondition("nominal"),
        WorldModelCondition("obs_noise_0.02", obs_noise_std=0.02),
        WorldModelCondition("obs_noise_0.05", obs_noise_std=0.05),
        WorldModelCondition("action_noise_0.2", action_noise_std=0.2),
        WorldModelCondition("action_delay_2", action_delay_steps=2),
        WorldModelCondition("mass_0.85", mass_scale=0.85),
        WorldModelCondition("mass_1.15", mass_scale=1.15),
    ]


def evaluate_rollouts(
    model,
    checkpoint: dict[str, Any],
    true_states: np.ndarray,
    actions: np.ndarray,
    starts: list[int],
    *,
    horizons: tuple[int, ...],
    condition: WorldModelCondition,
    seed: int = 0,
    device: str = "auto",
    action_dim: int = 1,
) -> list[dict[str, Any]]:
    """Roll out ``model`` open-loop from sample starts and compare with true future states."""
    import torch

    target_device = resolve_device(device)
    true_states = np.asarray(true_states, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32).reshape(-1, action_dim)
    max_h = max(horizons)
    if max_h < 1 or true_states.shape[0] < max_h + 1 or len(actions) < max_h:
        raise ValueError("trajectory is shorter than the requested horizon")
    state_mean = checkpoint["state_mean"].to(target_device)
    state_std = checkpoint["state_std"].to(target_device)
    action_mean = checkpoint["action_mean"].to(target_device)
    action_std = checkpoint["action_std"].to(target_device)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    model.eval()
    for start in starts:
        if start < max(0, condition.action_delay_steps) or start + max_h >= len(true_states):
            continue
        initial = true_states[start].copy()
        if condition.obs_noise_std > 0:
            initial = initial + rng.normal(0.0, condition.obs_noise_std, size=initial.shape).astype(np.float32)
        future_actions = actions[start : start + max_h].copy()
        if condition.action_delay_steps > 0:
            delayed = np.zeros_like(future_actions)
            for step in range(max_h):
                source = start + step - condition.action_delay_steps
                delayed[step] = actions[source] if source >= 0 else 0.0
            future_actions = delayed
        if condition.action_noise_std > 0:
            future_actions = future_actions + rng.normal(
                0.0, condition.action_noise_std, size=future_actions.shape
            ).astype(np.float32)
        future_actions = np.clip(future_actions, -1.0, 1.0)
        with torch.inference_mode():
            state = torch.as_tensor(initial, dtype=torch.float32, device=target_device).reshape(1, -1)
            state_norm = (state - state_mean) / state_std
            n_models = len(model.models)
            member_states = state_norm.unsqueeze(0).expand(n_models, -1, -1).clone()
            predicted_members = []
            for step in range(max_h):
                action = torch.as_tensor(future_actions[step], dtype=torch.float32, device=target_device).reshape(1, -1)
                action_norm = (action - action_mean) / action_std
                action_members = action_norm.unsqueeze(0).expand(n_models, -1, -1)
                x_members = torch.cat([member_states, action_members], dim=-1)
                deltas = torch.stack(
                    [member(x_members[index]) for index, member in enumerate(model.models)], dim=0
                )
                member_states = member_states + deltas
                predicted_members.append(member_states * state_std + state_mean)
            # [ensemble, horizon, state_dim]
            member_predictions = torch.cat(predicted_members, dim=1)
            predicted_mean = member_predictions.mean(dim=0).cpu().numpy().astype(np.float32)
            predicted_std = member_predictions.std(dim=0, unbiased=False).cpu().numpy().astype(np.float32)
            normalized_members = (member_predictions - state_mean) / state_std
            normalized_std = (
                normalized_members.std(dim=0, unbiased=False).cpu().numpy().astype(np.float32)
            )
        truth = true_states[start + 1 : start + 1 + max_h]
        state_std_np = np.asarray(state_std.detach().cpu().numpy(), dtype=np.float32)
        for horizon in horizons:
            diff = predicted_mean[horizon - 1] - truth[horizon - 1]
            normalized = diff / state_std_np
            rows.append(
                {
                    "condition": condition.name,
                    "start": int(start),
                    "horizon": int(horizon),
                    "nmse": float(np.mean(normalized**2)),
                    "rmse": float(np.sqrt(np.mean(diff**2))),
                    "max_abs_error": float(np.max(np.abs(diff))),
                    "ensemble_std_norm": float(
                        np.sqrt(np.mean(normalized_std[horizon - 1] ** 2))
                    ),
                    "ensemble_std_raw": float(np.sqrt(np.mean(predicted_std[horizon - 1] ** 2))),
                    "n_models": int(n_models),
                    "obs_noise_std": condition.obs_noise_std,
                    "action_noise_std": condition.action_noise_std,
                    "action_delay_steps": condition.action_delay_steps,
                    "mass_scale": condition.mass_scale,
                }
            )
    return rows


def summarize_world_model_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        raise ValueError("no world-model evaluation rows")
    frame = pd.DataFrame(rows)
    output = []
    for (condition, horizon), group in frame.groupby(["condition", "horizon"], sort=False):
        result = {"condition": condition, "horizon": int(horizon), "n": int(len(group))}
        metrics = ["nmse", "rmse", "max_abs_error"]
        metrics.extend(
            metric for metric in ("ensemble_std_norm", "ensemble_std_raw")
            if metric in group.columns
        )
        for metric in metrics:
            _, mean, low, high = mean_ci95(group[metric].to_numpy(dtype=float))
            result[f"{metric}_mean"] = mean
            result[f"{metric}_ci95_low"] = low
            result[f"{metric}_ci95_high"] = high
        output.append(result)
    return pd.DataFrame(output)


def run_world_model_evaluation(
    config: WorldModelEvalConfig, out_dir: str | Path, *, overwrite: bool = False
) -> dict[str, Any]:
    """Collect trajectories, roll out the learned dynamics model and write reports."""
    from ..controllers import make_policy
    from ..envs import make_env

    run_dir = Path(out_dir)
    if run_dir.exists() and any(run_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory {run_dir} is not empty; pass --overwrite")
    run_dir.mkdir(parents=True, exist_ok=True)
    if not config.conditions:
        config.conditions = default_conditions()
    horizons = tuple(int(h) for h in config.horizons)
    if not horizons or min(horizons) < 1:
        raise ValueError("horizons must contain positive integers")
    max_h = max(horizons)
    if config.episode_steps <= max_h + 1:
        raise ValueError("episode_steps must exceed max(horizons) + 1")
    if config.n_episodes < 1 or config.n_starts < 1:
        raise ValueError("n_episodes and n_starts must be positive")
    os.environ.setdefault("MUJOCO_GL", "egl")
    device = resolve_device(config.device)
    model, checkpoint = load_world_model(config.model_path, device=str(device))
    probe = make_env(config.env_id, reset_noise_scale=config.reset_noise_scale)
    base_mass = float(probe.parameters().get("mass", 1.0))
    probe.close()
    rows: list[dict[str, Any]] = []
    for condition in config.conditions:
        env = make_env(config.env_id, reset_noise_scale=config.reset_noise_scale)
        if "mass" in env.parameters():
            # The MuJoCo adapter stores `mass` as a relative scale (nominal 1.0),
            # while built-in plants store physical mass.
            target_mass = (
                condition.mass_scale
                if config.env_id == "mujoco_inverted_pendulum"
                else base_mass * condition.mass_scale
            )
            env.set_parameters({"mass": target_mass})
        expert = make_policy("lqr", env)
        try:
            for episode in range(config.n_episodes):
                episode_seed = config.seed + episode
                rng = np.random.default_rng(episode_seed + 101)
                obs, _ = env.reset(seed=episode_seed)
                expert.reset(seed=episode_seed)
                states = [np.asarray(obs, dtype=np.float32).copy()]
                actions: list[list[float]] = []
                for _ in range(config.episode_steps):
                    action = float(
                        np.clip(
                            float(expert.act(obs)[0])
                            + rng.normal(0.0, config.action_explore_noise_std),
                            -1.0, 1.0,
                        )
                    )
                    next_obs, _, _, _, _ = env.step(np.array([action], dtype=np.float32))
                    actions.append([action])
                    states.append(np.asarray(next_obs, dtype=np.float32).copy())
                    obs = next_obs
                n_starts = min(config.n_starts, config.episode_steps - max_h - 1)
                starts = sorted(
                    {
                        int(x)
                        for x in np.linspace(
                            max(condition.action_delay_steps, 1),
                            config.episode_steps - max_h - 1,
                            num=max(n_starts, 1),
                            dtype=int,
                        )
                    }
                )
                condition_rows = evaluate_rollouts(
                    model, checkpoint, np.asarray(states), np.asarray(actions), starts,
                    horizons=horizons, condition=condition, seed=episode_seed,
                    device=str(device),
                )
                for row in condition_rows:
                    row.update(
                        {
                            "env_id": config.env_id,
                            "episode": int(episode),
                            "seed": int(episode_seed),
                        }
                    )
                rows.extend(condition_rows)
        finally:
            env.close()
    rollouts = pd.DataFrame(rows)
    if rollouts.empty:
        raise RuntimeError("world-model evaluation produced no rollout samples")
    summary = summarize_world_model_rows(rows)
    rollouts.to_csv(run_dir / "world_model_rollouts.csv", index=False, encoding="utf-8")
    summary.to_csv(run_dir / "world_model_summary.csv", index=False, encoding="utf-8")
    config_dict = config.to_dict()
    config_dict["resolved_model_path"] = str(Path(config.model_path).expanduser())
    (run_dir / "config.resolved.json").write_text(dumps_json(config_dict), encoding="utf-8")
    plot_path = _write_rollout_plot(summary, run_dir)
    manifest = {
        "experiment": "world-model-rollout-eval",
        "rl_controlbench_version": __version__,
        "created_utc": utc_now(),
        "model_path": str(config.model_path),
        "env_id": config.env_id,
        "device": str(device),
        "checkpoint_val_loss": float(checkpoint.get("val_loss", float("nan"))),
        "n_rollout_rows": int(len(rollouts)),
        "outputs": {
            "rollouts": "world_model_rollouts.csv",
            "summary": "world_model_summary.csv",
            "plot": plot_path,
            "report": "report.html",
        },
    }
    (run_dir / "manifest.json").write_text(dumps_json(manifest), encoding="utf-8")
    _write_rollout_html(run_dir, config, summary, manifest, plot_path)
    return {"run_dir": str(run_dir), "summary": summary, "rollouts": rollouts, "manifest": manifest}


def _write_rollout_plot(summary: pd.DataFrame, run_dir: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "grid.alpha": 0.25})
    plot_dir = ensure_dir(run_dir / "plots")
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    palette = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#222222")
    for idx, (condition, group) in enumerate(summary.groupby("condition", sort=False)):
        group = group.sort_values("horizon")
        color = palette[idx % len(palette)]
        ax.plot(group["horizon"], group["nmse_mean"], marker="o", markersize=4,
                linewidth=1.7, color=color, label=condition)
        low = group["nmse_ci95_low"].to_numpy(dtype=float)
        high = group["nmse_ci95_high"].to_numpy(dtype=float)
        low = np.clip(low, 1e-9, None)
        ax.fill_between(group["horizon"], low, high, color=color, alpha=0.12, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel("Open-loop rollout horizon (steps)")
    ax.set_ylabel("Normalized state MSE (log scale)")
    ax.set_title("Learned world-model rollout error under input / dynamics shifts")
    ax.legend(fontsize=7.5, ncol=2)
    png = plot_dir / "rollout_error_vs_horizon.png"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(plot_dir / "rollout_error_vs_horizon.pdf", bbox_inches="tight")
    plt.close(fig)
    return "plots/rollout_error_vs_horizon.png"


def _write_rollout_html(
    run_dir: Path, config: WorldModelEvalConfig, summary: pd.DataFrame, manifest: dict, plot_path: str
) -> None:
    encoded = base64.b64encode((run_dir / plot_path).read_bytes()).decode("ascii")
    table = summary.to_html(index=False, border=0, float_format=lambda v: f"{v:.4g}")
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>World-model rollout evaluation</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1f2933}}
table{{border-collapse:collapse;width:100%;font-size:.82rem}}th,td{{border-bottom:1px solid #e4e7eb;padding:.35rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
</style></head><body><h1>World-Model Rollout Robustness</h1>
<p><strong>{config.env_id}</strong> · model <code>{config.model_path}</code> · {manifest['n_rollout_rows']} rollout samples ·
device <code>{manifest['device']}</code> · checkpoint val loss {manifest['checkpoint_val_loss']:.5g}</p>
<p>Open-loop prediction error grows with horizon and shifts. Conditions perturb the model inputs (initial-state noise, action noise/delay)
or the plant dynamics (mass scale) while the world model remains nominal.</p>
<h2>Summary</h2>{table}<h2>Error vs horizon</h2><img src="data:image/png;base64,{encoded}" alt="World model rollout error">
<p>Raw samples: <code>world_model_rollouts.csv</code>; summary with 95% t-intervals: <code>world_model_summary.csv</code>.</p>
</body></html>"""
    (run_dir / "report.html").write_text(html, encoding="utf-8")
