"""Lightweight CEM training of a small tanh policy for the double integrator."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..controllers.mlp import MLPPolicy


def _rollout(params: np.ndarray, targets: np.ndarray, lags: np.ndarray,
             *, hidden: int, dt: float, u_max: float, n_steps: int,
             weights: tuple[float, float, float]) -> np.ndarray:
    population = params.shape[0]
    n_conditions = targets.size
    w1 = params[:, : 2 * hidden].reshape(population, hidden, 2)
    b1 = params[:, 2 * hidden : 3 * hidden][:, :, None]
    w2 = params[:, 3 * hidden :][:, :, None]
    x = np.zeros((population, n_conditions))
    v = np.zeros_like(x)
    cost = np.zeros_like(x)
    history: list[np.ndarray] = []
    w_e, w_r, w_u = weights
    for k in range(n_steps):
        error = x - targets[None, :]
        obs = np.stack([error, v], axis=-1)
        pre = np.einsum("phi,pei->phe", w1, obs) + b1
        hidden_act = np.tanh(pre)
        action = np.tanh(np.sum(hidden_act * w2, axis=1))
        history.append(action)
        applied = np.zeros_like(action)
        for col, lag in enumerate(lags):
            if k >= int(lag):
                applied[:, col] = history[k - int(lag)][:, col]
        acceleration = applied * (u_max / 1.0)
        error_next = error + v * dt + 0.5 * acceleration * dt * dt
        v_next = v + acceleration * dt
        cost += dt * (w_e * error_next**2 + w_r * v_next**2 + w_u * applied**2)
        x = error_next + targets[None, :]
        v = v_next
    return cost.mean(axis=1)


def train_cem_double_integrator(
    *, seed: int = 0, generations: int = 14, population: int = 48,
    elites: int = 8, hidden: int = 4, targets: tuple[float, ...] = (0.6, 1.4),
    delays: tuple[int, ...] = (0, 2, 4), dt: float = 0.05, u_max: float = 6.0,
    n_steps: int = 80, policy_std_min: float = 0.045,
) -> dict[str, Any]:
    """Port the delay-control prototype's CEM search into the platform policy format."""
    if not (0 < elites <= population) or generations < 1 or hidden < 1:
        raise ValueError("invalid CEM hyperparameters")
    rng = np.random.default_rng(seed)
    target_array = np.repeat(np.asarray(targets, dtype=float), len(delays))
    lag_array = np.tile(np.asarray(delays, dtype=int), len(targets))
    mean = np.zeros(4 * hidden)
    std = np.ones_like(mean)
    best_params = mean.copy()
    best_cost = float("inf")
    for _ in range(generations):
        params = rng.normal(size=(population, mean.size)) * std + mean
        costs = _rollout(
            params, target_array, lag_array, hidden=hidden, dt=dt, u_max=u_max,
            n_steps=n_steps, weights=(1.0, 0.018, 0.001),
        )
        order = np.argsort(costs)
        if costs[order[0]] < best_cost:
            best_params = params[order[0]].copy()
            best_cost = float(costs[order[0]])
        elite = params[order[:elites]]
        mean = elite.mean(axis=0)
        std = np.maximum(elite.std(axis=0), policy_std_min)
    return {
        "weights": best_params,
        "hidden": hidden,
        "training_cost": best_cost,
        "seed": int(seed),
        "generations": int(generations),
        "population": int(population),
    }


def save_cem_weights(result: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        weights=np.asarray(result["weights"], dtype=float),
        hidden=np.array(result["hidden"], dtype=int),
        training_cost=np.array(result["training_cost"], dtype=float),
    )
    return out


def load_cem_policy(path: str | Path) -> MLPPolicy:
    return MLPPolicy.from_file(path)
