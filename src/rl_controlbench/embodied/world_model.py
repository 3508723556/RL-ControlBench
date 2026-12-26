"""Compact learned-dynamics world-model baseline with CEM/MPC planning."""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError(
        "The world-model baseline requires PyTorch. Install extras with: pip install -e '.[rl]'"
    ) from exc

from ..controllers.base import Policy
from ..utils import utc_now


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device={device!r} requested but CUDA is not available")
    return resolved


class DynamicsEnsemble(nn.Module):
    """MLP ensemble predicting normalized next-state deltas."""

    def __init__(
        self,
        input_dim: int = 5,
        output_dim: int = 4,
        hidden: int = 256,
        ensemble_size: int = 5,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden = int(hidden)
        self.ensemble_size = int(ensemble_size)
        self.models = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.input_dim, self.hidden),
                    nn.SiLU(),
                    nn.Linear(self.hidden, self.hidden),
                    nn.SiLU(),
                    nn.Linear(self.hidden, self.output_dim),
                )
                for _ in range(self.ensemble_size)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([model(x) for model in self.models], dim=1)


def fit_dynamics_ensemble(
    states: np.ndarray,
    actions: np.ndarray,
    next_states: np.ndarray,
    *,
    epochs: int = 30,
    hidden: int = 256,
    ensemble_size: int = 5,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    val_fraction: float = 0.1,
    seed: int = 0,
    device: str = "auto",
    input_noise_std: float = 0.0,
    state_noise_std: float = 0.0,
    state_std_floor: float = 1e-3,
) -> dict[str, Any]:
    """Train an ensemble of dynamics MLPs on transition arrays and return a checkpoint dict.

    ``input_noise_std`` adds Gaussian noise (in normalized state units) to the
    state part of training inputs while keeping clean delta targets.
    ``state_noise_std`` instead specifies noise in raw state units (converted
    per-dimension by ``state_std``), matching the observation-noise protocol
    used during rollout evaluation.  ``state_std_floor`` sets the minimum state
    standard deviation used for normalization; raising it prevents near-constant
    observation dimensions from amplifying small raw perturbations into huge
    normalized errors (e.g. Ant's contact-force features).
    """
    states = np.asarray(states, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    next_states = np.asarray(next_states, dtype=np.float32)
    if states.ndim != 2 or actions.ndim != 2 or next_states.ndim != 2:
        raise ValueError("states, actions and next_states must be 2-D arrays")
    if not (len(states) == len(actions) == len(next_states)) or len(states) < 8:
        raise ValueError("need at least 8 aligned transitions")
    if states.shape[1] != next_states.shape[1]:
        raise ValueError("states and next_states must have the same width")
    if epochs < 1 or ensemble_size < 1 or hidden < 1:
        raise ValueError("epochs, ensemble_size and hidden must be positive")
    if not np.isfinite(input_noise_std) or input_noise_std < 0:
        raise ValueError("input_noise_std must be finite and non-negative")
    if not np.isfinite(state_noise_std) or state_noise_std < 0:
        raise ValueError("state_noise_std must be finite and non-negative")
    if not np.isfinite(state_std_floor) or state_std_floor <= 0:
        raise ValueError("state_std_floor must be finite and positive")
    target_device = resolve_device(device)
    obs_dim, action_dim = states.shape[1], actions.shape[1]
    state_mean = states.mean(axis=0)
    state_std = np.maximum(states.std(axis=0), float(state_std_floor))
    action_mean = actions.mean(axis=0)
    action_std = np.maximum(actions.std(axis=0), 1e-3)
    x = np.concatenate(
        [(states - state_mean) / state_std, (actions - action_mean) / action_std], axis=1
    ).astype(np.float32)
    y = ((next_states - states) / state_std).astype(np.float32)

    n = len(states)
    n_val = max(1, int(round(n * val_fraction)))
    if n - n_val < 2:
        n_val = 1
    permutation = np.random.default_rng(seed).permutation(n)
    val_idx, train_idx = permutation[:n_val], permutation[n_val:]
    x_train = torch.from_numpy(x[train_idx]).to(target_device)
    y_train = torch.from_numpy(y[train_idx]).to(target_device)
    x_val = torch.from_numpy(x[val_idx]).to(target_device)
    y_val = torch.from_numpy(y[val_idx]).to(target_device)

    torch.manual_seed(seed)
    model = DynamicsEnsemble(
        input_dim=obs_dim + action_dim, output_dim=obs_dim, hidden=hidden, ensemble_size=ensemble_size
    ).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x_train), generator=generator).to(target_device)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch_x = x_train[idx]
            if input_noise_std > 0.0 or state_noise_std > 0.0:
                noise = torch.randn(batch_x.shape, generator=generator).to(target_device)
                noise[:, obs_dim:] = 0.0
                if input_noise_std > 0.0:
                    batch_x = batch_x + float(input_noise_std) * noise
                if state_noise_std > 0.0:
                    raw_scale = torch.from_numpy(
                        (float(state_noise_std) / state_std).astype(np.float32)
                    ).to(target_device)
                    state_part = batch_x[:, :obs_dim] + noise[:, :obs_dim] * raw_scale.unsqueeze(0)
                    batch_x = torch.cat([state_part, batch_x[:, obs_dim:]], dim=1)
            pred = model(batch_x)
            target = y_train[idx].unsqueeze(1).expand_as(pred)
            loss = torch.mean((pred - target) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            pred_val = model(x_val)
            target_val = y_val.unsqueeze(1).expand_as(pred_val)
            val_loss = float(torch.mean((pred_val - target_val) ** 2).item())
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return {
        "state_dict": best_state,
        "obs_dim": int(obs_dim),
        "action_dim": int(action_dim),
        "hidden": int(hidden),
        "ensemble_size": int(ensemble_size),
        "state_mean": torch.from_numpy(state_mean),
        "state_std": torch.from_numpy(state_std),
        "action_mean": torch.from_numpy(action_mean),
        "action_std": torch.from_numpy(action_std),
        "val_loss": float(best_val),
        "n_transitions": int(n),
        "epochs": int(epochs),
        "seed": int(seed),
        "input_noise_std": float(input_noise_std),
        "state_noise_std": float(state_noise_std),
        "state_std_floor": float(state_std_floor),
        "created_utc": utc_now(),
    }


def save_world_model(checkpoint: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out)
    return out


def load_world_model(path: str | Path, device: str = "auto") -> tuple[DynamicsEnsemble, dict[str, Any]]:
    target_device = resolve_device(device)
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = DynamicsEnsemble(
        input_dim=int(checkpoint["obs_dim"]) + int(checkpoint["action_dim"]),
        output_dim=int(checkpoint["obs_dim"]),
        hidden=int(checkpoint["hidden"]),
        ensemble_size=int(checkpoint["ensemble_size"]),
    ).to(target_device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


class WorldModelMPCPolicy(Policy):
    """CEM/MPC planner over a learned dynamics ensemble for 4-DoF cart-pole state."""

    stochastic = True

    def __init__(
        self,
        model_path: str | Path,
        *,
        horizon: int = 18,
        samples: int = 1024,
        iterations: int = 5,
        elites: int = 16,
        ensemble_subset: int = 3,
        action_std: float = 0.25,
        uncertainty_coeff: float = 0.0,
        state_weights: tuple[float, float, float, float] = (30.0, 0.2, 40.0, 1.0),
        action_weight: float = 0.002,
        smoothness_weight: float = 0.002,
        terminal_scale: float = 3.0,
        discount: float = 0.95,
        device: str = "auto",
        name: str = "world_model",
    ) -> None:
        if horizon < 1 or samples < 1 or iterations < 1 or elites < 1:
            raise ValueError("horizon, samples, iterations and elites must be positive")
        if elites > samples or ensemble_subset < 1:
            raise ValueError("elites must be <= samples and ensemble_subset >= 1")
        if len(state_weights) != 4 or action_weight < 0 or smoothness_weight < 0 or terminal_scale < 0 or not (0 < discount <= 1):
            raise ValueError("invalid planner cost weights or discount")
        self.device = resolve_device(device)
        self.model, checkpoint = load_world_model(model_path, device=str(self.device))
        if int(checkpoint["obs_dim"]) != 4 or int(checkpoint["action_dim"]) != 1:
            raise ValueError("WorldModelMPCPolicy expects a checkpoint trained on 4-D obs and 1-D action")
        self.state_mean = checkpoint["state_mean"].to(self.device).reshape(1, 4)
        self.state_std = checkpoint["state_std"].to(self.device).reshape(1, 4)
        self.action_mean = checkpoint["action_mean"].to(self.device).reshape(1, 1)
        self.action_std = checkpoint["action_std"].to(self.device).reshape(1, 1)
        self.state_weights = torch.tensor(state_weights, dtype=torch.float32, device=self.device)
        self.action_weight = float(action_weight)
        self.smoothness_weight = float(smoothness_weight)
        self.terminal_scale = float(terminal_scale)
        self.horizon = int(horizon)
        self.samples = int(samples)
        self.iterations = int(iterations)
        self.elites = int(elites)
        self.ensemble_subset = int(ensemble_subset)
        self.action_std_init = float(action_std)
        self.uncertainty_coeff = float(uncertainty_coeff)
        self.discount = float(discount)
        self.name = name
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(0)

    def reset(self, *, seed: int | None = None) -> None:
        self._generator.manual_seed(0 if seed is None else int(seed) % (2**63))

    def _noise(self, shape: tuple[int, int]) -> torch.Tensor:
        return torch.randn(shape, generator=self._generator, device=self.device)

    def act(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32).reshape(-1)
        if obs.shape != (4,) or not np.all(np.isfinite(obs)):
            raise ValueError("WorldModelMPCPolicy expects a finite 4-D observation")
        with torch.inference_mode():
            obs_t = torch.as_tensor(obs, device=self.device).reshape(1, 4)
            s_norm = (obs_t - self.state_mean) / self.state_std
            mean = torch.zeros(self.horizon, device=self.device)
            std = torch.full((self.horizon,), self.action_std_init, device=self.device)
            models = list(self.model.models[: min(self.ensemble_subset, self.model.ensemble_size)])
            ensemble = len(models)
            batch = ensemble * self.samples
            seq = None
            values = None
            for _ in range(self.iterations):
                seq = torch.clamp(mean + std * self._noise((self.samples, self.horizon)), -1.0, 1.0)
                state_norm = s_norm.expand(batch, 4).clone()
                total = torch.zeros(batch, device=self.device)
                for step in range(self.horizon):
                    a = seq[:, step].unsqueeze(0).expand(ensemble, self.samples).reshape(-1, 1)
                    a_norm = (a - self.action_mean) / self.action_std
                    x_in = torch.cat([state_norm, a_norm], dim=-1)
                    if ensemble == 1:
                        delta = models[0](x_in)
                    else:
                        delta = torch.cat(
                            [models[i](x_in[i * self.samples : (i + 1) * self.samples]) for i in range(ensemble)],
                            dim=0,
                        )
                    state_norm = state_norm + delta
                    raw = state_norm * self.state_std + self.state_mean
                    stage = (raw * raw * self.state_weights).sum(dim=-1) + self.action_weight * (a[:, 0] ** 2)
                    total = total + (self.discount**step) * stage
                total = total.reshape(ensemble, self.samples)
                if self.terminal_scale != 1.0:
                    terminal = (raw * raw * self.state_weights).sum(dim=-1).reshape(ensemble, self.samples)
                    total = total + (self.terminal_scale - 1.0) * terminal
                values = total.mean(dim=0) + self.uncertainty_coeff * total.std(dim=0, unbiased=False)
                if self.smoothness_weight > 0.0 and self.horizon > 1:
                    smooth = (seq[:, 1:] - seq[:, :-1]).pow(2).sum(dim=1)
                    values = values + self.smoothness_weight * smooth
                elite_idx = torch.topk(values, k=min(self.elites, self.samples), largest=False).indices
                elite_seq = seq[elite_idx]
                mean = elite_seq.mean(dim=0)
                std = torch.clamp(elite_seq.std(dim=0, unbiased=False), min=0.05)
            best_idx = int(torch.argmin(values).item())
            action = float(seq[best_idx, 0].item())
        return np.array([float(np.clip(action, -1.0, 1.0))], dtype=float)


@dataclass
class WorldModelTrainingConfig:
    env_id: str = "mujoco_inverted_pendulum"
    episodes: int = 80
    episode_steps: int = 96
    reset_noise_scale: float = 0.2
    action_noise_std: float = 0.25
    random_action_prob: float = 0.15
    epochs: int = 30
    hidden: int = 256
    ensemble_size: int = 5
    batch_size: int = 256
    learning_rate: float = 1e-3
    seed: int = 0
    device: str = "auto"


def collect_world_model_data(
    config: WorldModelTrainingConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect transitions from a MuJoCo-style env with LQR + exploration noise."""
    from ..controllers import make_policy
    from ..envs import make_env

    if config.episodes < 1 or config.episode_steps < 1:
        raise ValueError("episodes and episode_steps must be positive")
    env = make_env(config.env_id, reset_noise_scale=config.reset_noise_scale)
    expert = make_policy("lqr", env)
    rng = np.random.default_rng(config.seed)
    states, actions, next_states = [], [], []
    try:
        for episode in range(config.episodes):
            obs, _ = env.reset(seed=config.seed + episode)
            expert.reset(seed=config.seed + episode)
            for _ in range(config.episode_steps):
                if rng.random() < config.random_action_prob:
                    action = float(rng.uniform(-1.0, 1.0))
                else:
                    action = float(
                        np.clip(float(expert.act(obs)[0]) + rng.normal(0.0, config.action_noise_std), -1.0, 1.0)
                    )
                next_obs, _, _, _, _ = env.step(np.array([action], dtype=np.float32))
                states.append(np.asarray(obs, dtype=np.float32).copy())
                actions.append([action])
                next_states.append(np.asarray(next_obs, dtype=np.float32).copy())
                obs = next_obs
    finally:
        env.close()
    return np.asarray(states), np.asarray(actions), np.asarray(next_states)


def train_world_model(
    config: WorldModelTrainingConfig | None = None,
    *,
    out_path: str | Path = "models/world_model_mujoco_pendulum.pt",
) -> dict[str, Any]:
    """Collect data, fit the dynamics ensemble and save the checkpoint."""
    config = config or WorldModelTrainingConfig()
    started = time.time()
    states, actions, next_states = collect_world_model_data(config)
    collect_s = time.time() - started
    checkpoint = fit_dynamics_ensemble(
        states, actions, next_states,
        epochs=config.epochs, hidden=config.hidden, ensemble_size=config.ensemble_size,
        batch_size=config.batch_size, learning_rate=config.learning_rate,
        seed=config.seed, device=config.device,
    )
    checkpoint["env_id"] = config.env_id
    checkpoint["training_config"] = asdict(config)
    out = save_world_model(checkpoint, out_path)
    return {
        "out_path": str(out),
        "env_id": config.env_id,
        "n_transitions": int(len(states)),
        "val_loss": float(checkpoint["val_loss"]),
        "collect_s": round(collect_s, 2),
        "total_s": round(time.time() - started, 2),
        "device": str(resolve_device(config.device)),
    }
