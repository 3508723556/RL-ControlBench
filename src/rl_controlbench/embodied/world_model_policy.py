"""Neural policy trained inside the learned dynamics model (model-based policy optimization)."""
from __future__ import annotations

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
        "World-model policy requires PyTorch. Install extras with: pip install -e '.[rl]'"
    ) from exc

from ..controllers.base import Policy
from ..utils import utc_now
from .world_model import load_world_model, resolve_device


class PolicyMLP(nn.Module):
    def __init__(self, input_dim: int = 4, hidden: int = 64, output_dim: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, output_dim),
        )
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(x))


@dataclass
class WorldModelPolicyTrainingConfig:
    world_model_path: str = "models/world_model_mujoco_pendulum.pt"
    iterations: int = 800
    batch_size: int = 256
    horizon: int = 32
    hidden: int = 64
    learning_rate: float = 1e-3
    seed: int = 0
    device: str = "auto"
    state_bounds: tuple[float, float, float, float] = (0.15, 0.5, 0.15, 1.0)
    state_weights: tuple[float, float, float, float] = (5.0, 0.5, 20.0, 2.0)
    action_weight: float = 1.0
    terminal_scale: float = 5.0


def train_world_model_policy(
    config: WorldModelPolicyTrainingConfig | None = None,
    *,
    out_path: str | Path = "models/world_model_policy_mujoco_pendulum.pt",
) -> dict[str, Any]:
    """Train a tanh MLP policy by backpropagating through the learned dynamics model."""
    config = config or WorldModelPolicyTrainingConfig()
    if min(config.iterations, config.batch_size, config.horizon, config.hidden) < 1:
        raise ValueError("iterations, batch_size, horizon and hidden must be positive")
    if len(config.state_bounds) != 4 or any(b <= 0 for b in config.state_bounds):
        raise ValueError("state_bounds must contain four positive values")
    device = resolve_device(config.device)
    started = time.time()
    dynamics, checkpoint = load_world_model(config.world_model_path, device=str(device))
    for parameter in dynamics.parameters():
        parameter.requires_grad_(False)
    state_mean = checkpoint["state_mean"].to(device).reshape(1, 4)
    state_std = checkpoint["state_std"].to(device).reshape(1, 4)
    action_mean = checkpoint["action_mean"].to(device).reshape(1, 1)
    action_std = checkpoint["action_std"].to(device).reshape(1, 1)
    state_weights = torch.tensor(config.state_weights, dtype=torch.float32, device=device)

    torch.manual_seed(config.seed)
    policy = PolicyMLP(input_dim=4, hidden=config.hidden, output_dim=1).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    bounds = torch.tensor(config.state_bounds, dtype=torch.float32, device=device)
    models = list(dynamics.models)

    def sample_states(n: int) -> torch.Tensor:
        return (torch.rand(n, 4, device=device) * 2.0 - 1.0) * bounds

    final_loss = float("nan")
    for _ in range(config.iterations):
        s0 = sample_states(config.batch_size)
        state_norm = (s0 - state_mean) / state_std
        total_cost = torch.zeros(config.batch_size, device=device)
        raw = s0
        for _step in range(config.horizon):
            action = policy(state_norm)
            action_norm = (action - action_mean) / action_std
            x = torch.cat([state_norm, action_norm], dim=-1)
            delta = torch.stack([model(x) for model in models], dim=0).mean(dim=0)
            state_norm = state_norm + delta
            raw = state_norm * state_std + state_mean
            total_cost = total_cost + (raw * raw * state_weights).sum(dim=-1) + config.action_weight * action[:, 0] ** 2
        total_cost = total_cost + config.terminal_scale * (raw * raw * state_weights).sum(dim=-1)
        loss = total_cost.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    payload = {
        "policy_state_dict": {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
        "policy_hidden": int(config.hidden),
        "state_mean": state_mean.detach().cpu().reshape(-1).clone(),
        "state_std": state_std.detach().cpu().reshape(-1).clone(),
        "world_model_path": str(config.world_model_path),
        "training_config": asdict(config),
        "final_loss": final_loss,
        "iterations": int(config.iterations),
        "created_utc": utc_now(),
        "device": str(device),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    return {
        "out_path": str(out),
        "final_loss": final_loss,
        "iterations": config.iterations,
        "seconds": round(time.time() - started, 2),
        "device": str(device),
    }


class WorldModelPolicy(Policy):
    """MLP policy trained inside the learned dynamics model; acts on raw 4-D observations."""

    def __init__(self, model_path: str | Path, *, device: str = "auto", name: str = "world_model") -> None:
        self.device = resolve_device(device)
        payload = torch.load(Path(model_path), map_location="cpu", weights_only=True)
        policy = PolicyMLP(input_dim=4, hidden=int(payload["policy_hidden"]), output_dim=1).to(self.device)
        policy.load_state_dict(payload["policy_state_dict"])
        policy.eval()
        self._policy = policy
        self._state_mean = payload["state_mean"].to(self.device).reshape(1, 4)
        self._state_std = payload["state_std"].to(self.device).reshape(1, 4)
        self.name = name

    def act(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32).reshape(-1)
        if obs.shape != (4,) or not np.all(np.isfinite(obs)):
            raise ValueError("WorldModelPolicy expects a finite 4-D observation")
        with torch.inference_mode():
            state = torch.as_tensor(obs, device=self.device).reshape(1, 4)
            action = self._policy((state - self._state_mean) / self._state_std)
            value = float(action[0, 0].item())
        return np.array([float(np.clip(value, -1.0, 1.0))], dtype=float)
