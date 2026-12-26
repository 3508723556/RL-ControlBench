"""Base class for deterministic control plants with a Gymnasium-compatible API."""
from __future__ import annotations

from typing import Any, Mapping

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class ControlEnv(gym.Env[np.ndarray, np.ndarray]):
    """A fixed-horizon, one-dimensional control plant.

    Observations are always ``[tracking_error, rate]``. Actions are normalized to
    ``[-1, 1]`` and mapped to physical units by the plant actuator limit ``u_max``.
    """

    metadata = {"render_modes": []}
    env_id = "base"
    state_names = ("error", "rate")
    control_unit = "normalized"

    def __init__(
        self,
        *,
        dt: float = 0.05,
        horizon_s: float = 4.0,
        target: float = 1.0,
        initial_state: tuple[float, float] = (0.0, 0.0),
        initial_state_std: tuple[float, float] = (0.0, 0.0),
        tolerance: float = 0.02,
        settle_dwell_s: float = 0.5,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if dt <= 0 or horizon_s <= 0:
            raise ValueError("dt and horizon_s must be positive")
        self.dt = float(dt)
        self.n_steps = int(round(float(horizon_s) / self.dt))
        if self.n_steps < 1:
            raise ValueError("horizon_s must contain at least one step")
        self.horizon_s = self.n_steps * self.dt
        self.target = float(target)
        self.initial_state = np.asarray(initial_state, dtype=float)
        if self.initial_state.shape != (2,) or not np.all(np.isfinite(self.initial_state)):
            raise ValueError("initial_state must contain two finite numbers")
        self.initial_state_std = np.asarray(initial_state_std, dtype=float)
        if (self.initial_state_std.shape != (2,)
                or not np.isfinite(self.initial_state_std).all()
                or (self.initial_state_std < 0).any()):
            raise ValueError("initial_state_std must contain two finite non-negative numbers")
        self.tolerance = float(tolerance)
        if self.tolerance <= 0 or settle_dwell_s < 0:
            raise ValueError("tolerance must be positive and settle_dwell_s non-negative")
        self.settle_dwell_s = float(settle_dwell_s)
        self.render_mode = render_mode

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32
        )
        self._base_parameters = self.default_parameters()
        self.params = dict(self._base_parameters)
        self._validate_parameters(self.params)
        self._state = self.initial_state.copy()
        self._step_count = 0
        self.last_control = 0.0
        self.diverged = False
        self._rng = np.random.default_rng()

    @property
    def randomized_reset(self) -> bool:
        return bool(self.initial_state_std.any())

    @property
    def state_dim(self) -> int:
        return 2

    def default_parameters(self) -> dict[str, float]:
        raise NotImplementedError

    def _validate_parameters(self, params: Mapping[str, float]) -> None:
        unknown = set(params) - set(self._base_parameters)
        if unknown:
            raise ValueError(f"Unknown parameters for {self.env_id}: {sorted(unknown)}")
        for name, value in params.items():
            if not np.isfinite(float(value)):
                raise ValueError(f"Parameter {name!r} must be finite")

    def parameters(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.params.items()}

    def base_parameters(self) -> dict[str, float]:
        return {k: float(v) for k, v in self._base_parameters.items()}

    def set_parameters(self, params: Mapping[str, float]) -> None:
        merged = dict(self._base_parameters)
        merged.update({k: float(v) for k, v in params.items()})
        self._validate_parameters(merged)
        self.params = merged

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._state = self.initial_state.copy()
        if self.randomized_reset:
            self._state += self._rng.normal(0.0, self.initial_state_std)
        self._step_count = 0
        self.last_control = 0.0
        self.diverged = False
        error = self.tracking_error(self._state)
        obs = np.array([error, self._state[1]], dtype=np.float32)
        info = {
            "time": 0.0,
            "state": self._state.copy(),
            "error": float(error),
            "control": 0.0,
        }
        return obs, info

    def tracking_error(self, state: np.ndarray) -> float:
        return float(state[0] - self.target)

    def equilibrium_control(self) -> float:
        """Normalized feed-forward action that holds the target equilibrium."""
        return 0.0

    def linearize(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(A, B)`` for error-state dynamics with normalized action."""
        raise NotImplementedError

    def is_fallen(self, state: np.ndarray) -> bool:
        return False

    def reward_weights(self) -> tuple[float, float, float]:
        return 1.0, 0.1, 0.001

    def _integrate(self, state: np.ndarray, action_norm: float, dt: float) -> np.ndarray:
        raise NotImplementedError

    def step(self, action: np.ndarray):
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.shape != (1,) or not np.all(np.isfinite(a)):
            raise ValueError("action must be a finite scalar or shape-(1,) array")
        a_norm = float(np.clip(a[0], -1.0, 1.0))
        if not self.diverged:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                state = self._integrate(self._state, a_norm, self.dt)
            if not np.all(np.isfinite(state)):
                self.diverged = True
            else:
                self._state = state
        self.last_control = a_norm * float(self.params["u_max"])
        self._step_count += 1

        if self.diverged:
            error = float("nan")
            rate = float("nan")
            cost = 1e6 * self.dt
        else:
            error = self.tracking_error(self._state)
            rate = float(self._state[1])
            w_e, w_r, w_u = self.reward_weights()
            cost = self.dt * (w_e * error**2 + w_r * rate**2 + w_u * a_norm**2)
        obs = np.array([error, rate], dtype=np.float32)
        info = {
            "time": self._step_count * self.dt,
            "state": self._state.copy(),
            "error": float(error),
            "rate": float(rate),
            "control": self.last_control,
            "action": a_norm,
            "fell": bool(self.is_fallen(self._state)) if not self.diverged else True,
            "diverged": bool(self.diverged),
        }
        return obs, -float(cost), False, self._step_count >= self.n_steps, info
