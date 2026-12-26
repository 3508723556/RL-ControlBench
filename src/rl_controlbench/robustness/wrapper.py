"""Composable robustness wrapper for control environments."""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from ..envs.base import ControlEnv
from ..utils import spawn_seeds
from .config import ConditionSpec


class RobustControlEnv(gym.Env[np.ndarray, np.ndarray]):
    """Apply delay, noise, parameter perturbation and disturbance to a plant.

    The disturbance is injected in normalized actuator units before the plant
    maps the action to physical units. Delay is implemented as a zero-initialized
    FIFO queue. Noise and perturbation streams are derived from the episode seed.
    """

    metadata = {"render_modes": []}

    def __init__(
        self, env: ControlEnv, condition: ConditionSpec | None = None,
        *, initial_state_seed: int | None = None,
    ) -> None:
        super().__init__()
        self.env = env
        self.initial_state_seed = initial_state_seed
        self.condition = condition or ConditionSpec()
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self._base_params = env.parameters()
        self._history = np.zeros(self.condition.delay_steps + self.condition.delay_jitter, dtype=float)
        self._obs_rng = np.random.default_rng()
        self._action_rng = np.random.default_rng()
        self._delay_rng = np.random.default_rng()
        self._step_count = 0
        self._perturbation_factors: dict[str, float] = {}
        self._applied_params = dict(self._base_params)

    @property
    def perturbation_factors(self) -> dict[str, float]:
        return dict(self._perturbation_factors)

    @property
    def applied_parameters(self) -> dict[str, float]:
        return dict(self._applied_params)

    def _add_obs_noise(self, obs: np.ndarray) -> np.ndarray:
        std = float(self.condition.obs_noise_std)
        if std == 0.0:
            return np.asarray(obs, dtype=float)
        noise = self._obs_rng.normal(0.0, std, size=obs.shape)
        return np.asarray(obs, dtype=float) + noise

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}
        if "condition" in options:
            self.condition = options["condition"]
        cond = self.condition
        max_delay = cond.delay_steps + cond.delay_jitter
        if max_delay > self.env.n_steps:
            raise ValueError(
                f"delay_steps + delay_jitter = {max_delay} exceeds horizon of {self.env.n_steps} steps"
            )
        if seed is None:
            seed = int(np.random.SeedSequence().entropy % (2**63))
        env_seed, noise_seed, pert_seed = spawn_seeds(int(seed), 3)
        if self.initial_state_seed is not None:
            env_seed = self.initial_state_seed
        obs_seed, action_seed = spawn_seeds(noise_seed, 2)
        _, delay_seed = spawn_seeds(pert_seed, 2)
        self._obs_rng = np.random.default_rng(obs_seed)
        self._action_rng = np.random.default_rng(action_seed)
        self._delay_rng = np.random.default_rng(delay_seed)

        pert_rng = np.random.default_rng(pert_seed)
        factors: dict[str, float] = {}
        params = dict(self._base_params)
        for name, (low, high) in cond.perturbation.items():
            if name not in self._base_params:
                raise ValueError(
                    f"Unknown perturbable parameter {name!r} for {self.env.env_id}; "
                    f"available: {sorted(self._base_params)}"
                )
            factor = float(pert_rng.uniform(low, high)) if high > low else float(low)
            factors[name] = factor
            params[name] = float(self._base_params[name]) * factor
        self.env.set_parameters(params)
        self._applied_params = params
        self._perturbation_factors = factors
        self._history = np.zeros(max_delay, dtype=float)
        self._step_count = 0

        raw_obs, info = self.env.reset(seed=env_seed)
        noisy_obs = self._add_obs_noise(raw_obs)
        payload = dict(info)
        payload.update(
            {
                "true_observation": np.asarray(raw_obs, dtype=float).copy(),
                "observation": np.asarray(noisy_obs, dtype=float).copy(),
                "condition": cond.name,
                "delay_steps": int(cond.delay_steps),
                "delay_jitter": int(cond.delay_jitter),
                "perturbation_factors": dict(factors),
                "applied_parameters": dict(params),
                "disturbance": 0.0,
            }
        )
        return noisy_obs.astype(np.float32), payload

    def step(self, action: np.ndarray):
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.shape != (1,) or not np.all(np.isfinite(a)):
            raise ValueError("action must be a finite scalar or shape-(1,) array")
        a = float(np.clip(a[0], -1.0, 1.0))
        noise_std = float(self.condition.action_noise_std)
        if noise_std > 0.0:
            a = float(np.clip(a + self._action_rng.normal(0.0, noise_std), -1.0, 1.0))
        cond = self.condition
        if self._history.size == 0:
            delay = 0
            delayed = a
        else:
            if cond.delay_jitter == 0:
                delay = int(cond.delay_steps)
            else:
                low = max(0, cond.delay_steps - cond.delay_jitter)
                high = min(self.env.n_steps, cond.delay_steps + cond.delay_jitter)
                delay = int(self._delay_rng.integers(low, high + 1))
            delayed = float(self._history[-delay]) if delay > 0 else a
            self._history[:-1] = self._history[1:]
            self._history[-1] = a
        disturbance = self.condition.disturbance.value_at(self._step_count * self.env.dt)
        applied = float(np.clip(delayed + disturbance, -1.0, 1.0))
        raw_obs, reward, terminated, truncated, info = self.env.step(np.array([applied]))
        self._step_count += 1
        noisy_obs = self._add_obs_noise(raw_obs)
        payload = dict(info)
        payload.update(
            {
                "true_observation": np.asarray(raw_obs, dtype=float).copy(),
                "observation": np.asarray(noisy_obs, dtype=float).copy(),
                "disturbance": float(disturbance),
                "applied_action": float(applied),
                "delayed_action": float(delayed),
                "delay_steps_applied": int(delay),
                "pre_delay_action": float(a),
            }
        )
        return noisy_obs.astype(np.float32), float(reward), terminated, truncated, payload

    def close(self) -> None:
        self.env.close()

    def render(self):
        raise NotImplementedError("Rendering is not available for headless control plants")
