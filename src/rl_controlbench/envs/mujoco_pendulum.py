"""MuJoCo-backed inverted cart-pole adapter (optional dependency)."""
from __future__ import annotations

from typing import Any, Mapping

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class MuJoCoInvertedPendulumEnv(gym.Env[np.ndarray, np.ndarray]):
    """Gymnasium MuJoCo ``InvertedPendulum-v5`` adapted to RL-ControlBench.

    Observation order is ``[cart_error, cart_velocity, pole_angle, pole_velocity]``
    so the first two channels follow the platform-wide ``[error, rate]`` convention.
    Actions are normalized to ``[-1, 1]`` and mapped to physical force by ``u_max``.
    The episode always runs for the configured horizon; a fallen pole is recorded in
    ``info["fell"]`` instead of truncating the trajectory.
    """

    env_id = "mujoco_inverted_pendulum"
    state_names = ("cart_error_m", "cart_velocity_mps", "pole_angle_rad", "pole_velocity_radps")
    control_unit = "N"
    metadata = {"render_modes": []}

    @property
    def randomized_reset(self) -> bool:
        return self.reset_noise_scale > 0

    def __init__(
        self,
        *,
        dt: float | None = None,
        horizon_s: float = 5.0,
        target: float = 0.0,
        tolerance: float = 0.05,
        settle_dwell_s: float = 0.5,
        reset_noise_scale: float = 0.1,
        fall_angle_rad: float = 0.2,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        try:
            from gymnasium.envs.mujoco.inverted_pendulum_v5 import InvertedPendulumEnv
        except Exception as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "MuJoCo is required for 'mujoco_inverted_pendulum'. "
                "Install optional dependencies with: pip install -e '.[mujoco]'"
            ) from exc
        if horizon_s <= 0 or tolerance <= 0 or settle_dwell_s < 0:
            raise ValueError("horizon_s and tolerance must be positive; settle_dwell_s >= 0")
        if reset_noise_scale < 0 or fall_angle_rad <= 0:
            raise ValueError("reset_noise_scale >= 0 and fall_angle_rad > 0 required")
        self._raw = InvertedPendulumEnv(
            reset_noise_scale=float(reset_noise_scale), render_mode=None
        )
        self.dt = float(self._raw.dt)
        if dt is not None and abs(float(dt) - self.dt) > 1e-12:
            raise ValueError(f"MuJoCo InvertedPendulum uses fixed dt={self.dt}; got dt={dt}")
        self.n_steps = int(round(float(horizon_s) / self.dt))
        if self.n_steps < 1:
            raise ValueError("horizon_s must contain at least one step")
        self.horizon_s = self.n_steps * self.dt
        self.target = float(target)
        self.tolerance = float(tolerance)
        self.settle_dwell_s = float(settle_dwell_s)
        self.reset_noise_scale = float(reset_noise_scale)
        self.fall_angle_rad = float(fall_angle_rad)
        self.render_mode = render_mode

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        model = self._raw.model
        names = [model.body(i).name for i in range(model.nbody)]
        self._cart_id = names.index("cart")
        self._pole_id = names.index("pole")
        self._gear = float(model.actuator_gear[0, 0])
        ctrl_limit = float(np.max(np.abs(model.actuator_ctrlrange[0])))
        self._nominal_u_max = self._gear * ctrl_limit
        self._base_body_mass = model.body_mass.copy()
        self._base_body_inertia = model.body_inertia.copy()
        self._base_dof_damping = model.dof_damping.copy()
        self._base_parameters = {
            "mass": 1.0,
            "damping": 1.0,
            "u_max": float(self._nominal_u_max),
        }
        self.params = dict(self._base_parameters)
        self._step_count = 0
        self.last_control = 0.0
        self.diverged = False
        self._fell = False

    def default_parameters(self) -> dict[str, float]:
        return {"mass": 1.0, "damping": 1.0, "u_max": float(self._nominal_u_max)}

    def parameters(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.params.items()}

    def base_parameters(self) -> dict[str, float]:
        return {k: float(v) for k, v in self._base_parameters.items()}

    def set_parameters(self, params: Mapping[str, float]) -> None:
        unknown = set(params) - set(self._base_parameters)
        if unknown:
            raise ValueError(f"Unknown parameters for {self.env_id}: {sorted(unknown)}")
        merged = dict(self._base_parameters)
        merged.update({k: float(v) for k, v in params.items()})
        if merged["mass"] <= 0 or merged["u_max"] <= 0 or merged["damping"] < 0:
            raise ValueError("mass and u_max must be positive; damping must be non-negative")
        model = self._raw.model
        for body_id in (self._cart_id, self._pole_id):
            model.body_mass[body_id] = self._base_body_mass[body_id] * merged["mass"]
            model.body_inertia[body_id] = self._base_body_inertia[body_id] * merged["mass"]
        model.dof_damping[:] = self._base_dof_damping * merged["damping"]
        self.params = merged

    def _convert_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        x, theta, vx, omega = np.asarray(raw_obs, dtype=float).reshape(4)
        return np.array([x - self.target, vx, theta, omega], dtype=float)

    def tracking_error(self, state: np.ndarray) -> float:
        return float(np.asarray(state, dtype=float).reshape(-1)[0])

    def is_fallen(self, state: np.ndarray) -> bool:
        return abs(float(np.asarray(state, dtype=float).reshape(-1)[2])) > self.fall_angle_rad

    def equilibrium_control(self) -> float:
        return 0.0

    def default_pid_params(self) -> dict[str, float]:
        return {"kp": 1.0, "ki": 0.0, "kd": 0.2, "integral_limit": 1.0}

    def default_lqr_weights(self) -> dict[str, object]:
        return {"q": [5.0, 0.5, 20.0, 2.0], "r": 10.0}

    def linearize(self) -> tuple[np.ndarray, np.ndarray]:
        """Continuous-time linearization about ``cart_error=0, upright``."""
        model = self._raw.model
        cart_mass = float(self._base_body_mass[self._cart_id])
        pole_mass = float(self._base_body_mass[self._pole_id])
        length = abs(float(model.body_ipos[self._pole_id, 2]))
        inertia = float(self._base_body_inertia[self._pole_id, 1])
        cart_damping = float(self._base_dof_damping[0])
        pole_damping = float(self._base_dof_damping[1])
        gravity = float(abs(model.opt.gravity[2]))
        mass_matrix = np.array(
            [[cart_mass + pole_mass, pole_mass * length],
             [pole_mass * length, inertia + pole_mass * length**2]]
        )
        inv_mass = np.linalg.inv(mass_matrix)
        stiffness = np.array([[0.0, 0.0], [0.0, -pole_mass * gravity * length]])
        damping = np.diag([cart_damping, pole_damping])
        a_matrix = np.zeros((4, 4))
        a_matrix[0, 1] = 1.0
        a_matrix[2, 3] = 1.0
        stiffness_effect = -inv_mass @ stiffness
        damping_effect = -inv_mass @ damping
        a_matrix[1, 0], a_matrix[1, 2] = stiffness_effect[0]
        a_matrix[3, 0], a_matrix[3, 2] = stiffness_effect[1]
        a_matrix[1, 1], a_matrix[1, 3] = damping_effect[0]
        a_matrix[3, 1], a_matrix[3, 3] = damping_effect[1]
        b_matrix = np.zeros((4, 1))
        force_effect = inv_mass @ np.array([self._nominal_u_max, 0.0])
        b_matrix[1, 0], b_matrix[3, 0] = force_effect[0], force_effect[1]
        return a_matrix, b_matrix

    def _stage_cost(self, obs: np.ndarray, action_norm: float) -> float:
        error, cart_v, theta, omega = obs
        return self.dt * (
            error**2 + 0.05 * cart_v**2 + 25.0 * theta**2 + 0.5 * omega**2
            + 0.001 * action_norm**2
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        raw_obs, _ = self._raw.reset(seed=seed)
        obs = self._convert_obs(raw_obs)
        self._step_count = 0
        self.last_control = 0.0
        self.diverged = False
        self._fell = False
        info = {
            "time": 0.0,
            "state": obs.copy(),
            "error": float(obs[0]),
            "rate": float(obs[1]),
            "control": 0.0,
        }
        return obs.astype(np.float32), info

    def step(self, action: np.ndarray):
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.shape != (1,) or not np.all(np.isfinite(a)):
            raise ValueError("action must be a finite scalar or shape-(1,) array")
        action_norm = float(np.clip(a[0], -1.0, 1.0))
        force = action_norm * self.params["u_max"]
        ctrl = force / self._gear
        raw_action = np.array([ctrl], dtype=np.float32)
        raw_obs, _raw_reward, _raw_term, _raw_trunc, _raw_info = self._raw.step(raw_action)
        raw_obs = np.asarray(raw_obs, dtype=float).reshape(4)
        self._step_count += 1
        self.last_control = force
        obs = self._convert_obs(raw_obs)
        if not np.all(np.isfinite(obs)):
            self.diverged = True
            self._fell = True
        else:
            self._fell = bool(self._fell or self.is_fallen(obs))
        reward = -self._stage_cost(obs, action_norm) if not self.diverged else -1e6 * self.dt
        info = {
            "time": self._step_count * self.dt,
            "state": obs.copy(),
            "error": float(obs[0]) if not self.diverged else float("nan"),
            "rate": float(obs[1]) if not self.diverged else float("nan"),
            "control": self.last_control,
            "action": action_norm,
            "fell": bool(self._fell),
            "diverged": bool(self.diverged),
        }
        truncated = self._step_count >= self.n_steps
        return obs.astype(np.float32), float(reward), False, truncated, info

    def render(self):
        raise NotImplementedError("Rendering is disabled in headless evaluation")

    def close(self) -> None:
        self._raw.close()
