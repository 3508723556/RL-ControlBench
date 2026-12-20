"""Double integrator plant with force input and uncertain payload mass."""
from __future__ import annotations

import numpy as np

from .base import ControlEnv


class DoubleIntegratorEnv(ControlEnv):
    env_id = "double_integrator"
    state_names = ("position_m", "velocity_mps")
    control_unit = "N"

    def __init__(self, *, mass: float = 1.0, u_max: float = 6.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self._base_parameters = {"mass": float(mass), "u_max": float(u_max)}
        self._validate_parameters(self._base_parameters)
        self.params = dict(self._base_parameters)

    def default_parameters(self) -> dict[str, float]:
        return {"mass": 1.0, "u_max": 6.0}

    def _validate_parameters(self, params):
        super()._validate_parameters(params)
        if params["mass"] <= 0 or params["u_max"] <= 0:
            raise ValueError("mass and u_max must be positive")

    def _integrate(self, state: np.ndarray, action_norm: float, dt: float) -> np.ndarray:
        acceleration = action_norm * self.params["u_max"] / self.params["mass"]
        x = state[0] + state[1] * dt + 0.5 * acceleration * dt * dt
        v = state[1] + acceleration * dt
        return np.array([x, v], dtype=float)

    def linearize(self) -> tuple[np.ndarray, np.ndarray]:
        a_matrix = np.array([[0.0, 1.0], [0.0, 0.0]])
        b_matrix = np.array([[0.0], [self.params["u_max"] / self.params["mass"]]])
        return a_matrix, b_matrix

    def reward_weights(self) -> tuple[float, float, float]:
        return 1.0, 0.018, 0.001

    def default_pid_params(self) -> dict[str, float]:
        return {"kp": 12.0, "ki": 0.2, "kd": 5.0, "integral_limit": 1.0}

    def default_lqr_weights(self) -> dict[str, object]:
        return {"q": [10.0, 1.0], "r": 0.2}
