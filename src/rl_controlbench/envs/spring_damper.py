"""Mass-spring-damper plant with force input and parameter uncertainty."""
from __future__ import annotations

import numpy as np

from .base import ControlEnv


class SpringDamperEnv(ControlEnv):
    env_id = "spring_damper"
    state_names = ("position_m", "velocity_mps")
    control_unit = "N"

    def __init__(
        self,
        *,
        mass: float = 1.0,
        stiffness: float = 4.0,
        damping: float = 0.6,
        u_max: float = 20.0,
        target: float = 0.0,
        initial_state: tuple[float, float] = (1.0, 0.0),
        **kwargs,
    ) -> None:
        super().__init__(target=target, initial_state=initial_state, **kwargs)
        self._base_parameters = {
            "mass": float(mass),
            "stiffness": float(stiffness),
            "damping": float(damping),
            "u_max": float(u_max),
        }
        self._validate_parameters(self._base_parameters)
        self.params = dict(self._base_parameters)

    def default_parameters(self) -> dict[str, float]:
        return {"mass": 1.0, "stiffness": 4.0, "damping": 0.6, "u_max": 20.0}

    def _validate_parameters(self, params):
        super()._validate_parameters(params)
        if params["mass"] <= 0 or params["stiffness"] <= 0 or params["u_max"] <= 0:
            raise ValueError("mass, stiffness and u_max must be positive")
        if params["damping"] < 0:
            raise ValueError("damping must be non-negative")

    def equilibrium_control(self) -> float:
        return float(self.params["stiffness"] * self.target / self.params["u_max"])

    def linearize(self) -> tuple[np.ndarray, np.ndarray]:
        m = self.params["mass"]
        k = self.params["stiffness"]
        c = self.params["damping"]
        a_matrix = np.array([[0.0, 1.0], [-k / m, -c / m]])
        b_matrix = np.array([[0.0], [self.params["u_max"] / m]])
        return a_matrix, b_matrix

    def _integrate(self, state: np.ndarray, action_norm: float, dt: float) -> np.ndarray:
        m, k, c = self.params["mass"], self.params["stiffness"], self.params["damping"]
        force = action_norm * self.params["u_max"]
        x, v = float(state[0]), float(state[1])
        h = dt / 4.0
        for _ in range(4):
            k1x, k1v = v, (-k * x - c * v + force) / m
            x2, v2 = x + 0.5 * h * k1x, v + 0.5 * h * k1v
            k2x, k2v = v2, (-k * x2 - c * v2 + force) / m
            x3, v3 = x + 0.5 * h * k2x, v + 0.5 * h * k2v
            k3x, k3v = v3, (-k * x3 - c * v3 + force) / m
            x4, v4 = x + h * k3x, v + h * k3v
            k4x, k4v = v4, (-k * x4 - c * v4 + force) / m
            x += (h / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
            v += (h / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        return np.array([x, v], dtype=float)

    def default_pid_params(self) -> dict[str, float]:
        return {"kp": 2.0, "ki": 0.1, "kd": 0.5, "integral_limit": 1.0}

    def default_lqr_weights(self) -> dict[str, object]:
        return {"q": [10.0, 1.0], "r": 1.0}
