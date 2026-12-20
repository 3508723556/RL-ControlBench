"""Nonlinear inverted pendulum on a torque-driven pivot."""
from __future__ import annotations

import numpy as np

from .base import ControlEnv


class InvertedPendulumEnv(ControlEnv):
    env_id = "inverted_pendulum"
    state_names = ("angle_rad", "angular_velocity_radps")
    control_unit = "N*m"

    def __init__(
        self,
        *,
        mass: float = 0.5,
        length: float = 0.5,
        gravity: float = 9.81,
        damping: float = 0.05,
        u_max: float = 2.0,
        target: float = 0.0,
        initial_state: tuple[float, float] = (0.25, 0.0),
        **kwargs,
    ) -> None:
        kwargs.setdefault("horizon_s", 5.0)
        kwargs.setdefault("tolerance", 0.05)
        super().__init__(target=target, initial_state=initial_state, **kwargs)
        if self.target != 0.0:
            raise ValueError("InvertedPendulumEnv only supports the upright target 0.0")
        self._base_parameters = {
            "mass": float(mass),
            "length": float(length),
            "gravity": float(gravity),
            "damping": float(damping),
            "u_max": float(u_max),
        }
        self._validate_parameters(self._base_parameters)
        self.params = dict(self._base_parameters)

    def default_parameters(self) -> dict[str, float]:
        return {
            "mass": 0.5,
            "length": 0.5,
            "gravity": 9.81,
            "damping": 0.05,
            "u_max": 2.0,
        }

    def _validate_parameters(self, params):
        super()._validate_parameters(params)
        for name in ("mass", "length", "gravity", "u_max"):
            if params[name] <= 0:
                raise ValueError(f"{name} must be positive")
        if params["damping"] < 0:
            raise ValueError("damping must be non-negative")

    def tracking_error(self, state: np.ndarray) -> float:
        raw = float(state[0]) - self.target
        return float((raw + np.pi) % (2.0 * np.pi) - np.pi)

    def is_fallen(self, state: np.ndarray) -> bool:
        return abs(self.tracking_error(state)) > np.pi / 2.0

    def linearize(self) -> tuple[np.ndarray, np.ndarray]:
        m, l, g, b = (
            self.params["mass"],
            self.params["length"],
            self.params["gravity"],
            self.params["damping"],
        )
        inertia = m * l * l
        a_matrix = np.array([[0.0, 1.0], [g / l, -b / inertia]])
        b_matrix = np.array([[0.0], [self.params["u_max"] / inertia]])
        return a_matrix, b_matrix

    def _integrate(self, state: np.ndarray, action_norm: float, dt: float) -> np.ndarray:
        m, l, g, b = (
            self.params["mass"],
            self.params["length"],
            self.params["gravity"],
            self.params["damping"],
        )
        inertia = m * l * l
        torque = action_norm * self.params["u_max"]
        theta, omega = float(state[0]), float(state[1])
        h = dt / 4.0
        for _ in range(4):
            k1t, k1w = omega, (m * g * l * np.sin(theta) - b * omega + torque) / inertia
            t2, w2 = theta + 0.5 * h * k1t, omega + 0.5 * h * k1w
            k2t, k2w = w2, (m * g * l * np.sin(t2) - b * w2 + torque) / inertia
            t3, w3 = theta + 0.5 * h * k2t, omega + 0.5 * h * k2w
            k3t, k3w = w3, (m * g * l * np.sin(t3) - b * w3 + torque) / inertia
            t4, w4 = theta + h * k3t, omega + h * k3w
            k4t, k4w = w4, (m * g * l * np.sin(t4) - b * w4 + torque) / inertia
            theta += (h / 6.0) * (k1t + 2 * k2t + 2 * k3t + k4t)
            omega += (h / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)
        return np.array([theta, omega], dtype=float)

    def default_pid_params(self) -> dict[str, float]:
        return {"kp": 20.0, "ki": 0.0, "kd": 3.0, "integral_limit": 1.0}

    def default_lqr_weights(self) -> dict[str, object]:
        return {"q": [10.0, 1.0], "r": 0.5}
