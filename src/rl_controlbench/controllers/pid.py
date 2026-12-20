"""PID controller with conditional-integration anti-windup."""
from __future__ import annotations

import numpy as np

from .base import Policy


class PIDController(Policy):
    """PID law on ``(error, rate)`` observations.

    Gains map observation units directly to normalized actuator units ``[-1, 1]``.
    The derivative term uses the measured rate to avoid numerical differentiation.
    """

    def __init__(
        self,
        *,
        kp: float,
        ki: float = 0.0,
        kd: float = 0.0,
        dt: float = 0.05,
        output_limit: float = 1.0,
        integral_limit: float = 2.0,
        name: str = "pid",
    ) -> None:
        for label, value in (("kp", kp), ("ki", ki), ("kd", kd), ("dt", dt)):
            if not np.isfinite(value):
                raise ValueError(f"{label} must be finite")
        if dt <= 0 or output_limit <= 0 or integral_limit < 0:
            raise ValueError("dt and output_limit must be positive; integral_limit >= 0")
        self.kp, self.ki, self.kd = float(kp), float(ki), float(kd)
        self.dt = float(dt)
        self.output_limit = float(output_limit)
        self.integral_limit = float(integral_limit)
        self.name = name
        self._integral = 0.0

    def reset(self, *, seed: int | None = None) -> None:
        self._integral = 0.0

    def act(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=float).reshape(-1)
        if obs.size < 2 or not np.all(np.isfinite(obs[:2])):
            raise ValueError("PID expects a finite [error, rate] observation")
        error, rate = float(obs[0]), float(obs[1])
        candidate = self._integral + error * self.dt
        raw = -(self.kp * error + self.ki * candidate + self.kd * rate)
        saturating_high = raw > self.output_limit and error < 0 and self.ki != 0
        saturating_low = raw < -self.output_limit and error > 0 and self.ki != 0
        if not (saturating_high or saturating_low):
            self._integral = float(
                np.clip(candidate, -self.integral_limit, self.integral_limit)
            )
        u = -(self.kp * error + self.ki * self._integral + self.kd * rate)
        return np.array([float(np.clip(u, -self.output_limit, self.output_limit))])
