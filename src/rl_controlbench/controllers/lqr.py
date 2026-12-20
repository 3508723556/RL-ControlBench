"""Linear-quadratic regulator for the plant linearization."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import solve_continuous_are

from .base import Policy


class LQRController(Policy):
    def __init__(
        self,
        *,
        a_matrix: np.ndarray,
        b_matrix: np.ndarray,
        q: Sequence[float],
        r: float,
        u_eq: float = 0.0,
        output_limit: float = 1.0,
        name: str = "lqr",
    ) -> None:
        a = np.asarray(a_matrix, dtype=float)
        b = np.asarray(b_matrix, dtype=float)
        if a.ndim != 2 or a.shape[0] != a.shape[1] or b.shape != (a.shape[0], 1):
            raise ValueError("LQR expects square A (n, n) and B of shape (n, 1)")
        if r <= 0 or len(q) != a.shape[0] or any(v < 0 for v in q):
            raise ValueError("q must have n non-negative weights and r must be positive")
        self.dimension = int(a.shape[0])
        q_matrix = np.diag(np.asarray(q, dtype=float))
        r_matrix = np.array([[float(r)]])
        try:
            p_matrix = solve_continuous_are(a, b, q_matrix, r_matrix)
        except Exception as exc:  # pragma: no cover - defensive message
            raise ValueError(f"Continuous ARE could not be solved: {exc}") from exc
        self.gain = np.linalg.solve(r_matrix, b.T @ p_matrix).reshape(-1)
        self.u_eq = float(u_eq)
        self.output_limit = float(output_limit)
        self.name = name

    def act(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=float).reshape(-1)
        if obs.size < self.dimension or not np.all(np.isfinite(obs[: self.dimension])):
            raise ValueError(f"LQR expects a finite observation with at least {self.dimension} entries")
        u = self.u_eq - float(self.gain @ obs[: self.dimension])
        return np.array([float(np.clip(u, -self.output_limit, self.output_limit))])
