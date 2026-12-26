"""Policy protocol shared by classical controllers and learned policies."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np


class Policy(ABC):
    name: str = "policy"
    # Stochastic policies should use reset(seed=...) to initialize their RNG.
    stochastic: bool = False

    def reset(self, *, seed: int | None = None) -> None:
        """Reset any internal state before an episode (stateless policies are no-ops)."""
        return None

    @abstractmethod
    def act(self, observation: np.ndarray) -> np.ndarray:
        """Return a shape-(1,) action in normalized actuator units."""


class CallablePolicy(Policy):
    def __init__(self, fn: Callable[[np.ndarray], object], name: str = "callable") -> None:
        self.fn = fn
        self.name = name

    def act(self, observation: np.ndarray) -> np.ndarray:
        result = np.asarray(self.fn(np.asarray(observation, dtype=float)), dtype=float).reshape(-1)
        if result.shape != (1,) or not np.all(np.isfinite(result)):
            raise ValueError("policy must return one finite scalar action")
        return result
