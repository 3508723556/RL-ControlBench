"""Small tanh MLP policy used by the lightweight CEM baseline."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import Policy


def cem_path(path: str | Path) -> Path:
    """Keep built-in weights relocatable in saved experiment configurations."""
    if str(path) == "builtin:double_integrator":
        return Path(__file__).resolve().parents[1] / "assets" / "cem_double_integrator.npz"
    return Path(path)


class MLPPolicy(Policy):
    """A 2-hidden-1 tanh network: 4 * hidden parameters, flattened row-major."""

    def __init__(self, weights: np.ndarray, *, hidden: int = 4, name: str = "cem") -> None:
        flat = np.asarray(weights, dtype=float).reshape(-1)
        if hidden < 1 or flat.size != 4 * hidden or not np.all(np.isfinite(flat)):
            raise ValueError(f"weights must contain 4 * hidden finite values (hidden={hidden})")
        self.hidden = int(hidden)
        self.name = name
        w1 = flat[: 2 * self.hidden].reshape(self.hidden, 2)
        b1 = flat[2 * self.hidden : 3 * self.hidden]
        w2 = flat[3 * self.hidden :]
        self._w1, self._b1, self._w2 = w1, b1, w2

    def act(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=float).reshape(-1)
        if obs.size < 2 or not np.all(np.isfinite(obs[:2])):
            raise ValueError("MLPPolicy expects a finite [error, rate] observation")
        hidden = np.tanh(self._w1 @ obs[:2] + self._b1)
        out = float(np.tanh(self._w2 @ hidden))
        return np.array([out])

    @classmethod
    def from_file(cls, path: str | Path, *, name: str = "cem") -> "MLPPolicy":
        with np.load(cem_path(path), allow_pickle=False) as data:
            if "weights" not in data:
                raise ValueError(f"{path} does not contain a 'weights' array")
            hidden = int(data["hidden"]) if "hidden" in data else 4
            return cls(data["weights"], hidden=hidden, name=name)

    def to_dict(self) -> dict[str, object]:
        return {"hidden": self.hidden, "weights": np.concatenate(
            [self._w1.reshape(-1), self._b1, self._w2]
        ).tolist()}
