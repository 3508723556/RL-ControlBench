"""Immutable specifications for robustness conditions."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import numpy as np

DISTURBANCE_KINDS = ("none", "constant", "sine", "impulse")


@dataclass(frozen=True)
class DisturbanceSpec:
    """Input-channel disturbance in normalized actuator units."""

    kind: str = "none"
    amplitude: float = 0.0
    frequency_hz: float = 0.5
    start_s: float = 0.0
    duration_s: float | None = None
    phase_rad: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in DISTURBANCE_KINDS:
            raise ValueError(f"disturbance.kind must be one of {DISTURBANCE_KINDS}")
        if not math.isfinite(self.amplitude):
            raise ValueError("disturbance.amplitude must be finite")
        if self.frequency_hz <= 0 or not math.isfinite(self.frequency_hz):
            raise ValueError("disturbance.frequency_hz must be positive")
        if self.start_s < 0:
            raise ValueError("disturbance.start_s must be non-negative")
        if self.duration_s is not None and self.duration_s < 0:
            raise ValueError("disturbance.duration_s must be non-negative")
        if self.kind == "impulse" and self.duration_s is None:
            raise ValueError("impulse disturbance requires duration_s")

    def value_at(self, t: float) -> float:
        if self.kind == "none" or self.amplitude == 0.0:
            return 0.0
        end = None if self.duration_s is None else self.start_s + self.duration_s
        if t < self.start_s or (end is not None and t >= end):
            return 0.0
        if self.kind in ("constant", "impulse"):
            return float(self.amplitude)
        phase = 2.0 * math.pi * self.frequency_hz * (t - self.start_s) + self.phase_rad
        return float(self.amplitude * math.sin(phase))


@dataclass(frozen=True)
class ConditionSpec:
    """One evaluation condition combining delay, noise, perturbation and disturbance."""

    name: str = "nominal"
    delay_steps: int = 0
    delay_jitter: int = 0
    obs_noise_std: float = 0.0
    action_noise_std: float = 0.0
    disturbance: DisturbanceSpec = field(default_factory=DisturbanceSpec)
    perturbation: dict[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.delay_steps, int) or self.delay_steps < 0:
            raise ValueError("delay_steps must be a non-negative integer")
        if not isinstance(self.delay_jitter, int) or self.delay_jitter < 0:
            raise ValueError("delay_jitter must be a non-negative integer")
        for name in ("obs_noise_std", "action_noise_std"):
            value = getattr(self, name)
            if value < 0 or not math.isfinite(value):
                raise ValueError(f"{name} must be finite and non-negative")
        normalized: dict[str, tuple[float, float]] = {}
        for name, bounds in self.perturbation.items():
            if isinstance(bounds, (int, float)) and not isinstance(bounds, bool):
                low, high = float(bounds), float(bounds)
            else:
                low, high = float(bounds[0]), float(bounds[1])
            if low <= 0 or high <= 0 or low > high:
                raise ValueError(
                    f"perturbation {name!r} must satisfy 0 < low <= high, got {bounds}"
                )
            normalized[str(name)] = (low, high)
        object.__setattr__(self, "perturbation", normalized)

    @property
    def randomized(self) -> bool:
        return (
            self.delay_jitter > 0 or self.obs_noise_std > 0 or self.action_noise_std > 0
            or any(high > low for low, high in self.perturbation.values())
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "delay_steps": int(self.delay_steps),
            "delay_jitter": int(self.delay_jitter),
            "obs_noise_std": float(self.obs_noise_std),
            "action_noise_std": float(self.action_noise_std),
            "disturbance": asdict(self.disturbance),
            "perturbation": {k: [float(v[0]), float(v[1])] for k, v in self.perturbation.items()},
        }


def _parse_perturbation(raw: Mapping[str, Any] | None) -> dict[str, tuple[float, float]]:
    result: dict[str, tuple[float, float]] = {}
    for name, value in (raw or {}).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            bounds = (float(value), float(value))
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            bounds = (float(value[0]), float(value[1]))
        else:
            raise ValueError(
                f"perturbation {name!r} must be a number or a [low, high] pair"
            )
        result[str(name)] = bounds
    return result


def condition_from_dict(data: Mapping[str, Any], name: str | None = None) -> ConditionSpec:
    allowed = {
        "name", "delay_steps", "delay_jitter", "obs_noise_std", "action_noise_std",
        "disturbance", "perturbation",
    }
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown condition fields: {sorted(unknown)}")
    dist_raw = data.get("disturbance") or {}
    if isinstance(dist_raw, DisturbanceSpec):
        disturbance = dist_raw
    else:
        disturbance = DisturbanceSpec(**dist_raw)
    return ConditionSpec(
        name=str(name or data.get("name", "nominal")),
        delay_steps=int(data.get("delay_steps", 0)),
        delay_jitter=int(data.get("delay_jitter", 0)),
        obs_noise_std=float(data.get("obs_noise_std", 0.0)),
        action_noise_std=float(data.get("action_noise_std", 0.0)),
        disturbance=disturbance,
        perturbation=_parse_perturbation(data.get("perturbation")),
    )


def summarize_factor(key: str, value: Any) -> float | str:
    """Return a compact, JSON/CSV-friendly sweep value."""
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)
    return str(value)
