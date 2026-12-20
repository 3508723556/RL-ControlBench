"""Episode-level control performance metrics with explicit definitions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MetricSpec:
    name: str
    label: str
    unit: str
    higher_is_better: bool
    description: str


METRIC_SPECS: tuple[MetricSpec, ...] = (
    MetricSpec("rmse", "RMSE", "task unit", False, "Root-mean-square tracking error over t > 0."),
    MetricSpec("iae", "IAE", "task unit*s", False, "Integral of absolute tracking error."),
    MetricSpec("overshoot_pct", "Overshoot", "%", False, "Peak excursion beyond target relative to the initial deviation."),
    MetricSpec("settling_time_s", "Settling time", "s", False, "First time after which |error| <= tolerance for the dwell window; blank if not settled."),
    MetricSpec("control_energy", "Control energy", "actuator^2*s", False, "Integral of squared physical control input."),
    MetricSpec("control_variation", "Control variation", "actuator", False, "Sum of absolute step-to-step changes in physical control."),
    MetricSpec("max_abs_control", "Peak |control|", "actuator", False, "Maximum absolute physical control input."),
    MetricSpec("final_abs_error", "Final |error|", "task unit", False, "Absolute tracking error at the final sample."),
    MetricSpec("success", "Success rate", "ratio", True, "Settled without falling or diverging."),
    MetricSpec("settled", "Settled rate", "ratio", True, "Reached and held the tolerance band for the dwell window."),
    MetricSpec("fell", "Fall rate", "ratio", False, "Pendulum exceeded 90 degrees from upright."),
    MetricSpec("diverged", "Divergence rate", "ratio", False, "Non-finite state, error, or control occurred."),
)
METRIC_BY_NAME = {spec.name: spec for spec in METRIC_SPECS}

_NAN_METRICS = (
    "rmse", "iae", "overshoot_pct", "settling_time_s", "control_energy",
    "control_variation", "max_abs_control", "final_abs_error",
)


def compute_episode_metrics(
    error: np.ndarray,
    control: np.ndarray,
    *,
    dt: float,
    tolerance: float,
    settle_dwell_s: float,
    fell: bool = False,
    diverged: bool = False,
) -> dict[str, Any]:
    """Compute all benchmark metrics for one episode.

    ``error`` has length ``T + 1`` (including t=0); ``control`` has length ``T``.
    RMSE, IAE and overshoot exclude the initial sample, matching the original
    delay-control prototype. Settling time is NaN when the dwell condition fails.
    """
    error = np.asarray(error, dtype=float).reshape(-1)
    control = np.asarray(control, dtype=float).reshape(-1)
    if error.size < 2:
        raise ValueError("error must contain at least two samples")
    if control.size != error.size - 1:
        raise ValueError("control must contain exactly len(error) - 1 samples")
    n_steps = error.size - 1
    valid_pair = (
        not diverged
        and bool(np.all(np.isfinite(error)))
        and bool(np.all(np.isfinite(control)))
    )
    result: dict[str, Any] = {
        "success": False,
        "settled": False,
        "fell": bool(fell),
        "diverged": bool(diverged or not valid_pair),
    }
    result.update({name: float("nan") for name in _NAN_METRICS})
    if not valid_pair:
        return result

    error_eval = error[1:]
    result["rmse"] = float(np.sqrt(np.mean(error_eval**2)))
    result["iae"] = float(np.sum(np.abs(error_eval)) * dt)

    e0 = float(error[0])
    if abs(e0) > 1e-12:
        direction = -float(np.sign(e0))
        excursion = max(0.0, float(np.max(direction * error_eval)))
        result["overshoot_pct"] = float(100.0 * excursion / abs(e0))
    else:
        result["overshoot_pct"] = 0.0

    outside = np.flatnonzero(np.abs(error) > tolerance + 1e-12)
    settle_idx = int(outside[-1] + 1) if outside.size else 0
    dwell_steps = int(round(settle_dwell_s / dt))
    settled = settle_idx <= n_steps - dwell_steps
    result["settled"] = bool(settled)
    if settled:
        result["settling_time_s"] = float(settle_idx * dt)
    result["success"] = bool(settled and not fell)

    result["control_energy"] = float(np.sum(control**2) * dt)
    if control.size > 1:
        result["control_variation"] = float(np.sum(np.abs(np.diff(control))))
    else:
        result["control_variation"] = float(abs(control[0])) if control.size else 0.0
    result["max_abs_control"] = float(np.max(np.abs(control))) if control.size else 0.0
    result["final_abs_error"] = float(abs(error[-1]))
    return result
