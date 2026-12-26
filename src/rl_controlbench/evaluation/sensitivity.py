"""Rescore each paired rollout under multiple dwell-window error tolerances."""
from __future__ import annotations

from itertools import product
import math

import numpy as np
import pandas as pd

from .aggregation import wilson_interval
from .config import ExperimentConfig


def terminal_window(env, errors: np.ndarray) -> dict:
    """Minimal trace statistic for the same fixed dwell duration as metrics v2."""
    steps = int(round(env.settle_dwell_s / env.dt))
    window = errors[-(steps + 1):]
    valid = len(window) == steps + 1 and np.isfinite(window).all()
    return {
        "dwell_peak_abs_error": float(np.max(np.abs(window))) if valid else np.nan,
        "dwell_steps": steps,
        "dt_s": float(env.dt),
        "base_tolerance": float(env.tolerance),
    }


def _numeric(values, label: str, minimum: int) -> None:
    if (not isinstance(values, (list, tuple)) or len(values) < minimum
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) for x in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"{label} requires at least {minimum} distinct finite numbers")


def validate_grid(config: ExperimentConfig) -> dict[str, tuple[float, float]]:
    """Extract coordinates from actual conditions, independent of label formatting."""
    tolerances = config.output.get("tolerances")
    _numeric(tolerances, "output.tolerances", 1)
    if min(tolerances) <= 0:
        raise ValueError("output.tolerances must be positive")
    factors = config.sweep_factors
    if len(factors) != 2 or any(f.mode != "grid" for f in factors):
        raise ValueError("Sensitivity requires exactly two numeric sweep factors in grid mode")
    for factor in factors:
        _numeric(factor.values, factor.key, 2)
    coordinates = {}
    for cond in config.conditions:
        coords = []
        for factor in factors:
            value = cond.to_dict()
            for key in factor.key.split("."):
                if not isinstance(value, dict) or key not in value:
                    raise ValueError(f"Missing grid coordinate {factor.key}")
                value = value[key]
            if isinstance(value, list) and len(value) == 2 and value[0] == value[1]:
                value = value[0]
            if value not in factor.values:
                raise ValueError(f"Invalid grid coordinate for {factor.key}")
            coords.append(float(value))
        coordinates[cond.name] = (coords[0], coords[1])
    expected = set(product(factors[0].values, factors[1].values))
    if (set(coordinates.values()) != expected or len(coordinates) != len(expected)
            or len(config.conditions) != len(expected)):
        raise ValueError("Use a complete grid with one condition per cell and no extra conditions")
    return coordinates


def summarize_sensitivity(config: ExperimentConfig, episodes: pd.DataFrame) -> pd.DataFrame:
    coordinates = validate_grid(config)
    y, x = config.sweep_factors
    rows = []
    keys = ["env", "policy", "condition"]
    for (env, policy, condition), group in episodes.groupby(keys, sort=False, dropna=False):
        if (len(group) != len(config.seeds) or set(group.seed) != set(config.seeds)
                or group.episode_seed.duplicated().any()):
            raise ValueError("Incomplete or duplicated sensitivity samples")
        for col in ("sampling", "dt_s", "dwell_steps", "base_tolerance"):
            if group[col].nunique(dropna=False) != 1 or group[col].isna().any():
                raise ValueError(f"Inconsistent {col} within cell")
        sampling = group.sampling.iloc[0]
        if sampling not in ("fixed", "randomized"):
            raise ValueError("Unknown sampling design")
        base = float(group.base_tolerance.iloc[0])
        if not math.isfinite(base) or base <= 0:
            raise ValueError("Invalid base tolerance")
        peak = group.dwell_peak_abs_error.to_numpy(dtype=float)
        valid = np.isfinite(peak) & ~group.fell.to_numpy(bool) & ~group.diverged.to_numpy(bool)
        # Preserve failures (including incomplete dwell windows) in the denominator.
        if not np.array_equal(valid & (peak <= base + 1e-12), group.success.to_numpy(bool)):
            raise ValueError("Default tolerance disagrees with the original success flags")
        yv, xv = coordinates[condition]
        n = len(group)
        shared = {
            "env": env, "policy": policy, "condition": condition,
            "y_factor": y.key, "y_value": yv, "x_factor": x.key, "x_value": xv,
            "dt_s": group.dt_s.iloc[0], "dwell_steps": group.dwell_steps.iloc[0],
            "sampling": sampling, "n": n, "n_effective": 1 if sampling == "fixed" else n,
            "rmse_mean": group.rmse.mean(), "control_energy_mean": group.control_energy.mean(),
        }
        for tolerance in sorted({base, *config.output["tolerances"]}):
            count = int(np.count_nonzero(valid & (peak <= tolerance + 1e-12)))
            rate, low, high = wilson_interval(count, n)
            if sampling == "fixed":
                low = high = np.nan
            rows.append({**shared, "tolerance": tolerance, "is_base": tolerance == base,
                         "n_success": count, "success_mean": rate,
                         "success_ci95_low": low, "success_ci95_high": high})
    for spec in config.environments:
        group = episodes[episodes.env == spec.name]
        labels = {str(p.get("label") or p["name"]) for p in config.policies
                  if p.get("envs") is None or spec.name in p["envs"]}
        if (set(group.policy) != labels or len(group) != len(labels) * len(coordinates) * len(config.seeds)):
            raise ValueError(f"Incomplete sensitivity grid for {spec.name}")
    return pd.DataFrame(rows)
