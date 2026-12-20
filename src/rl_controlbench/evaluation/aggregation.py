"""Multi-seed aggregation with Student-t 95% confidence intervals."""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats

GROUP_CANDIDATES = (
    "env", "policy", "condition", "sweep_factor", "sweep_value",
    "delay_steps", "delay_jitter", "obs_noise_std", "action_noise_std",
    "disturbance_kind", "disturbance_amplitude",
)
METRIC_COLUMNS = (
    "success", "settled", "fell", "diverged", "rmse", "iae", "overshoot_pct",
    "settling_time_s", "control_energy", "control_variation",
    "max_abs_control", "final_abs_error",
)


def _finite(values: Iterable[Any]) -> np.ndarray:
    numeric = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(dtype=float)
    return numeric


def mean_ci95(values: np.ndarray) -> tuple[int, float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return 0, float("nan"), float("nan"), float("nan")
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1:
        half = float(stats.t.ppf(0.975, n - 1) * std / np.sqrt(n))
    else:
        half = 0.0
    return n, mean, mean - half, mean + half


def summarize_episodes(episodes: pd.DataFrame) -> pd.DataFrame:
    """Aggregate tidy episode rows into one row per env/policy/condition."""
    if episodes.empty:
        raise ValueError("cannot summarize an empty episode table")
    group_fields = [c for c in GROUP_CANDIDATES if c in episodes.columns]
    rows: list[dict[str, Any]] = []
    for keys, group in episodes.groupby(group_fields, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_fields, keys))
        row["n"] = int(len(group))
        for metric in METRIC_COLUMNS:
            if metric not in group.columns:
                continue
            values = _finite(group[metric])
            n_valid, mean, low, high = mean_ci95(values)
            finite = values[np.isfinite(values)]
            std = float(np.std(finite, ddof=1)) if n_valid > 1 else (0.0 if n_valid == 1 else float("nan"))
            row[f"{metric}_n"] = n_valid
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)
