"""Control metrics with separate treatment of rates and fixed replays."""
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
RATE_COLUMNS = ("success", "settled", "fell", "diverged")
METRIC_COLUMNS = (
    *RATE_COLUMNS, "rmse", "iae", "overshoot_pct",
    "settling_time_s", "control_energy", "control_variation",
    "max_abs_control", "final_abs_error",
)


def _finite(values: Iterable[Any]) -> np.ndarray:
    numeric = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return numeric[np.isfinite(numeric)]


def wilson_interval(successes: float, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return rate and Wilson score limits, with exact endpoints at 0 and 1."""
    if n < 1:
        return float("nan"), float("nan"), float("nan")
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    low = 0.0 if successes == 0 else max(0.0, center - half)
    high = 1.0 if successes == n else min(1.0, center + half)
    return float(p), float(low), float(high)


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
    """Aggregate by design. Callers omitting sampling assert independent draws."""
    if episodes.empty:
        raise ValueError("cannot summarize an empty episode table")
    group_fields = [c for c in GROUP_CANDIDATES if c in episodes.columns]
    rows: list[dict[str, Any]] = []
    for keys, group in episodes.groupby(group_fields, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_fields, keys))
        row["n"] = int(len(group))
        sampling = "randomized"
        if "sampling" in group:
            sampling = group["sampling"].iloc[0]
            if (group["sampling"].isna().any() or sampling not in ("fixed", "randomized")
                    or not group["sampling"].eq(sampling).all()):
                raise ValueError("each group must have a single sampling design")
        if "episode_seed" in group and group["episode_seed"].duplicated().any():
            raise ValueError("duplicate episode_seed within an evaluation group")
        fixed = sampling == "fixed"
        row["sampling"] = sampling
        row["n_effective"] = 1 if fixed else row["n"]
        for metric in METRIC_COLUMNS:
            if metric not in group.columns:
                continue
            finite = _finite(group[metric])
            n_valid = len(finite)
            if metric in RATE_COLUMNS:
                if not np.isin(finite, (0, 1)).all():
                    raise ValueError(f"{metric} must contain binary outcomes")
                mean, low, high = wilson_interval(float(finite.sum()), n_valid)
            elif not fixed and n_valid > 1:
                _, mean, low, high = mean_ci95(finite)
            else:
                mean = float(finite.mean()) if n_valid else float("nan")
                low = high = float("nan")
            if fixed:
                low = high = float("nan")
            std = float(np.std(finite, ddof=1)) if n_valid > 1 else float("nan")
            row[f"{metric}_n"] = n_valid
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)
