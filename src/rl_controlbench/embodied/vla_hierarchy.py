"""Task-hierarchical uncertainty analysis for VLA evaluations.

The standard scorecard uses episode-level Wilson intervals and the paired test
resamples ``(task_id, episode, seed)`` units.  When episodes share a task, those
intervals can be too narrow for claims about *new tasks*.  This module adds a
two-stage analysis:

* two-stage hierarchical bootstrap: resample tasks with replacement, then
  resample episode units within each selected task;
* exact task-level sign-flip permutation for paired differences (all ``2**T``
  sign patterns when the number of tasks ``T <= 12``).

The two analyses answer different questions: unit-level inference is about the
evaluated task set, while task-level inference targets generalization to new
tasks drawn from the same suite.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _task_arrays(frame: pd.DataFrame, value_col: str) -> list[np.ndarray]:
    keys = [c for c in ("task_suite", "task_id") if c in frame.columns]
    groups = []
    for _, group in frame.groupby(keys, sort=True) if keys else [("all", frame)]:
        values = group[value_col].to_numpy(dtype=float)
        if len(values):
            groups.append(values)
    return groups


def _unit_frame(frame: pd.DataFrame, value_col: str) -> pd.DataFrame:
    if "task_id" not in frame.columns:
        raise ValueError("task-hierarchical analysis requires a task_id column")
    unit_cols = ["task_suite", "task_id", "episode", "seed"]
    unit_cols = [c for c in unit_cols if c in frame.columns]
    if "task_suite" not in unit_cols:
        unit_cols.insert(0, "task_suite")
        working = frame.copy()
        working["task_suite"] = "unknown"
    else:
        working = frame
    return (
        working.groupby(unit_cols, sort=True)[value_col]
        .agg(["mean", "size"])
        .reset_index()
        .rename(columns={"mean": "value"})
    )


def hierarchical_bootstrap_mean(
    frame: pd.DataFrame,
    *,
    value_col: str = "success",
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Two-stage task/episode bootstrap CI for a mean over units."""
    if n_resamples < 10:
        raise ValueError("n_resamples must be at least 10")
    units = _unit_frame(frame, value_col)
    keys = [c for c in ("task_suite", "task_id") if c in units.columns]
    tasks = [group["value"].to_numpy(dtype=float) for _, group in units.groupby(keys, sort=True)]
    n_tasks = len(tasks)
    observed = float(units["value"].mean())
    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_resamples), dtype=float)
    for index in range(int(n_resamples)):
        sampled_tasks = rng.integers(0, n_tasks, size=n_tasks)
        task_means = []
        for task_index in sampled_tasks:
            values = tasks[int(task_index)]
            picks = rng.integers(0, len(values), size=len(values))
            task_means.append(float(values[picks].mean()))
        boot[index] = float(np.mean(task_means))
    low, high = np.percentile(boot, [2.5, 97.5])
    return {
        "estimate": observed,
        "n_units": int(len(units)),
        "n_tasks": int(n_tasks),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_resamples": int(n_resamples),
    }


def task_signflip_pvalue(
    frame: pd.DataFrame,
    *,
    value_col: str = "diff",
    max_exact_tasks: int = 12,
    n_resamples: int = 20000,
    seed: int = 0,
) -> dict[str, Any]:
    """Exact task-level sign-flip p-value for paired unit-level differences."""
    units = _unit_frame(frame, value_col)
    keys = [c for c in ("task_suite", "task_id") if c in units.columns]
    task_means = np.asarray(
        [group["value"].mean() for _, group in units.groupby(keys, sort=True)], dtype=float
    )
    n_tasks = len(task_means)
    observed = float(task_means.mean())
    if np.allclose(task_means, 0.0):
        return {"observed": observed, "n_tasks": int(n_tasks), "p_two_sided": 1.0, "exact": True}
    if n_tasks <= int(max_exact_tasks):
        total = 1 << n_tasks
        signs = np.array(
            [[1.0 if (mask >> bit) & 1 else -1.0 for bit in range(n_tasks)] for mask in range(total)]
        )
        permuted = signs @ task_means / n_tasks
        extreme = int(np.sum(np.abs(permuted) >= abs(observed) - 1e-9))
        return {
            "observed": observed,
            "n_tasks": int(n_tasks),
            "p_two_sided": float(extreme / total),
            "exact": True,
        }
    rng = np.random.default_rng(int(seed))
    signs = rng.integers(0, 2, size=(int(n_resamples), n_tasks)) * 2.0 - 1.0
    permuted = signs @ task_means / n_tasks
    extreme = int(np.sum(np.abs(permuted) >= abs(observed) - 1e-9))
    return {
        "observed": observed,
        "n_tasks": int(n_tasks),
        "p_two_sided": float((extreme + 1) / (int(n_resamples) + 1)),
        "exact": False,
    }


def _unit_bootstrap_ci(values: np.ndarray, n_resamples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(int(seed))
    values = np.asarray(values, dtype=float)
    indices = rng.integers(0, len(values), size=(int(n_resamples), len(values)))
    boot = values[indices].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(low), float(high)


def summarize_single_run_hierarchical(
    frame: pd.DataFrame,
    *,
    clean_condition: str = "clean",
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare episode-level and task-hierarchical CIs for one run."""
    working = frame.copy()
    working["success"] = working["success"].astype(float)
    result: dict[str, Any] = {}
    subsets = {
        "overall": working,
        "clean": working[working["condition"].astype(str) == clean_condition],
        "perturbed": working[working["condition"].astype(str) != clean_condition],
    }
    for name, subset in subsets.items():
        if subset.empty:
            continue
        hier = hierarchical_bootstrap_mean(
            subset, value_col="success", n_resamples=n_resamples, seed=seed
        )
        units = _unit_frame(subset, "success")
        unit_low, unit_high = _unit_bootstrap_ci(units["value"].to_numpy(), n_resamples, seed)
        result[f"{name}_success"] = hier["estimate"]
        result[f"{name}_unit_ci95_low"] = unit_low
        result[f"{name}_unit_ci95_high"] = unit_high
        result[f"{name}_hier_ci95_low"] = hier["ci95_low"]
        result[f"{name}_hier_ci95_high"] = hier["ci95_high"]
    units = _unit_frame(working, "success")
    result["n_units"] = int(len(units))
    result["n_tasks"] = int(working["task_id"].nunique())
    return result


def build_hierarchical_paired_summary(
    frame_a: pd.DataFrame,
    frame_b: pd.DataFrame,
    *,
    labels: tuple[str, str] = ("A", "B"),
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Matched paired comparison with both unit-level and task-level CIs/p-values."""
    keys = ["task_suite", "task_id", "episode", "seed", "condition"]
    keys = [c for c in keys if c in frame_a.columns and c in frame_b.columns]
    keep = keys + ["success"]
    merged = frame_a[keep].merge(
        frame_b[keep], on=keys, how="outer", suffixes=("_a", "_b"), indicator=True
    )
    if (merged["_merge"] != "both").any():
        raise ValueError("runs are not fully matched on task/episode/condition/seed keys")
    merged = merged.drop(columns=["_merge"]).copy()
    merged["success_a"] = merged["success_a"].astype(int)
    merged["success_b"] = merged["success_b"].astype(int)
    merged["diff"] = merged["success_a"] - merged["success_b"]
    units = _unit_frame(merged, "diff")
    units["value"] = units["value"].astype(float)
    hier = hierarchical_bootstrap_mean(
        merged, value_col="diff", n_resamples=n_resamples, seed=seed
    )
    unit_low, unit_high = _unit_bootstrap_ci(units["value"].to_numpy(), n_resamples, seed)
    task_test = task_signflip_pvalue(merged, value_col="diff", seed=seed)
    observed = float(merged["diff"].mean())
    successes_a = float(merged["success_a"].mean())
    successes_b = float(merged["success_b"].mean())
    return {
        "model_a": labels[0],
        "model_b": labels[1],
        "task_suite": ",".join(sorted(merged.get("task_suite", pd.Series(["unknown"])).astype(str).unique())),
        "n_matched_episodes": int(len(merged)),
        "n_units": int(hier["n_units"]),
        "n_tasks": int(hier["n_tasks"]),
        "success_a": successes_a,
        "success_b": successes_b,
        "mean_diff": observed,
        "unit_ci95_low": unit_low,
        "unit_ci95_high": unit_high,
        "hier_ci95_low": hier["ci95_low"],
        "hier_ci95_high": hier["ci95_high"],
        "task_perm_p_two_sided": float(task_test["p_two_sided"]),
        "task_perm_exact": bool(task_test["exact"]),
        "only_a": int(((merged["success_a"] == 1) & (merged["success_b"] == 0)).sum()),
        "only_b": int(((merged["success_a"] == 0) & (merged["success_b"] == 1)).sum()),
        "both_success": int(((merged["success_a"] == 1) & (merged["success_b"] == 1)).sum()),
        "both_fail": int(((merged["success_a"] == 0) & (merged["success_b"] == 0)).sum()),
    }


