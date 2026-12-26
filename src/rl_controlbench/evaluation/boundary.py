"""Discrete, paired delay sweeps with optional held-out controller selection."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from itertools import groupby, islice
from pathlib import Path

import numpy as np
import pandas as pd

from ..envs import make_env
from .config import ExperimentConfig, _expand_sweep, load_config
from .sensitivity import validate_grid


MODES = ("success", "diverged", "fell", "short_window", "oscillation", "late_entry", "tracking")


def diagnose_rollout(errors, metrics, dt, tolerance, dwell_s):
    """Describe a trace, without making a dynamical stability claim."""
    errors = np.asarray(errors, dtype=float)
    tail = errors[-(max(1, round(1.0 / dt)) + 1):]
    signs = np.sign(tail[np.abs(tail) > tolerance + 1e-12])
    reversals = int(np.count_nonzero(np.diff(signs)))
    if metrics["diverged"] or not np.isfinite(errors).all():
        mode = "diverged"
    elif metrics["fell"]:
        mode = "fell"
    elif metrics["success"]:
        mode = "success"
    elif len(errors) <= round(dwell_s / dt):
        mode = "short_window"
    elif reversals >= 3:
        mode = "oscillation"
    elif abs(errors[-1]) <= tolerance + 1e-12:
        mode = "late_entry"
    else:
        mode = "tracking"
    return {"failure_mode": mode, "tail_reversals": reversals}


def classify_cell(rate, low, high, target, criterion):
    if criterion == "observed":
        return "pass" if rate >= target else "fail"
    if criterion != "wilson":
        raise ValueError("criterion must be observed or wilson")
    if pd.isna(low) or pd.isna(high):
        return "uncertain"
    if low >= target:
        return "pass"
    return "fail" if high < target else "uncertain"


def passing_bands(points, states):
    """Report adjacent *sampled* values only. Never bridge a gap in passes."""
    bands = []
    for state, run in groupby(zip(points, states), key=lambda pair: pair[1]):
        if state == "pass":
            values = [v for v, _ in run]
            bands.append([values[0], values[-1]])
    return bands


def delay_limits(delays, states):
    """All delay steps were scanned, so report both the prefix and any reentry."""
    if (len(delays) != len(states) or not delays or delays[0] != 0
            or any(b <= a for a, b in zip(delays, delays[1:]))
            or not set(states) <= {"pass", "fail", "uncertain"}):
        raise ValueError("Expected ordered delays from zero with one verdict per step")
    stop = next((i for i, state in enumerate(states) if state != "pass"), len(states))
    return {
        "prefix_limit_ms": delays[stop - 1] if stop else None,
        "first_break_ms": delays[stop] if stop < len(states) else None,
        "break_status": states[stop] if stop < len(states) else "scan_end",
        "first_fail_ms": next((d for d, s in zip(delays, states) if s == "fail"), None),
        "largest_pass_ms": max((d for d, s in zip(delays, states) if s == "pass"), default=None),
        "reentry": "pass" in states[stop:],
        "passing_bands_ms": json.dumps(passing_bands(delays, states)),
    }


def summarize_boundaries(config, scores, episodes):
    """Derive verdicts for the original task tolerance, not counterfactuals."""
    settings = config.output["boundary"]
    focus = scores[scores.is_base].copy()
    delay_x = config.sweep_factors[1].key == "delay_steps"
    delay, parameter = ("x", "y") if delay_x else ("y", "x")
    focus["factor"] = focus[parameter + "_factor"]
    focus["value"] = focus[parameter + "_value"]
    focus["delay_steps"] = focus[delay + "_value"].astype(int)
    focus["delay_ms"] = (1000 * focus.dt_s * focus.delay_steps).round(9)
    focus["status"] = [classify_cell(row.success_mean, row.success_ci95_low,
                                     row.success_ci95_high, settings["target"], settings["criterion"])
                       for row in focus.itertuples()]
    if not episodes.failure_mode.isin(MODES).all():
        raise ValueError("Missing or unknown rollout diagnosis")
    keys = ["env", "policy", "condition"]
    counts = episodes.groupby(keys + ["failure_mode"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=MODES, fill_value=0).add_prefix("mode_")
    focus = focus.join(counts, on=keys, validate="one_to_one")
    if not (focus.mode_success.eq(focus.n_success).all()
            and focus[counts.columns].sum(axis=1).eq(focus.n).all()):
        raise ValueError("Failure counts disagree with default outcomes")
    limits, regions = [], []
    for (env, policy, factor, value), part in focus.groupby(["env", "policy", "factor", "value"], sort=False):
        part = part.sort_values("delay_steps")
        if part.delay_steps.tolist() != list(range(len(part))):
            raise ValueError("Expected a complete contiguous delay scan")
        limits.append(dict(env=env, policy=policy, factor=factor, value=value,
                           target=settings["target"], criterion=settings["criterion"],
                           **delay_limits(part.delay_ms.tolist(), part.status.tolist())))
    for (env, policy, factor, delay_ms), part in focus.groupby(["env", "policy", "factor", "delay_ms"], sort=False):
        part = part.sort_values("value")
        values = part.value.tolist()
        states = part.status.tolist()
        regions.append(dict(env=env, policy=policy, factor=factor, delay_ms=delay_ms,
                            target=settings["target"], criterion=settings["criterion"],
                            sampled_values=json.dumps(values), states=json.dumps(states),
                            passing_bands=json.dumps(passing_bands(values, states))))
    return focus, pd.DataFrame(limits), pd.DataFrame(regions)


# Fixed, ordered candidate sets for the built-in double integrator. Entry 0 is
# the default in each family. No holdout result influences their order.
def candidates(budget):
    pid = [(12., .2, 5.), (2., .0, 1.), (1., .01, .65), (3., .05, 1.25),
           (.8, .0, .55), (1.5, .02, .85), (4., .10, 1.4), (2.5, .01, .9)]
    lqr = [([10., 1.], .2), ([4., .3], 1.), ([1., .1], 1.), ([9., .5], 1.),
           ([.64, .04], 1.), ([2.25, .2], 1.), ([16., .7], 1.), ([6.25, .05], 1.)]
    return [{"name": "pid", "label": f"pid_{i}", "params": dict(kp=p, ki=k, kd=d)}
            for i, (p, k, d) in enumerate(pid[:budget])] + [
        {"name": "lqr", "label": f"lqr_{i}", "params": dict(q=q, r=r)}
        for i, (q, r) in enumerate(lqr[:budget])
    ]


def select_controllers(specs, episodes):
    """Rank by successful rollouts, then tracking error, effort and preset order."""
    trials, winners = [], []
    for family in ("pid", "lqr"):
        ranking = []
        for i, spec in enumerate(specs):
            if spec["name"] != family:
                continue
            sample = episodes[episodes.policy == spec["label"]]
            if sample.empty:
                raise ValueError("Candidate has no calibration results")
            error = float(sample.rmse.mean(skipna=False))
            effort = float(sample.control_energy.mean(skipna=False))
            passed = int(sample.success.sum())
            trial = dict(family=family, candidate=spec["label"], params=spec["params"],
                         passed=passed, n=len(sample), rmse=error if math.isfinite(error) else None,
                         effort=effort if math.isfinite(effort) else None, selected=False)
            trials.append(trial)
            ranking.append(((-passed, error if math.isfinite(error) else math.inf,
                             effort if math.isfinite(effort) else math.inf, i), trial))
        _, winner = min(ranking, key=lambda item: item[0])
        winner["selected"] = True
        winners.append({"name": family, "label": family + "_tuned", "params": winner["params"]})
    return winners, trials


def run_boundary(out_dir, *, config_path=None, seeds=None, target=.9, criterion="observed",
                 max_delay_steps=None, mass_factors=None, tolerance=None, budget=None, tune_seeds=5):
    """Search an exhaustive finite grid, with calibration isolated from evaluation."""
    from .runner import run_experiment

    directory = Path(out_dir)
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError("Choose a new or empty boundary output directory")
    if not 0 < target <= 1 or criterion not in ("observed", "wilson"):
        raise ValueError("Use a success fraction in (0, 1] and criterion observed or wilson")
    if budget is None:
        budget = 4 if config_path is None else 0
    if not 0 <= budget <= 8 or tune_seeds < 1 or (seeds is not None and seeds < 1):
        raise ValueError("Expected a candidate budget of 0–8 and positive seed counts")
    config = load_config(config_path or Path(__file__).parents[1] / "templates" / "boundary.yaml")
    if len(config.environments) != 1:
        raise ValueError("Use one environment per boundary experiment")
    if seeds is not None:
        config.seeds = list(range(config.seeds[0], config.seeds[0] + seeds))
    spec = config.environments[0]
    if tolerance is not None:
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Tolerance must be finite and positive")
        spec = replace(spec, kwargs={**spec.kwargs, "tolerance": tolerance})
        config.environments = [spec]
    probe = make_env(spec.name, **spec.kwargs)
    try:
        horizon, tol = probe.n_steps, probe.tolerance
        randomized = bool(getattr(probe, "randomized_reset", False))
    finally:
        probe.close()
    if max_delay_steps is not None or mass_factors is not None:
        if config_path is not None:
            raise ValueError("Edit the grid directly when using --config")
        end = 6 if max_delay_steps is None else max_delay_steps
        if not 1 <= end <= horizon:
            raise ValueError(f"Maximum delay must be between 1 and {horizon} steps")
        factors = {"perturbation.mass": mass_factors if mass_factors is not None else [.8, 1., 1.2],
                   "delay_steps": list(range(end + 1))}
        config.conditions, config.sweep_factors, config.sweep_meta = _expand_sweep(
            {"mode": "grid", "factors": factors})
    config.output.setdefault("tolerances", [tol])
    validate_grid(config)
    delay = next((f for f in config.sweep_factors if f.key == "delay_steps"), None)
    if (delay is None or sorted(delay.values) != list(range(len(delay.values)))
            or len(delay.values) - 1 > horizon or any(c.delay_jitter for c in config.conditions)):
        raise ValueError("Use consecutive fixed delay_steps from 0 through at most the horizon, without jitter")
    config.output.update(formats=["html"], plots=False, heatmap=True, save_trajectories=False)
    calibration_seeds, trials = [], []
    if budget:
        if spec.name != "double_integrator" or not randomized:
            raise ValueError("Tuning needs a double_integrator with randomized initial states")
        labels = {p.get("label") or p["name"] for p in config.policies}
        if labels.intersection({"pid_tuned", "lqr_tuned"}):
            raise ValueError("The labels pid_tuned and lqr_tuned are reserved for tuning")
        held_out = set(config.seeds)
        pool = (i for i in range(300, 300 + len(held_out) + tune_seeds) if i not in held_out)
        calibration_seeds = list(islice(pool, tune_seeds))
        search = replace(config, name="calibration", seeds=calibration_seeds, policies=candidates(budget),
                         output={"plots": False, "formats": [], "save_trajectories": False},
                         description="Equal candidate and rollout budgets. Calibration only.")
        calibration = run_experiment(search, directory / "calibration", make_artifacts=False)
        winners, trials = select_controllers(search.policies, calibration.episodes)
        config.policies.extend(winners)
    config.output["boundary"] = dict(target=target, criterion=criterion, budget=budget,
                                     calibration_seeds=calibration_seeds, trials=trials)
    return run_experiment(config, directory, overwrite=bool(budget))
