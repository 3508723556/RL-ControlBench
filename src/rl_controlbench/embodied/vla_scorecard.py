"""Robustness scorecard for VLA evaluation runs.

The scorecard turns a run's per-episode table into a small set of comparable
metrics: nominal (clean) success, mean success across shifted conditions,
worst shifted condition, performance drop and robustness retention.  It is
intentionally descriptive: with small episode counts the confidence intervals
remain wide and ``robustness_retention`` is undefined when nominal success is
zero.
"""
from __future__ import annotations

import base64
import html as html_lib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import __version__
from ..utils import dumps_json, ensure_dir, utc_now
from .vla_eval import _as_bool_series, _wilson_interval, summarize_vla_by_task, summarize_vla_rows

SCORECARD_COLUMNS = [
    "model", "task_suite", "clean_condition", "n_episodes", "n_tasks", "n_conditions",
    "max_episode_steps", "action_steps", "nominal_n", "nominal_success", "nominal_ci95_low", "nominal_ci95_high",
    "mean_perturbed_success", "worst_condition", "worst_condition_success",
    "worst_condition_ci95_low", "performance_drop", "robustness_retention",
    "worst_task_id", "worst_task_nominal_success", "mean_task_nominal_success",
    "run_dir",
]


def _label_for_run(path: Path, index: int, labels: list[str] | None) -> str:
    if labels is not None:
        return str(labels[index])
    manifest = path / "manifest.json"
    if manifest.exists():
        try:
            value = json.loads(manifest.read_text(encoding="utf-8")).get("experiment")
            if value:
                return str(value)
        except (OSError, ValueError):
            pass
    return path.name


def _resolved_config(path: Path) -> dict[str, Any]:
    resolved = path / "config.resolved.json"
    if not resolved.exists():
        return {}
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _suite_for_run(path: Path, episodes: pd.DataFrame) -> str:
    if "task_suite" in episodes.columns and not episodes["task_suite"].dropna().empty:
        suites = list(dict.fromkeys(episodes["task_suite"].astype(str).tolist()))
        return ",".join(suites)
    value = _resolved_config(path).get("task_suite")
    return str(value) if value else "unknown"


def _score_subset(
    frame: pd.DataFrame,
    *,
    model: str,
    task_suite: str,
    clean_condition: str,
    run_dir: str,
    max_episode_steps: int | None,
    action_steps: int | None,
) -> dict[str, Any]:
    summary = summarize_vla_rows(frame.to_dict("records"))
    by_condition = summary.set_index("condition")
    if clean_condition not in by_condition.index:
        raise ValueError(
            f"clean condition {clean_condition!r} not found in {run_dir}; "
            f"available: {list(summary['condition'].astype(str))}"
        )
    nominal = by_condition.loc[clean_condition]
    perturbed = summary[summary["condition"].astype(str) != clean_condition]
    if perturbed.empty:
        mean_perturbed = float("nan")
        worst_condition = ""
        worst_success = float("nan")
        worst_low = float("nan")
    else:
        mean_perturbed = float(perturbed["success_rate"].mean())
        worst_row = perturbed.loc[perturbed["success_rate"].idxmin()]
        worst_condition = str(worst_row["condition"])
        worst_success = float(worst_row["success_rate"])
        worst_low = float(worst_row["success_ci95_low"])
    nominal_success = float(nominal["success_rate"])
    performance_drop = (
        nominal_success - mean_perturbed if np.isfinite(mean_perturbed) else float("nan")
    )
    retention = (
        mean_perturbed / nominal_success
        if np.isfinite(mean_perturbed) and nominal_success > 0.0
        else float("nan")
    )

    task_summary = summarize_vla_by_task(frame)
    clean_tasks = task_summary[task_summary["condition"].astype(str) == clean_condition]
    if clean_tasks.empty:
        worst_task_id: int | None = None
        worst_task_success = float("nan")
        mean_task_success = float("nan")
    else:
        worst_task = clean_tasks.loc[clean_tasks["success_rate"].idxmin()]
        worst_task_id = int(worst_task["task_id"])
        worst_task_success = float(worst_task["success_rate"])
        mean_task_success = float(clean_tasks["success_rate"].mean())

    return {
        "model": model,
        "task_suite": task_suite,
        "clean_condition": clean_condition,
        "n_episodes": int(len(frame)),
        "n_tasks": int(frame["task_id"].nunique()) if "task_id" in frame.columns else 0,
        "n_conditions": int(len(summary)),
        "max_episode_steps": int(max_episode_steps) if max_episode_steps is not None else None,
        "action_steps": int(action_steps) if action_steps is not None else None,
        "nominal_n": int(nominal["n"]),
        "nominal_success": nominal_success,
        "nominal_ci95_low": float(nominal["success_ci95_low"]),
        "nominal_ci95_high": float(nominal["success_ci95_high"]),
        "mean_perturbed_success": mean_perturbed,
        "worst_condition": worst_condition,
        "worst_condition_success": worst_success,
        "worst_condition_ci95_low": worst_low,
        "performance_drop": performance_drop,
        "robustness_retention": retention,
        "worst_task_id": worst_task_id,
        "worst_task_nominal_success": worst_task_success,
        "mean_task_nominal_success": mean_task_success,
        "run_dir": run_dir,
    }


def build_vla_scorecard(
    run_dirs: list[str | Path],
    *,
    labels: list[str] | None = None,
    clean_condition: str = "clean",
) -> pd.DataFrame:
    """Compute one scorecard row per ``(model, task_suite)`` from saved VLA runs."""
    paths = [Path(item) for item in run_dirs]
    if not paths:
        raise ValueError("at least one input run directory is required")
    if labels is not None and len(labels) != len(paths):
        raise ValueError("labels length must match run_dirs length")
    rows: list[dict[str, Any]] = []
    for index, path in enumerate(paths):
        episodes_path = path / "vla_episodes.csv"
        if not episodes_path.exists():
            raise FileNotFoundError(f"missing vla_episodes.csv in {path}")
        frame = pd.read_csv(episodes_path)
        required = {"condition", "success", "steps", "wall_time_s"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"episode table in {path} missing columns: {missing}")
        if "task_id" not in frame.columns:
            frame = frame.copy()
            frame["task_id"] = 0
        label = _label_for_run(path, index, labels)
        suite = _suite_for_run(path, frame)
        resolved_doc = _resolved_config(path)
        max_steps = resolved_doc.get("max_episode_steps")
        action_steps = resolved_doc.get("action_steps")
        suite_groups = (
            [(suite, frame)]
            if "," not in suite
            else [(str(s), frame[frame["task_suite"].astype(str) == s]) for s in suite.split(",")]
        )
        for suite_name, subset in suite_groups:
            if subset.empty:
                continue
            rows.append(
                _score_subset(
                    subset,
                    model=label,
                    task_suite=suite_name,
                    clean_condition=clean_condition,
                    run_dir=str(path),
                    max_episode_steps=int(max_steps) if max_steps is not None else None,
                    action_steps=int(action_steps) if action_steps is not None else None,
                )
            )
    scorecard = pd.DataFrame(rows, columns=SCORECARD_COLUMNS)
    scorecard["_run_order"] = [paths.index(Path(p)) for p in scorecard["run_dir"]]
    scorecard = scorecard.sort_values("_run_order", kind="stable").drop(columns="_run_order")
    return scorecard.reset_index(drop=True)


def _write_scorecard_plot(scorecard: pd.DataFrame, out: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{m} · {s}" for m, s in zip(scorecard["model"], scorecard["task_suite"])]
    y = np.arange(len(scorecard))
    height = 0.26
    plot_dir = ensure_dir(out / "plots")
    fig, ax = plt.subplots(
        figsize=(7.8, max(3.2, 0.62 * len(scorecard) + 1.9)), layout="constrained"
    )
    series = [
        ("nominal_success", "Nominal (clean)", "#0072B2"),
        ("mean_perturbed_success", "Mean shifted conditions", "#E69F00"),
        ("worst_condition_success", "Worst shifted condition", "#D55E00"),
    ]
    for offset, (column, label, color) in zip((-height, 0.0, height), series):
        values = scorecard[column].astype(float).to_numpy()
        plotted = np.where(np.isfinite(values), values, 0.0)
        bars = ax.barh(y + offset, plotted, height=height, label=label, color=color)
        for rect, value in zip(bars, values):
            text = "n/a" if not np.isfinite(value) else f"{100 * value:.0f}%"
            ax.annotate(
                text, (rect.get_width(), rect.get_y() + rect.get_height() / 2.0),
                xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
            )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.18)
    ax.set_xlabel("Task success rate")
    ax.set_title("VLA robustness scorecard")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    path = plot_dir / "vla_scorecard.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return "plots/vla_scorecard.png"


def run_vla_scorecard(
    run_dirs: list[str | Path],
    out_dir: str | Path,
    *,
    labels: list[str] | None = None,
    clean_condition: str = "clean",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build and save a VLA robustness scorecard (CSV, PNG, HTML, manifest)."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory {out} is not empty; pass --overwrite")
    scorecard = build_vla_scorecard(run_dirs, labels=labels, clean_condition=clean_condition)
    out.mkdir(parents=True, exist_ok=True)
    display = scorecard.drop(columns=["run_dir"]).copy()
    display.to_csv(out / "vla_scorecard.csv", index=False, encoding="utf-8")
    plot_path = _write_scorecard_plot(scorecard, out)
    table = display.to_html(index=False, border=0, escape=True, float_format=lambda v: f"{v:.4g}")
    image_b64 = base64.b64encode((out / plot_path).read_bytes()).decode("ascii")
    html_text = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>VLA Robustness Scorecard</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1180px;margin:2rem auto;padding:0 1rem;color:#1f2933}}
table{{border-collapse:collapse;width:100%;font-size:.82rem}}th,td{{border-bottom:1px solid #e4e7eb;padding:.4rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}
</style></head><body><h1>VLA Robustness Scorecard</h1>
<p>Nominal success is the <code>{html_lib.escape(clean_condition)}</code> condition. Mean shifted success is the
unweighted mean of all non-clean condition success rates. Robustness retention is
<code>mean_shifted / nominal</code> and is <code>n/a</code> when nominal success is zero or no shifted conditions exist.</p>
<div class="note">Small samples produce wide Wilson intervals; these metrics are descriptive and do not replace
per-condition confidence intervals or significance testing. Different action-chunk lengths or evaluation settings
should be considered before comparing models.</div>
<h2>Scorecard table</h2>{table}
<h2>Visual summary</h2><img src="data:image/png;base64,{image_b64}" alt="VLA robustness scorecard">
<p>Detailed per-condition data remain in each input run's <code>vla_summary.csv</code>.</p>
</body></html>"""
    (out / "report.html").write_text(html_text, encoding="utf-8")
    manifest = {
        "experiment": "vla-robustness-scorecard",
        "created_utc": utc_now(),
        "rl_controlbench_version": __version__,
        "inputs": [Path(p).as_posix() for p in run_dirs],
        "clean_condition": clean_condition,
        "metrics": {
            "nominal_success": "success rate of the clean condition",
            "mean_perturbed_success": "unweighted mean of non-clean condition success rates",
            "worst_condition_success": "minimum success rate across non-clean conditions",
            "performance_drop": "nominal_success - mean_perturbed_success",
            "robustness_retention": "mean_perturbed_success / nominal_success when nominal_success > 0",
            "worst_task_nominal_success": "minimum clean success rate across tasks",
        },
        "n_rows": int(len(scorecard)),
        "outputs": {
            "scorecard": "vla_scorecard.csv",
            "plot": plot_path,
            "report": "report.html",
        },
    }
    (out / "manifest.json").write_text(dumps_json(manifest), encoding="utf-8")
    return {"run_dir": str(out), "scorecard": scorecard, "manifest": manifest}
