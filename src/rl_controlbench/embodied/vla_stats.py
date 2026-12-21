"""Paired statistical comparison for VLA robustness runs.

Given two VLA evaluation run directories with identical task/episode/condition
keys, compute:
- paired success-rate differences (model A - model B);
- cluster bootstrap 95% confidence intervals, resampling ``(task_suite, task_id,
  episode, seed)`` units so repeated conditions on the same initial state stay
  together;
- two-sided sign-flip permutation p-values at the same cluster level.

These tests are intentionally transparent and small-sample aware: with only a
handful of matched units, confidence intervals remain wide and p-values should
be interpreted as descriptive evidence, not definitive proof.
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
from .vla_eval import _as_bool_series

KEY_COLUMNS = ["task_suite", "task_id", "episode", "seed", "condition"]
UNIT_COLUMNS = ["task_suite", "task_id", "episode", "seed"]
PAIR_COLUMNS = [
    "model_a", "model_b", "task_suite", "n_matched_episodes", "n_units", "n_tasks",
    "n_conditions", "success_a", "success_b", "mean_diff", "diff_ci95_low",
    "diff_ci95_high", "perm_p_two_sided", "only_a", "only_b", "both_success",
    "both_fail", "n_resamples", "seed",
]
CONDITION_COLUMNS = [
    "model_a", "model_b", "condition", "n", "n_units", "success_a", "success_b",
    "mean_diff", "diff_ci95_low", "diff_ci95_high", "perm_p_two_sided",
    "only_a", "only_b", "both_success", "both_fail",
]


def adjust_pvalues_holm(pvalues: list[float] | np.ndarray) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (family-wise error control)."""
    values = np.asarray(pvalues, dtype=float).reshape(-1)
    if values.size == 0:
        return []
    if np.any(~np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("p-values must be finite and within [0, 1]")
    order = np.argsort(values, kind="stable")
    n = values.size
    adjusted = np.empty(n, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (n - rank) * float(values[index]))
        running = max(running, candidate)
        adjusted[index] = running
    return [float(v) for v in adjusted]


def _read_run(path: str | Path) -> pd.DataFrame:
    run_dir = Path(path)
    episodes_path = run_dir / "vla_episodes.csv"
    if not episodes_path.exists():
        raise FileNotFoundError(f"missing vla_episodes.csv in {run_dir}")
    frame = pd.read_csv(episodes_path)
    missing = [c for c in KEY_COLUMNS + ["success"] if c not in frame.columns]
    if missing:
        raise ValueError(f"vla_episodes.csv in {run_dir} missing columns: {missing}")
    frame = frame.copy()
    frame["success"] = _as_bool_series(frame["success"]).astype(int)
    duplicates = frame.duplicated(subset=KEY_COLUMNS, keep=False)
    if duplicates.any():
        sample = frame.loc[duplicates, KEY_COLUMNS].head(3).to_dict("records")
        raise ValueError(f"duplicate evaluation keys in {run_dir}; examples: {sample}")
    return frame


def _run_label(path: Path, index: int, labels: list[str] | None) -> str:
    if labels is not None:
        return str(labels[index])
    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        try:
            name = json.loads(manifest_path.read_text(encoding="utf-8")).get("experiment")
            if name:
                return str(name)
        except (OSError, ValueError):
            pass
    return path.name


def _merge_matched(frame_a: pd.DataFrame, frame_b: pd.DataFrame, run_a: str, run_b: str) -> pd.DataFrame:
    keep = KEY_COLUMNS + ["success"]
    merged = frame_a[keep].merge(
        frame_b[keep], on=KEY_COLUMNS, how="outer", suffixes=("_a", "_b"), indicator=True
    )
    unmatched = merged[merged["_merge"] != "both"]
    if not unmatched.empty:
        only_a = int((unmatched["_merge"] == "left_only").sum())
        only_b = int((unmatched["_merge"] == "right_only").sum())
        raise ValueError(
            f"runs {run_a} and {run_b} are not fully matched: "
            f"{only_a} keys only in A, {only_b} keys only in B"
        )
    merged = merged.drop(columns=["_merge"]).copy()
    merged["success_a"] = merged["success_a"].astype(int)
    merged["success_b"] = merged["success_b"].astype(int)
    merged["diff"] = merged["success_a"] - merged["success_b"]
    return merged


def _cluster_units(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    units = (
        frame.groupby(UNIT_COLUMNS, sort=True)
        .agg(n=("diff", "size"), sum_a=("success_a", "sum"), sum_b=("success_b", "sum"))
        .reset_index()
    )
    n_units = units["n"].to_numpy(dtype=float)
    diff_sums = (units["sum_a"] - units["sum_b"]).to_numpy(dtype=float)
    return units, n_units, diff_sums


def _bootstrap_stat(
    n_units: np.ndarray,
    diff_sums: np.ndarray,
    n_resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    unit_count = len(n_units)
    indices = rng.integers(0, unit_count, size=(n_resamples, unit_count))
    return diff_sums[indices].sum(axis=1) / n_units[indices].sum(axis=1)


def _signflip_pvalue(
    n_units: np.ndarray,
    diff_sums: np.ndarray,
    observed: float,
    n_resamples: int,
    rng: np.random.Generator,
) -> float:
    if np.allclose(diff_sums, 0.0):
        return 1.0
    signs = rng.integers(0, 2, size=(n_resamples, len(diff_sums))) * 2.0 - 1.0
    permuted = (diff_sums[None, :] * signs).sum(axis=1) / n_units.sum()
    extreme = int(np.sum(np.abs(permuted) >= abs(observed) - 1e-12))
    return float((extreme + 1) / (n_resamples + 1))


def _summarize_frame(
    frame: pd.DataFrame,
    n_resamples: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    units, n_units, diff_sums = _cluster_units(frame)
    total_n = float(n_units.sum())
    total_a = float(frame["success_a"].sum())
    total_b = float(frame["success_b"].sum())
    observed = float((total_a - total_b) / total_n)
    boot = _bootstrap_stat(n_units, diff_sums, n_resamples, rng)
    low, high = np.percentile(boot, [2.5, 97.5])
    pvalue = _signflip_pvalue(n_units, diff_sums, observed, n_resamples, rng)
    return {
        "n_matched_episodes": int(len(frame)),
        "n_units": int(len(units)),
        "success_a": total_a / total_n,
        "success_b": total_b / total_n,
        "mean_diff": observed,
        "diff_ci95_low": float(low),
        "diff_ci95_high": float(high),
        "perm_p_two_sided": pvalue,
        "only_a": int(((frame["success_a"] == 1) & (frame["success_b"] == 0)).sum()),
        "only_b": int(((frame["success_a"] == 0) & (frame["success_b"] == 1)).sum()),
        "both_success": int(((frame["success_a"] == 1) & (frame["success_b"] == 1)).sum()),
        "both_fail": int(((frame["success_a"] == 0) & (frame["success_b"] == 0)).sum()),
    }


def build_paired_vla_tables(
    run_a: str | Path,
    run_b: str | Path,
    *,
    labels: list[str] | None = None,
    n_resamples: int = 2000,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(overall_table, per_condition_table)`` for two matched runs."""
    if n_resamples < 10:
        raise ValueError("n_resamples must be at least 10")
    if labels is not None and len(labels) != 2:
        raise ValueError("labels must contain exactly two names")
    path_a, path_b = Path(run_a), Path(run_b)
    if path_a == path_b:
        raise ValueError("run_a and run_b must be different directories")
    frame_a, frame_b = _read_run(path_a), _read_run(path_b)
    label_a = _run_label(path_a, 0, labels)
    label_b = _run_label(path_b, 1, labels)
    if label_a == label_b:
        raise ValueError("labels must be distinct for paired comparison")
    merged = _merge_matched(frame_a, frame_b, str(path_a), str(path_b))
    rng = np.random.default_rng(seed)
    overall_stats = _summarize_frame(merged, n_resamples, rng)
    suites = sorted(merged["task_suite"].astype(str).unique().tolist())
    overall_row = {
        "model_a": label_a,
        "model_b": label_b,
        "task_suite": ",".join(suites),
        **overall_stats,
        "n_tasks": int(merged["task_id"].nunique()),
        "n_conditions": int(merged["condition"].nunique()),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }
    overall = pd.DataFrame([overall_row], columns=PAIR_COLUMNS)

    condition_rows = []
    condition_order = list(dict.fromkeys(merged["condition"].astype(str).tolist()))
    for condition in condition_order:
        subset = merged[merged["condition"].astype(str) == condition]
        stats = _summarize_frame(subset, n_resamples, rng)
        condition_rows.append(
            {
                "model_a": label_a,
                "model_b": label_b,
                "condition": condition,
                "n": stats["n_matched_episodes"],
                "n_units": stats["n_units"],
                "success_a": stats["success_a"],
                "success_b": stats["success_b"],
                "mean_diff": stats["mean_diff"],
                "diff_ci95_low": stats["diff_ci95_low"],
                "diff_ci95_high": stats["diff_ci95_high"],
                "perm_p_two_sided": stats["perm_p_two_sided"],
                "only_a": stats["only_a"],
                "only_b": stats["only_b"],
                "both_success": stats["both_success"],
                "both_fail": stats["both_fail"],
            }
        )
    conditions = pd.DataFrame(condition_rows, columns=CONDITION_COLUMNS)
    return overall, conditions


def _write_paired_plot(overall: pd.DataFrame, conditions: pd.DataFrame, out: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = pd.concat(
        [
            conditions.assign(label=lambda df: df["condition"].astype(str)),
            overall.assign(label="OVERALL"),
        ],
        ignore_index=True,
    )
    diffs = rows["mean_diff"].to_numpy(dtype=float)
    lows = rows["diff_ci95_low"].to_numpy(dtype=float)
    highs = rows["diff_ci95_high"].to_numpy(dtype=float)
    overall_idx = len(rows) - 1
    y = np.arange(len(rows))
    plot_dir = ensure_dir(out / "plots")
    fig, ax = plt.subplots(figsize=(7.8, max(2.8, 0.52 * len(rows) + 1.6)), layout="constrained")
    ax.axvline(0.0, color="#7b8794", linewidth=1.0, linestyle="--")
    colors = ["#0072B2"] * len(rows)
    colors[overall_idx] = "#D55E00"
    xerr = np.vstack([
        np.clip(diffs - lows, 0, None),
        np.clip(highs - diffs, 0, None),
    ])
    ax.errorbar(diffs, y, xerr=xerr, fmt="o", color="#1f2933", ecolor="#52606d", capsize=3, zorder=2)
    ax.scatter(diffs, y, c=colors, s=46, zorder=3)
    for i, (value, row) in enumerate(zip(diffs, rows.itertuples(index=False))):
        p = float(row.perm_p_two_sided)
        ax.annotate(
            f"{value:+.2f}  p={p:.3g}",
            (value, i), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(rows["label"])
    ax.invert_yaxis()
    ax.set_xlabel(f"Paired success difference  ({overall.iloc[0]['model_a']} - {overall.iloc[0]['model_b']})")
    ax.set_title("Matched-seed VLA comparison with cluster bootstrap 95% CI")
    ax.grid(axis="x", alpha=0.25)
    xmin = min(-0.15, float(np.nanmin(lows)) - 0.12)
    xmax = max(0.15, float(np.nanmax(highs)) + 0.28)
    ax.set_xlim(xmin, xmax)
    path = plot_dir / "vla_paired_forest.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return "plots/vla_paired_forest.png"


def run_paired_vla_comparison(
    run_a: str | Path,
    run_b: str | Path,
    out_dir: str | Path,
    *,
    labels: list[str] | None = None,
    n_resamples: int = 2000,
    seed: int = 0,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Compute and save a paired comparison report (CSV, PNG, HTML, manifest)."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory {out} is not empty; pass --overwrite")
    overall, conditions = build_paired_vla_tables(
        run_a, run_b, labels=labels, n_resamples=n_resamples, seed=seed
    )
    out.mkdir(parents=True, exist_ok=True)
    overall.to_csv(out / "vla_paired.csv", index=False, encoding="utf-8")
    conditions.to_csv(out / "vla_paired_by_condition.csv", index=False, encoding="utf-8")
    plot_path = _write_paired_plot(overall, conditions, out)

    summary_table = overall.to_html(index=False, border=0, escape=True, float_format=lambda v: f"{v:.4g}")
    condition_table = conditions.to_html(index=False, border=0, escape=True, float_format=lambda v: f"{v:.4g}")
    image_b64 = base64.b64encode((out / plot_path).read_bytes()).decode("ascii")
    model_a = html_lib.escape(str(overall.iloc[0]["model_a"]))
    model_b = html_lib.escape(str(overall.iloc[0]["model_b"]))
    html_text = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Paired VLA statistics: {model_a} vs {model_b}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1120px;margin:2rem auto;padding:0 1rem;color:#1f2933}}
table{{border-collapse:collapse;width:100%;font-size:.82rem}}th,td{{border-bottom:1px solid #e4e7eb;padding:.4rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}
</style></head><body><h1>Paired VLA Statistical Comparison</h1>
<p><strong>{model_a}</strong> minus <strong>{model_b}</strong> on identical task, episode, condition and seed keys.
Positive differences favour {model_a}.</p>
<div class="note">Matched units are <code>(task_suite, task_id, episode, seed)</code>; the {int(overall.iloc[0]['n_resamples'])}
bootstrap resamples and sign-flip permutations operate at this unit level so conditions sharing an initial state are
not treated as independent. With small unit counts, intervals are wide and p-values are descriptive only.</div>
<h2>Overall paired summary</h2>{summary_table}
<h2>Forest plot</h2><img src="data:image/png;base64,{image_b64}" alt="Paired VLA comparison forest plot">
<h2>Per-condition statistics</h2>{condition_table}
<p>Data: <code>vla_paired.csv</code> and <code>vla_paired_by_condition.csv</code>.</p>
</body></html>"""
    (out / "report.html").write_text(html_text, encoding="utf-8")
    manifest = {
        "experiment": "vla-paired-comparison",
        "created_utc": utc_now(),
        "rl_controlbench_version": __version__,
        "inputs": [Path(run_a).as_posix(), Path(run_b).as_posix()],
        "models": [str(overall.iloc[0]["model_a"]), str(overall.iloc[0]["model_b"])],
        "method": {
            "unit": "(task_suite, task_id, episode, seed)",
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "interval": "percentile cluster bootstrap 95% CI for paired success difference",
            "p_value": "two-sided cluster sign-flip permutation test",
        },
        "outputs": {
            "summary": "vla_paired.csv",
            "by_condition": "vla_paired_by_condition.csv",
            "plot": plot_path,
            "report": "report.html",
        },
    }
    (out / "manifest.json").write_text(dumps_json(manifest), encoding="utf-8")
    return {
        "run_dir": str(out),
        "summary": overall,
        "by_condition": conditions,
        "manifest": manifest,
    }
