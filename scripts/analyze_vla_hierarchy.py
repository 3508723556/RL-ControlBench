#!/usr/bin/env python3
"""Task-hierarchical sensitivity analysis for the six-task VLA protocol.

Reads the committed per-episode CSVs under
``docs/showcase/vla_unified_tasks6/experiments/`` and writes task-level
bootstrap CIs and exact task-level sign-flip p-values alongside the existing
unit-level analysis.
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import pandas as pd

from rl_controlbench.embodied.vla_hierarchy import (
    build_hierarchical_paired_summary,
    summarize_single_run_hierarchical,
)
from rl_controlbench.embodied.vla_stats import adjust_pvalues_holm

ROOT = Path(__file__).resolve().parents[1]
SHOW = ROOT / "docs" / "showcase" / "vla_unified_tasks6"
OUT = SHOW / "hierarchical"
MODELS = {
    "base": "SmolVLA (base)",
    "plus": "SmolVLA (Plus)",
    "pi0": "pi0 (finetuned)",
}
SUITES = {
    "spatial": "libero_spatial",
    "goal": "libero_goal",
    "object": "libero_object",
    "long10": "libero_10",
}
PAIRS = (("base", "plus"), ("base", "pi0"), ("plus", "pi0"))


def run_dir(model_key: str, suite_key: str) -> Path:
    return SHOW / "experiments" / f"{model_key}_{suite_key}"


def load_run(model_key: str, suite_key: str) -> pd.DataFrame:
    path = run_dir(model_key, suite_key) / "vla_episodes.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    frame = pd.read_csv(path)
    frame["success"] = frame["success"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
    return frame


def write_report(model_df: pd.DataFrame, pair_df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = OUT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    labels = [
        f"{row.task_suite.replace('libero_', '')}: {row.model_a} - {row.model_b}"
        for row in pair_df.itertuples(index=False)
    ]
    y = np.arange(len(pair_df))
    fig, ax = plt.subplots(figsize=(8.4, 5.8), layout="constrained")
    ax.axvline(0.0, color="#7b8794", linestyle="--", linewidth=1.0)
    for idx, row in enumerate(pair_df.itertuples(index=False)):
        ax.plot([row.unit_ci95_low, row.unit_ci95_high], [idx + 0.12, idx + 0.12], color="#0072B2", lw=2.2)
        ax.plot([row.hier_ci95_low, row.hier_ci95_high], [idx - 0.12, idx - 0.12], color="#D55E00", lw=2.2)
        ax.plot(row.mean_diff, idx, color="#1f2933", marker="o", ms=4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Paired success difference (A - B)")
    n_tasks = int(pair_df["n_tasks"].max())
    ax.set_title(f"Unit-level vs task-hierarchical 95% CI ({n_tasks} tasks per suite)")
    ax.grid(axis="x", alpha=0.25)
    plot_path = plot_dir / "hierarchical_paired_forest.png"
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    pair_table = pair_df.assign(
        diff_pct=lambda d: (100 * d["mean_diff"]).round(1),
        unit_ci=lambda d: [
            f"[{100 * lo:.1f}, {100 * hi:.1f}]"
            for lo, hi in zip(d["unit_ci95_low"], d["unit_ci95_high"])
        ],
        hier_ci=lambda d: [
            f"[{100 * lo:.1f}, {100 * hi:.1f}]"
            for lo, hi in zip(d["hier_ci95_low"], d["hier_ci95_high"])
        ],
        task_p=lambda d: d["task_perm_p_two_sided"].map(lambda v: f"{v:.4f}"),
        task_holm=lambda d: d["p_holm_task"].map(lambda v: f"{v:.4f}"),
    )[
        ["task_suite", "model_a", "model_b", "diff_pct", "unit_ci", "hier_ci", "task_p", "task_holm"]
    ].to_html(index=False, border=0, escape=True)
    model_table = model_df[
        [
            "model", "task_suite", "n_units", "n_tasks", "overall_success",
            "overall_unit_ci95_low", "overall_unit_ci95_high",
            "overall_hier_ci95_low", "overall_hier_ci95_high",
        ]
    ].copy()
    for column in ("overall_success", "overall_unit_ci95_low", "overall_unit_ci95_high", "overall_hier_ci95_low", "overall_hier_ci95_high"):
        model_table[column] = (100 * model_table[column]).round(1)
    model_html = model_table.to_html(index=False, border=0, escape=True)
    significant = int((pair_df["p_holm_task"] < 0.05).sum())
    n_patterns = 1 << n_tasks
    min_p = 2.0 / n_patterns
    paired_path = SHOW / "paired_summary.csv"
    unit_sig_text = ""
    if paired_path.exists():
        paired = pd.read_csv(paired_path)
        unit_sig_text = f"（原有单元级 Holm 显著为 {int((paired['p_holm'] < 0.05).sum())}/{len(paired)}）"
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Task-hierarchical VLA sensitivity analysis</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1180px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.6}}
table{{border-collapse:collapse;width:100%;font-size:.8rem;margin:.6rem 0}}th,td{{border-bottom:1px solid #e4e7eb;padding:.35rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}</style>
</head><body><h1>Task-hierarchical sensitivity analysis</h1>
<p><a href="../report.html">← 返回总览</a> · 数据：<code>model_hierarchical_summary.csv</code> / <code>paired_hierarchical_summary.csv</code></p>
<div class="note">Wilson 区间与原有配对检验按 <code>(task, episode)</code> 单元计算，回答的是“已测任务集”上的问题；本页先按任务重采样、再在任务内重采样初始状态，并对 {n_tasks} 个任务做精确任务级符号翻转检验（2^{n_tasks}={n_patterns} 种符号模式），用于检验对“新任务”的外推。{n_tasks} 个任务时任务级最小双侧 p 为 {min_p:.5f}；12 组 Holm 首门槛为 0.00417。</div>
<h2>配对差异：单元级 vs 任务层级 95% CI</h2>
<img src="plots/hierarchical_paired_forest.png" alt="Unit-level versus task-hierarchical paired confidence intervals">
<p>任务级 Holm 显著：<b>{significant}/{len(pair_df)}</b>{unit_sig_text}。</p>
{pair_table}
<h2>单模型总体成功率（全部 5 条件）</h2>
{model_html}
<p>报告生成命令：<code>python scripts/analyze_vla_hierarchy.py --showcase {SHOW.name}</code>。</p>
</body></html>"""
    (OUT / "report.html").write_text(html_text, encoding="utf-8")


def main() -> None:
    global SHOW, OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--showcase", default="vla_unified_tasks6")
    args = parser.parse_args()
    SHOW = ROOT / "docs" / "showcase" / args.showcase
    OUT = SHOW / "hierarchical"
    OUT.mkdir(parents=True, exist_ok=True)
    model_rows = []
    pair_rows = []
    for suite_key, suite_name in SUITES.items():
        frames = {key: load_run(key, suite_key) for key in MODELS}
        for model_key, model_label in MODELS.items():
            summary = summarize_single_run_hierarchical(
                frames[model_key], n_resamples=2000, seed=2026
            )
            model_rows.append(
                {
                    "model": model_label,
                    "task_suite": suite_name,
                    "n_units": summary["n_units"],
                    "n_tasks": summary["n_tasks"],
                    **{k: v for k, v in summary.items() if k not in ("n_units", "n_tasks")},
                }
            )
        for key_a, key_b in PAIRS:
            row = build_hierarchical_paired_summary(
                frames[key_a], frames[key_b],
                labels=(MODELS[key_a], MODELS[key_b]),
                n_resamples=2000, seed=2026,
            )
            row["task_suite"] = suite_name
            row["suite_key"] = suite_key
            pair_rows.append(row)
    model_df = pd.DataFrame(model_rows)
    pair_df = pd.DataFrame(pair_rows)
    pair_df["p_holm_task"] = adjust_pvalues_holm(pair_df["task_perm_p_two_sided"].tolist())
    pair_df["hier_ci_width"] = pair_df["hier_ci95_high"] - pair_df["hier_ci95_low"]
    pair_df["unit_ci_width"] = pair_df["unit_ci95_high"] - pair_df["unit_ci95_low"]
    model_df.to_csv(OUT / "model_hierarchical_summary.csv", index=False, encoding="utf-8")
    pair_df.to_csv(OUT / "paired_hierarchical_summary.csv", index=False, encoding="utf-8")
    write_report(model_df, pair_df)
    print("wrote", OUT / "model_hierarchical_summary.csv")
    print("wrote", OUT / "paired_hierarchical_summary.csv")
    print("task-level Holm-significant pairs:", int((pair_df["p_holm_task"] < 0.05).sum()), "/", len(pair_df))


if __name__ == "__main__":
    main()
