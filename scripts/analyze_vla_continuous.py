#!/usr/bin/env python3
"""Continuous and operational VLA metrics from committed per-episode CSVs.

Adds secondary metrics beyond binary success: time-to-success steps, timeout
rate, wall-clock episode time and maximum absolute action. These are computed
from the existing six-task protocol without rerunning any model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHOW = ROOT / "docs" / "showcase" / "vla_unified_tasks6"
OUT = SHOW / "extended"
EXPERIMENTS = SHOW / "experiments"
MODELS = {"base": "SmolVLA (base)", "plus": "SmolVLA (Plus)", "pi0": "pi0 (finetuned)"}
SUITES = {
    "spatial": ("libero_spatial", 280),
    "goal": ("libero_goal", 300),
    "object": ("libero_object", 280),
    "long10": ("libero_10", 520),
}


def summarize(frame: pd.DataFrame, max_steps: int) -> dict[str, float | int]:
    success = frame["success"].astype(str).str.lower().isin(["true", "1", "yes"]).to_numpy()
    steps = frame["steps"].to_numpy(dtype=float)
    wall = frame["wall_time_s"].to_numpy(dtype=float)
    actions = frame["max_abs_action"].to_numpy(dtype=float)
    success_steps = steps[success]
    timeout = (~success) & (steps >= max_steps - 1e-9)
    early_fail = (~success) & (steps < max_steps - 1e-9)
    n = int(len(frame))
    return {
        "n": n,
        "success_rate": float(np.mean(success)) if n else float("nan"),
        "mean_steps": float(np.mean(steps)) if n else float("nan"),
        "mean_success_steps": float(np.mean(success_steps)) if len(success_steps) else float("nan"),
        "median_success_steps": float(np.median(success_steps)) if len(success_steps) else float("nan"),
        "timeout_rate": float(np.mean(timeout)) if n else float("nan"),
        "early_fail_rate": float(np.mean(early_fail)) if n else float("nan"),
        "mean_wall_time_s": float(np.mean(wall)) if n else float("nan"),
        "median_wall_time_s": float(np.median(wall)) if n else float("nan"),
        "mean_max_abs_action": float(np.mean(actions)) if n else float("nan"),
    }


def main() -> None:
    global SHOW, OUT, EXPERIMENTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--showcase", default="vla_unified_tasks6")
    args = parser.parse_args()
    SHOW = ROOT / "docs" / "showcase" / args.showcase
    OUT = SHOW / "extended"
    EXPERIMENTS = SHOW / "experiments"
    OUT.mkdir(parents=True, exist_ok=True)
    condition_rows = []
    scope_rows = []
    for suite_key, (suite_name, max_steps) in SUITES.items():
        for model_key, model_label in MODELS.items():
            frame = pd.read_csv(EXPERIMENTS / f"{model_key}_{suite_key}" / "vla_episodes.csv")
            frame["success"] = frame["success"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
            base_info = {"model": model_label, "task_suite": suite_name, "max_steps": max_steps}
            scopes = {
                "overall": frame,
                "clean": frame[frame["condition"] == "clean"],
                "perturbed": frame[frame["condition"] != "clean"],
            }
            for scope, subset in scopes.items():
                scope_rows.append({**base_info, "scope": scope, **summarize(subset, max_steps)})
            for condition, subset in frame.groupby("condition", sort=False):
                condition_rows.append(
                    {**base_info, "condition": str(condition), **summarize(subset, max_steps)}
                )
    scope_df = pd.DataFrame(scope_rows)
    condition_df = pd.DataFrame(condition_rows)
    scope_df.to_csv(OUT / "continuous_scope_summary.csv", index=False, encoding="utf-8")
    condition_df.to_csv(OUT / "continuous_condition_summary.csv", index=False, encoding="utf-8")

    display = scope_df[scope_df["scope"].isin(["clean", "perturbed"])].copy()
    display["success"] = display["success_rate"].map(lambda v: f"{100*v:.1f}%")
    display["timeout"] = display["timeout_rate"].map(lambda v: f"{100*v:.1f}%")
    display["early_fail"] = display["early_fail_rate"].map(lambda v: f"{100*v:.1f}%")
    display["success_steps"] = display["mean_success_steps"].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}")
    display["wall_time"] = display["mean_wall_time_s"].map(lambda v: f"{v:.1f}")
    display["max_action"] = display["mean_max_abs_action"].map(lambda v: f"{v:.3f}")
    table = display[
        ["model", "task_suite", "scope", "success", "success_steps", "timeout", "early_fail", "wall_time", "max_action"]
    ].to_html(index=False, border=0, escape=True)
    max_tasks = 0
    for suite_key in SUITES:
        p = EXPERIMENTS / f"base_{suite_key}" / "vla_episodes.csv"
        if p.exists():
            max_tasks = max(max_tasks, int(pd.read_csv(p, usecols=["task_id"])["task_id"].nunique()))
    title_tasks = f"{max_tasks} 任务" if max_tasks else "统一任务"
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VLA continuous and operational metrics</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1260px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.6}}
table{{border-collapse:collapse;width:100%;font-size:.78rem;margin:.6rem 0}}th,td{{border-bottom:1px solid #e4e7eb;padding:.3rem;text-align:center}}
th{{background:#f0f4f8}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}</style>
</head><body><h1>VLA 连续与运行指标（{title_tasks}协议）</h1>
<p><a href="../report.html">← 返回总览</a> · <a href="mixed_effects_report.html">混合效应模型</a> · CSV：<a href="continuous_scope_summary.csv">clean/perturbed 汇总</a> / <a href="continuous_condition_summary.csv">逐条件</a></p>
<div class="note">从已提交的逐回合 CSV 直接计算，无需重跑模型。指标包括：成功率、平均成功步数（time-to-success）、超时率（失败且跑满 max_steps）、早失败率（失败且未跑满）、平均回合 wall time（包含环境步进与策略推理，不能等同于纯推理延迟）和平均最大绝对动作。仍缺逐任务轨迹偏差、任务进度与约束违反等需要额外遥测的指标。</div>
{table}
<p>复现：<code>python scripts/analyze_vla_continuous.py --showcase {SHOW.name}</code>。</p>
</body></html>"""
    (OUT / "continuous_metrics_report.html").write_text(html_text, encoding="utf-8")
    print("wrote", OUT / "continuous_scope_summary.csv")
    print(scope_df[scope_df["scope"] == "overall"][["model", "task_suite", "success_rate", "mean_success_steps", "timeout_rate", "mean_wall_time_s", "mean_max_abs_action"]].to_string(index=False))


if __name__ == "__main__":
    main()
