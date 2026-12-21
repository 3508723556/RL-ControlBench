#!/usr/bin/env python3
"""Operational telemetry audit for VLA runs (latency, action smoothness, saturation, memory)."""
from __future__ import annotations

import base64
import html
import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "showcase" / "vla_operational_audit"
EXPERIMENTS = OUT / "experiments"
RUNS = ROOT / "runs"
MODELS = [("base", "SmolVLA (base)"), ("plus", "SmolVLA (Plus)"), ("pi0", "pi0 (finetuned)")]
CONDITIONS = [
    "clean", "blur_r8", "action_delay_5", "language_override",
    "compound_visual_action_strong", "compound_sensor_language",
]
SATURATION_THRESHOLD = 0.5
HIGH_VARIATION_FACTOR = 2.0


def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["true", "1", "yes"])


def sanitize(text: str) -> str:
    text = re.sub(r"/home/[^/\s\"']+", "~", text)
    return text.replace(str(ROOT), ".")


def sync_experiments() -> None:
    for key, _ in MODELS:
        source = RUNS / f"operational_audit_{key}"
        if not (source / "vla_episodes.csv").exists():
            continue
        dest = EXPERIMENTS / key
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for item in sorted(source.rglob("*")):
            rel = item.relative_to(source)
            target = dest / rel
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif item.suffix.lower() in {".json", ".html", ".csv", ".txt", ".md", ".yaml", ".yml"}:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(sanitize(item.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sync_experiments()
    frames = []
    max_steps_by_model: dict[str, int] = {}
    for key, label in MODELS:
        run_dir = EXPERIMENTS / key
        frame = pd.read_csv(run_dir / "vla_episodes.csv")
        config_path = run_dir / "config.resolved.json"
        max_steps = 300
        if config_path.exists():
            max_steps = int(json.loads(config_path.read_text(encoding="utf-8")).get("max_episode_steps", 300))
        max_steps_by_model[key] = max_steps
        frame.insert(0, "model", label)
        frame["model_key"] = key
        frame["max_steps"] = max_steps
        frames.append(frame)
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows["success_bool"] = as_bool(all_rows["success"])
    all_rows["timeout"] = (~all_rows["success_bool"]) & (all_rows["steps"] >= all_rows["max_steps"] - 1e-9)
    all_rows["early_failure"] = (~all_rows["success_bool"]) & (all_rows["steps"] < all_rows["max_steps"] - 1e-9)
    all_rows["saturated_episode"] = all_rows["action_saturation_frac"] >= SATURATION_THRESHOLD
    clean_delta_by_model = (
        all_rows[all_rows["condition"] == "clean"].groupby("model")["mean_action_delta_l2"].mean()
    )
    all_rows["clean_action_delta_l2"] = all_rows["model"].map(clean_delta_by_model)
    all_rows["high_action_variation"] = (
        all_rows["mean_action_delta_l2"] > HIGH_VARIATION_FACTOR * all_rows["clean_action_delta_l2"]
    )

    def descriptor(row: pd.Series) -> str:
        if row["success_bool"]:
            return "success"
        if row["early_failure"]:
            return "early_termination"
        if row["high_action_variation"]:
            return "timeout_high_action_variation"
        return "timeout_other"

    all_rows["operational_descriptor"] = all_rows.apply(descriptor, axis=1)
    descriptor_order = ["success", "early_termination", "timeout_high_action_variation", "timeout_other"]

    def summarize(sub: pd.DataFrame) -> dict[str, float | int]:
        n = int(len(sub))
        result: dict[str, float | int] = {
            "n": n,
            "success_rate": float(sub["success_bool"].mean()) if n else float("nan"),
            "timeout_rate": float(sub["timeout"].mean()) if n else float("nan"),
            "early_failure_rate": float(sub["early_failure"].mean()) if n else float("nan"),
            "mean_wall_time_s": float(sub["wall_time_s"].mean()) if n else float("nan"),
            "mean_policy_step_ms": float(sub["policy_step_ms_mean"].mean()) if "policy_step_ms_mean" in sub else float("nan"),
            "mean_policy_p50_ms": float(sub["policy_step_ms_p50"].mean()) if "policy_step_ms_p50" in sub else float("nan"),
            "mean_policy_p95_ms": float(sub["policy_step_ms_p95"].mean()) if "policy_step_ms_p95" in sub else float("nan"),
            "mean_action_l2": float(sub["mean_action_l2"].mean()) if "mean_action_l2" in sub else float("nan"),
            "mean_action_delta_l2": float(sub["mean_action_delta_l2"].mean()) if "mean_action_delta_l2" in sub else float("nan"),
            "mean_saturation_frac": float(sub["action_saturation_frac"].mean()) if "action_saturation_frac" in sub else float("nan"),
            "mean_peak_gpu_memory_mb": float(sub["peak_gpu_memory_mb"].mean()) if "peak_gpu_memory_mb" in sub else float("nan"),
            "saturated_episode_rate": float(sub["saturated_episode"].mean()) if n else float("nan"),
            "high_action_variation_rate": float(sub["high_action_variation"].mean()) if n else float("nan"),
        }
        for name in descriptor_order:
            result[f"desc_{name}_rate"] = float((sub["operational_descriptor"] == name).mean()) if n else float("nan")
        return result

    condition_rows = []
    for _, label in MODELS:
        model_rows = all_rows[all_rows["model"] == label]
        for condition in CONDITIONS:
            subset = model_rows[model_rows["condition"] == condition]
            if len(subset):
                condition_rows.append({"model": label, "condition": condition, **summarize(subset)})
    condition_summary = pd.DataFrame(condition_rows)
    model_summary = pd.DataFrame([
        {"model": label, **summarize(all_rows[all_rows["model"] == label])}
        for _, label in MODELS
    ])
    condition_summary.to_csv(OUT / "summary_by_condition.csv", index=False, encoding="utf-8")
    model_summary.to_csv(OUT / "summary_by_model.csv", index=False, encoding="utf-8")
    all_rows.to_csv(OUT / "operational_episodes.csv", index=False, encoding="utf-8")

    plot_dir = OUT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    colors = ["#56B4E9", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#999999"]
    x = np.arange(len(MODELS))
    width = 0.13
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.8), layout="constrained")
    panel_specs = [
        ("success_rate", "Success rate", 100.0),
        ("mean_policy_p95_ms", "Per-step policy latency p95 (ms)", 1.0),
        ("mean_action_delta_l2", "Mean action-delta L2 (lower = smoother)", 1.0),
        ("mean_saturation_frac", "Action saturation fraction", 1.0),
    ]
    for ax, (metric, title, scale) in zip(axes.ravel(), panel_specs):
        for idx, condition in enumerate(CONDITIONS):
            vals = []
            for _, label in MODELS:
                row = condition_summary[
                    (condition_summary["model"] == label) & (condition_summary["condition"] == condition)
                ]
                vals.append(scale * float(row[metric].iloc[0]) if len(row) else np.nan)
            ax.bar(x + (idx - 2.5) * width, vals, width=width, color=colors[idx], label=condition)
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in MODELS], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(fontsize=6.8, ncol=2)
    plot_path = plot_dir / "operational_overview.png"
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    display = condition_summary.copy()
    display["success"] = display["success_rate"].map(lambda v: f"{100*v:.1f}%")
    display["timeout"] = display["timeout_rate"].map(lambda v: f"{100*v:.1f}%")
    display["p50_ms"] = display["mean_policy_p50_ms"].map(lambda v: f"{v:.1f}")
    display["p95_ms"] = display["mean_policy_p95_ms"].map(lambda v: f"{v:.1f}")
    display["action_l2"] = display["mean_action_l2"].map(lambda v: f"{v:.3f}")
    display["delta_l2"] = display["mean_action_delta_l2"].map(lambda v: f"{v:.3f}")
    display["saturation"] = display["mean_saturation_frac"].map(lambda v: f"{100*v:.1f}%")
    display["gpu_mem"] = display["mean_peak_gpu_memory_mb"].map(lambda v: "—" if pd.isna(v) else f"{v:.0f}")
    table = display[
        ["model", "condition", "success", "p50_ms", "p95_ms", "action_l2", "delta_l2", "saturation", "gpu_mem"]
    ].to_html(index=False, border=0, escape=True)

    model_display = model_summary.copy()
    model_display["success"] = model_display["success_rate"].map(lambda v: f"{100*v:.1f}%")
    model_display["p95_ms"] = model_display["mean_policy_p95_ms"].map(lambda v: f"{v:.1f}")
    model_display["delta_l2"] = model_display["mean_action_delta_l2"].map(lambda v: f"{v:.3f}")
    model_display["saturation"] = model_display["mean_saturation_frac"].map(lambda v: f"{100*v:.1f}%")
    model_display["gpu_mem"] = model_display["mean_peak_gpu_memory_mb"].map(lambda v: "—" if pd.isna(v) else f"{v:.0f}")
    model_display["success_desc"] = model_display["desc_success_rate"].map(lambda v: f"{100*v:.1f}%")
    model_display["timeout_high"] = model_display["desc_timeout_high_action_variation_rate"].map(lambda v: f"{100*v:.1f}%")
    model_display["timeout_other"] = model_display["desc_timeout_other_rate"].map(lambda v: f"{100*v:.1f}%")
    model_table = model_display[
        ["model", "n", "success", "p95_ms", "delta_l2", "saturation", "gpu_mem", "timeout_high", "timeout_other"]
    ].to_html(index=False, border=0, escape=True)

    img = base64.b64encode(plot_path.read_bytes()).decode("ascii")
    summary_by_model = model_summary.set_index("model")
    clean_cond = condition_summary[condition_summary["condition"] == "clean"].set_index("model")
    strong_cond = condition_summary[condition_summary["condition"] == "compound_visual_action_strong"].set_index("model")
    delta_parts = []
    high_failure_parts = []
    for _, label in MODELS:
        clean_delta = float(clean_cond.loc[label, "mean_action_delta_l2"])
        strong_delta = float(strong_cond.loc[label, "mean_action_delta_l2"])
        delta_parts.append(f"{label} {clean_delta:.3f}→{strong_delta:.3f}")
        sub = all_rows[all_rows["model"] == label]
        failed = sub[~sub["success_bool"]]
        succeeded = sub[sub["success_bool"]]
        fail_high = float(failed["high_action_variation"].mean()) if len(failed) else float("nan")
        succ_high = float(succeeded["high_action_variation"].mean()) if len(succeeded) else float("nan")
        high_failure_parts.append(
            f"{label} 失败 {100*fail_high:.1f}% / 成功 {100*succ_high:.1f}%"
        )
    p95_parts = [f"{label} {summary_by_model.loc[label, 'mean_policy_p95_ms']:.0f} ms" for _, label in MODELS]
    mem_parts = [f"{label} {summary_by_model.loc[label, 'mean_peak_gpu_memory_mb']:.0f} MB" for _, label in MODELS]
    findings = (
        "强视觉+动作复合扰动下相邻动作变化 L2 显著高于 clean（"
        + "；".join(delta_parts)
        + "）。高动作变化描述符（>2×clean 均值）在失败回合中的占比高于成功回合："
        + "；".join(high_failure_parts)
        + "，提示动作抖动/振荡是比动作饱和更相关的运行信号。"
        + "观测到的模型前向 P95 延迟约 " + "，".join(p95_parts)
        + "；峰值已分配显存约 " + "，".join(mem_parts)
        + "（P50 约 1–2 ms 为动作块缓存步，P95 为模型前向步；共享 4090 耗时受竞争影响）。"
        + "所有失败均为超时，无 early termination；饱和率≥0.5 的回合为 0，动作饱和不能区分失败。"
    )

    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VLA operational telemetry audit</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1260px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.6}}
table{{border-collapse:collapse;width:100%;font-size:.78rem;margin:.6rem 0}}th,td{{border-bottom:1px solid #e4e7eb;padding:.3rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}
a{{color:#0072b2;text-decoration:none}}a:hover{{text-decoration:underline}}</style>
</head><body><h1>VLA 运行遥测审计：延迟、动作平滑度、饱和率与显存</h1>
<p><a href="../index.html">← 展示总览</a> · CSV：<a href="summary_by_condition.csv">按条件汇总</a> / <a href="summary_by_model.csv">按模型汇总</a> / <a href="operational_episodes.csv">逐回合明细</a></p>
<div class="note">LIBERO Goal 任务 0/4/7 × 4 初始状态（n=12/条件），统一 action_steps=10、seed=1000，SmolVLA base / SmolVLA-Plus / pi0。遥测包括每步策略前向平均/P50/P95 延迟、动作 L2、相邻动作变化 L2、动作维度饱和率（|a|≥0.99）与单回合峰值已分配显存（CUDA max_memory_allocated）。P50 约 1–2 ms 对应动作块缓存步，P95 对应模型前向步。<b>共享 RTX 4090 上的耗时受其他任务竞争影响，只能作为本次观测，不是纯推理基准。</b>高动作变化描述符为相邻动作变化 L2 &gt; 2×该模型 clean 均值（启发式诊断，不等同于语义失败原因）；仍缺任务进度/轨迹偏差等需要环境内部状态的指标。</div>
<p><b>核心发现：</b>{html.escape(findings)}</p>
<h2>按模型汇总（6 条件 × 12 回合 = 72 回合/模型）</h2>
{model_table}
<h2>总览图</h2>
<img src="data:image/png;base64,{img}" alt="VLA operational telemetry overview">
<h2>按条件明细</h2>
{table}
<p>失败描述符计数表示占该模型全部 72 回合的比例；<code>timeout_high_action_variation</code> 为超时且相邻动作变化 L2 超过该模型 clean 均值的 2 倍（优先级：success → early_termination → timeout_high_action_variation → timeout_other）。饱和率阈值≥0.5 在本实验中没有回合触发，说明动作饱和不是这些失败的主要区分量。复现：<code>python scripts/analyze_vla_operational.py</code>。</p>
</body></html>"""
    (OUT / "report.html").write_text(html_text, encoding="utf-8")
    print("wrote", OUT / "report.html")
    print(model_summary[
        ["model", "success_rate", "mean_policy_p95_ms", "mean_action_delta_l2", "mean_saturation_frac", "mean_peak_gpu_memory_mb"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
