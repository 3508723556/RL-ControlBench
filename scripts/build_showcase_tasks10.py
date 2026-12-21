#!/usr/bin/env python3
"""Build the full 10-task LIBERO unified VLA showcase from tasks6 + tasks10 runs."""
from __future__ import annotations

import base64
import html as html_lib
import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from rl_controlbench.embodied import (
    adjust_pvalues_holm,
    compare_vla_runs,
    merge_vla_runs,
    regenerate_vla_outputs,
    run_paired_vla_comparison,
    run_vla_scorecard,
    vla_config_from_dict,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SHOW = ROOT / "docs" / "showcase" / "vla_unified_tasks10"
MODELS = [("base", "SmolVLA (base)"), ("plus", "SmolVLA (Plus)"), ("pi0", "pi0 (finetuned)")]
SUITES = ["spatial", "goal", "object", "long10"]
SUITE_TITLES = {"spatial": "Spatial", "goal": "Goal", "object": "Object", "long10": "Long-10"}
SUITE_COLORS = {"spatial": "#0072B2", "goal": "#D55E00", "object": "#009E73", "long10": "#CC79A7"}
OLD6_DIR = {
    ("spatial", "base"): "unified_tasks6_base_spatial", ("spatial", "plus"): "unified_tasks6_plus_spatial", ("spatial", "pi0"): "unified_tasks6_pi0_spatial",
    ("goal", "base"): "unified_tasks6_base_goal", ("goal", "plus"): "unified_tasks6_plus_goal", ("goal", "pi0"): "unified_tasks6_pi0_goal",
    ("object", "base"): "unified_tasks6_base_object", ("object", "plus"): "unified_tasks6_plus_object", ("object", "pi0"): "unified_tasks6_pi0_object",
    ("long10", "base"): "unified_tasks6_base_long10", ("long10", "plus"): "unified_tasks6_plus_long10", ("long10", "pi0"): "unified_tasks6_pi0_long10",
}
NEW4_DIR = {
    ("spatial", "base"): "tasks10_base_spatial", ("spatial", "plus"): "tasks10_plus_spatial", ("spatial", "pi0"): "tasks10_pi0_spatial",
    ("goal", "base"): "tasks10_base_goal", ("goal", "plus"): "tasks10_plus_goal", ("goal", "pi0"): "tasks10_pi0_goal",
    ("object", "base"): "tasks10_base_object", ("object", "plus"): "tasks10_plus_object", ("object", "pi0"): "tasks10_pi0_object",
    ("long10", "base"): "tasks10_base_long10", ("long10", "plus"): "tasks10_plus_long10", ("long10", "pi0"): "tasks10_pi0_long10",
}


def sanitize_text(text: str) -> str:
    text = re.sub(r"/home/[^/\s\"']+", "~", text)
    text = re.sub(r"C:[\\/]+Users[\\/]+[^\\/\"']+[\\/]*", "~/", text)
    return text.replace(str(ROOT), ".")


def copy_and_sanitize(src: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.rglob("*")):
        rel = item.relative_to(src)
        target = dest / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.suffix.lower() in {".json", ".html", ".csv", ".txt", ".md", ".yaml", ".yml"}:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(sanitize_text(item.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def merged_dir(suite: str, key: str) -> Path:
    return RUNS / f"unified_tasks10_{key}_{suite}"


def main() -> None:
    for suite in SUITES:
        for key, _ in MODELS:
            old = RUNS / OLD6_DIR[(suite, key)]
            new = RUNS / NEW4_DIR[(suite, key)]
            if not (old / "vla_episodes.csv").exists():
                raise FileNotFoundError(f"missing 6-task run {old}")
            if not (new / "vla_episodes.csv").exists():
                raise FileNotFoundError(f"missing 4-task expansion run {new}")
            resolved = json.loads((old / "config.resolved.json").read_text(encoding="utf-8"))
            config = vla_config_from_dict(resolved)
            config.name = f"unified-tasks10-{key}-{suite}"
            config.description = (
                f"Full 10-task unified protocol on LIBERO {suite}: tasks 0-9 x "
                f"{8 if suite in ('spatial', 'goal') else 4} initial states x 5 conditions, "
                "action_steps=10, seed=1000."
            )
            config.task_ids = list(range(10))
            config.episode_start = 0
            config.n_episodes = 8 if suite in ("spatial", "goal") else 4
            merge_vla_runs([old, new], merged_dir(suite, key), config=config, overwrite=True)

    if SHOW.exists():
        shutil.rmtree(SHOW)
    SHOW.mkdir(parents=True, exist_ok=True)
    for suite in SUITES:
        for key, _ in MODELS:
            run_dir = merged_dir(suite, key)
            resolved = json.loads((run_dir / "config.resolved.json").read_text(encoding="utf-8"))
            regenerate_vla_outputs(run_dir, vla_config_from_dict(resolved))
            copy_and_sanitize(run_dir, SHOW / "experiments" / f"{key}_{suite}")

    score_inputs = [merged_dir(s, k) for s in SUITES for k, _ in MODELS]
    score_labels = [f"{label} · {s}" for s in SUITES for _, label in MODELS]
    score_result = run_vla_scorecard(score_inputs, RUNS / "vla-tasks10-scorecard", labels=score_labels, overwrite=True)
    copy_and_sanitize(RUNS / "vla-tasks10-scorecard", SHOW / "scorecard")
    scorecard = score_result["scorecard"].drop(columns=["run_dir"])
    print("SCORECARD\n", scorecard.to_string(index=False))

    for suite in SUITES:
        inputs = [merged_dir(suite, k) for k, _ in MODELS]
        labels = [label for _, label in MODELS]
        out = RUNS / f"vla-tasks10-compare-{suite}"
        compare_vla_runs(inputs, out, labels=labels, overwrite=True)
        copy_and_sanitize(out, SHOW / "comparisons" / suite)

    pair_rows, condition_rows = [], []
    for suite in SUITES:
        for a, b in [("base", "plus"), ("base", "pi0"), ("plus", "pi0")]:
            tag = f"{suite}__{a}_vs_{b}"
            out = RUNS / f"vla-tasks10-paired-{tag}"
            result = run_paired_vla_comparison(
                merged_dir(suite, a), merged_dir(suite, b), out,
                labels=[dict(MODELS)[a], dict(MODELS)[b]], n_resamples=2000, seed=0, overwrite=True,
            )
            copy_and_sanitize(out, SHOW / "pairs" / tag)
            row = result["summary"].iloc[0].to_dict()
            row["suite"], row["tag"] = suite, tag
            pair_rows.append(row)
            cond_frame = result["by_condition"].copy()
            cond_frame["suite"], cond_frame["tag"] = suite, tag
            condition_rows.append(cond_frame)
    paired = pd.DataFrame(pair_rows)
    paired["p_holm"] = adjust_pvalues_holm(paired["perm_p_two_sided"].tolist())
    cols = [
        "suite", "tag", "model_a", "model_b", "n_matched_episodes", "n_units", "n_tasks",
        "success_a", "success_b", "mean_diff", "diff_ci95_low", "diff_ci95_high",
        "perm_p_two_sided", "p_holm", "only_a", "only_b", "both_success", "both_fail",
    ]
    paired[cols].to_csv(SHOW / "paired_summary.csv", index=False, encoding="utf-8")
    print("PAIRED\n", paired[cols].to_string(index=False))
    condition_all = pd.concat(condition_rows, ignore_index=True)
    condition_all["p_holm"] = adjust_pvalues_holm(condition_all["perm_p_two_sided"].tolist())
    condition_all.to_csv(SHOW / "paired_by_condition.csv", index=False, encoding="utf-8")

    task_rows = []
    for suite in SUITES:
        for key, label in MODELS:
            frame = pd.read_csv(merged_dir(suite, key) / "vla_task_summary.csv")
            for _, r in frame.iterrows():
                task_rows.append({
                    "suite": suite, "model": label, "task_id": int(r["task_id"]),
                    "task_name": str(r["task_name"]), "condition": str(r["condition"]),
                    "n": int(r["n"]), "n_success": int(r["n_success"]),
                    "success_rate": float(r["success_rate"]),
                })
    pd.DataFrame(task_rows).to_csv(SHOW / "task_success_summary.csv", index=False, encoding="utf-8")

    plots_dir = SHOW / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    y = list(range(len(paired)))
    diffs = paired["mean_diff"].to_numpy(float)
    lows, highs = paired["diff_ci95_low"].to_numpy(float), paired["diff_ci95_high"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(9.8, 5.4), layout="constrained")
    ax.axvline(0.0, color="#7b8794", linestyle="--", linewidth=1.0)
    ax.errorbar(diffs, y, xerr=[diffs - lows, highs - diffs], fmt="o", color="#1f2933", ecolor="#52606d", capsize=3, zorder=2)
    ax.scatter(diffs, y, c=[SUITE_COLORS[s] for s in paired["suite"]], s=46, zorder=3)
    labels = [f"{SUITE_TITLES[r['suite']]} · {r['model_a']} − {r['model_b']} (k={int(r['n_units'])})" for _, r in paired.iterrows()]
    for i, (value, row) in enumerate(zip(diffs, paired.itertuples(index=False))):
        ax.annotate(f"{100 * value:+.1f} pts (Holm p={row.p_holm:.3f})", (value, i), xytext=(8, 0), textcoords="offset points", va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Paired success difference (model A − model B), 10 tasks per suite")
    ax.set_title("10-task unified VLA protocol: Spatial/Goal k=80, Object/Long-10 k=40")
    ax.grid(axis="x", alpha=0.25)
    overview_plot = plots_dir / "vla_tasks10_overview.png"
    fig.savefig(overview_plot, dpi=220, bbox_inches="tight")
    plt.close(fig)

    score_rows = []
    for _, r in scorecard.iterrows():
        score_rows.append(
            "<tr>"
            f"<td>{html_lib.escape(str(r['model']))}</td><td>{html_lib.escape(str(r['task_suite']))}</td>"
            f"<td>{100 * r['nominal_success']:.1f}%</td><td>{100 * r['mean_perturbed_success']:.1f}%</td>"
            f"<td>{html_lib.escape(str(r['worst_condition']))} ({100 * r['worst_condition_success']:.1f}%)</td>"
            f"<td>{float(r['robustness_retention']):.3f}</td><td>{100 * r['performance_drop']:+.1f} pts</td>"
            f"<td>{int(r['n_episodes'])}</td></tr>"
        )
    pair_html = []
    for _, r in paired.iterrows():
        pair_html.append(
            "<tr>"
            f"<td>{SUITE_TITLES[r['suite']]}</td><td>{html_lib.escape(r['model_a'])} − {html_lib.escape(r['model_b'])}</td>"
            f"<td>{int(r['n_units'])}</td><td>{int(r['n_tasks'])}</td><td>{int(r['n_matched_episodes'])}</td>"
            f"<td>{100 * r['success_a']:.1f}%</td><td>{100 * r['success_b']:.1f}%</td>"
            f"<td>{100 * r['mean_diff']:+.1f} pts</td>"
            f"<td>[{100 * r['diff_ci95_low']:+.1f}, {100 * r['diff_ci95_high']:+.1f}]</td>"
            f"<td>{r['perm_p_two_sided']:.3f}</td><td>{r['p_holm']:.3f}</td>"
            f'<td><a href="pairs/{html_lib.escape(r["tag"])}/report.html">report</a></td></tr>'
        )
    image_b64 = base64.b64encode(overview_plot.read_bytes()).decode("ascii")
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>RL-ControlBench — 10-task unified VLA protocol</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1320px;margin:2rem auto;padding:0 1rem;color:#1f2933}}
table{{border-collapse:collapse;width:100%;font-size:.8rem}}th,td{{border-bottom:1px solid #e4e7eb;padding:.35rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#eff6ff;border-left:4px solid #1d4ed8;padding:.7rem 1rem;color:#1e3a8a;margin:1rem 0}}a{{color:#0072b2;text-decoration:none}}a:hover{{text-decoration:underline}}</style>
</head><body><h1>完整 10 任务统一 VLA 协议（Spatial/Goal k=80，Object/Long-10 k=40）</h1>
<p>四个 LIBERO 套件全部 10 个任务（0–9）× 5 条件 × 三模型统一 <code>action_steps=10</code>：Spatial/Goal 每任务 8 初始状态 = 80 聚类、n=80/条件；Object/Long-10 每任务 4 初始状态 = 40 聚类、n=40/条件。每模型 1200 回合，三模型共 3600 回合。</p>
<div class="note">配对差为 model A − model B；置信区间与 p 值在聚类层级计算（2000 次 bootstrap / 符号翻转置换），整体 Holm 校正覆盖 12 组配对（4 套件 × 3 对），逐条件 Holm 覆盖 60 组。任务层级精确检验现覆盖 10 个任务（2¹⁰=1024 种符号模式，最小双侧 p=0.001953 < 12 组 Holm 首门槛 0.00417），但仍需结合效应量与任务抽样范围阅读。</div>
<h2>配对总览</h2><img src="data:image/png;base64,{image_b64}" alt="10-task unified paired overview">
<h2>配对检验结果（整体窗口）</h2><div style="overflow-x:auto"><table>
<tr><th>套件</th><th>对比</th><th>聚类数</th><th>任务数</th><th>匹配回合</th><th>A 成功</th><th>B 成功</th><th>配对差</th><th>95% CI (pts)</th><th>置换 p</th><th>Holm p（12 组内）</th><th>详情</th></tr>
{''.join(pair_html)}
</table></div>
<h2>鲁棒性评分卡（10 任务）</h2><div style="overflow-x:auto"><table>
<tr><th>模型</th><th>套件</th><th>clean</th><th>平均扰动</th><th>最差条件</th><th>保持率</th><th>性能下降</th><th>总回合</th></tr>
{''.join(score_rows)}
</table></div>
<h2>扩展分析</h2>
<ul>
<li><a href="hierarchical/report.html">任务层级 bootstrap 与精确任务级符号翻转（10 任务）</a></li>
<li><a href="extended/mixed_effects_report.html">任务随机截距 Logistic 混合模型（10 任务）</a></li>
<li><a href="extended/continuous_metrics_report.html">连续与运行指标（10 任务）</a></li>
<li><a href="paired_summary.csv">paired_summary.csv</a> · <a href="paired_by_condition.csv">paired_by_condition.csv</a> · <a href="task_success_summary.csv">task_success_summary.csv</a></li>
</ul>
<footer style="color:#52606d;font-size:.85rem;margin-top:2rem;border-top:1px solid #d9e2ec;padding-top:1rem">RL-ControlBench Contributors · MIT License · 本页为离线自包含文件，不加载外部脚本、样式或字体。</footer>
</body></html>"""
    (SHOW / "report.html").write_text(html_text, encoding="utf-8")
    print("tasks10 showcase built at", SHOW)


if __name__ == "__main__":
    main()
