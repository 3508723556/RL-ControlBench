#!/usr/bin/env python3
"""Task random-intercept logistic mixed model for the six-task VLA protocol.

Fits, per LIBERO suite, a Bernoulli-logit model with fixed effects for model and
condition and a task-level random intercept (statsmodels BinomialBayesMixedGLM,
variational Bayes). This complements the exact task-level sign-flip test: the
latter is assumption-light but discrete, while the mixed model borrows strength
across tasks and conditions under a parametric random-effects assumption.
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
SHOW = ROOT / "docs" / "showcase" / "vla_unified_tasks6"
OUT = SHOW / "extended"
EXPERIMENTS = SHOW / "experiments"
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


def main() -> None:
    global SHOW, OUT, EXPERIMENTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--showcase", default="vla_unified_tasks6")
    args = parser.parse_args()
    SHOW = ROOT / "docs" / "showcase" / args.showcase
    OUT = SHOW / "extended"
    EXPERIMENTS = SHOW / "experiments"
    try:
        import statsmodels.api as sm
    except ImportError as exc:
        raise SystemExit("Install statsmodels (pip install statsmodels>=0.14) to run this script") from exc

    OUT.mkdir(parents=True, exist_ok=True)
    model_rows = []
    condition_rows = []
    variance_rows = []
    for suite_key, suite_name in SUITES.items():
        frames = []
        for key, label in MODELS.items():
            path = EXPERIMENTS / f"{key}_{suite_key}" / "vla_episodes.csv"
            frame = pd.read_csv(path)
            frame["model"] = label
            frames.append(frame)
        data = pd.concat(frames, ignore_index=True)
        data["success"] = data["success"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
        data["task"] = data["task_id"].astype(str)
        formula = (
            "success ~ C(model, Treatment(reference='SmolVLA (base)')) "
            "+ C(condition, Treatment(reference='clean'))"
        )
        model = sm.BinomialBayesMixedGLM.from_formula(
            formula, {"task": "0 + C(task)"}, data, vcp_p=1.0, fe_p=0.5
        )
        result = model.fit_vb(verbose=False)
        names = list(result.model.exog_names)
        means = np.asarray(result.fe_mean, dtype=float)
        sds = np.asarray(result.fe_sd, dtype=float)
        for name, mean, sd in zip(names, means, sds):
            if "C(model" in name and "[T." in name:
                contrast = name.split("[T.", 1)[1].rstrip("]")
                model_rows.append(
                    {
                        "task_suite": suite_name,
                        "n_observations": int(len(data)),
                        "n_tasks": int(data["task_id"].nunique()),
                        "reference": "SmolVLA (base)",
                        "comparison": f"{contrast} vs SmolVLA (base)",
                        "log_odds_mean": float(mean),
                        "log_odds_sd": float(sd),
                        "odds_ratio": float(np.exp(mean)),
                        "ci95_low": float(np.exp(mean - 1.96 * sd)),
                        "ci95_high": float(np.exp(mean + 1.96 * sd)),
                        "post_prob_or_gt_1": float(norm.cdf(mean / sd)) if sd > 0 else float("nan"),
                        "condition_reference": "clean",
                    }
                )
            elif "C(condition" in name and "[T." in name:
                contrast = name.split("[T.", 1)[1].rstrip("]")
                condition_rows.append(
                    {
                        "task_suite": suite_name,
                        "condition": contrast,
                        "reference": "clean",
                        "log_odds_mean": float(mean),
                        "log_odds_sd": float(sd),
                        "odds_ratio": float(np.exp(mean)),
                        "ci95_low": float(np.exp(mean - 1.96 * sd)),
                        "ci95_high": float(np.exp(mean + 1.96 * sd)),
                    }
                )
        log_sd = float(result.vcp_mean[0])
        log_sd_sd = float(result.vcp_sd[0])
        variance_rows.append(
            {
                "task_suite": suite_name,
                "n_tasks": int(data["task_id"].nunique()),
                "task_random_intercept_sd": float(np.exp(log_sd)),
                "ci95_low": float(np.exp(log_sd - 1.96 * log_sd_sd)),
                "ci95_high": float(np.exp(log_sd + 1.96 * log_sd_sd)),
            }
        )

    model_df = pd.DataFrame(model_rows)
    condition_df = pd.DataFrame(condition_rows)
    variance_df = pd.DataFrame(variance_rows)
    model_df.to_csv(OUT / "mixed_effects_model_effects.csv", index=False, encoding="utf-8")
    condition_df.to_csv(OUT / "mixed_effects_condition_effects.csv", index=False, encoding="utf-8")
    variance_df.to_csv(OUT / "mixed_effects_task_variance.csv", index=False, encoding="utf-8")

    display = model_df.copy()
    display["OR (95% credible interval)"] = [
        f"{or_:.2f} [{lo:.2f}, {hi:.2f}]"
        for or_, lo, hi in zip(display["odds_ratio"], display["ci95_low"], display["ci95_high"])
    ]
    display["P(OR>1)"] = display["post_prob_or_gt_1"].map(lambda v: f"{v:.3f}")
    table = display[["task_suite", "comparison", "OR (95% credible interval)", "P(OR>1)"]].to_html(
        index=False, border=0, escape=True
    )
    var_table = variance_df.copy()
    for column in ("task_random_intercept_sd", "ci95_low", "ci95_high"):
        var_table[column] = var_table[column].map(lambda v: f"{v:.3f}")
    var_html = var_table.to_html(index=False, border=0, escape=True)
    n_tasks = int(variance_df["n_tasks"].max())
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VLA task random-intercept mixed model</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1080px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.6}}
table{{border-collapse:collapse;width:100%;font-size:.84rem;margin:.6rem 0}}th,td{{border-bottom:1px solid #e4e7eb;padding:.36rem;text-align:center}}
th{{background:#f0f4f8}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}</style>
</head><body><h1>VLA 任务随机截距 Logistic 混合模型</h1>
<p><a href="../report.html">← 返回总览</a> · <a href="../hierarchical/report.html">任务层级敏感性</a> · CSV：<a href="mixed_effects_model_effects.csv">模型效应</a> / <a href="mixed_effects_condition_effects.csv">条件效应</a> / <a href="mixed_effects_task_variance.csv">任务方差</a></p>
<div class="note">每个套件单独拟合 Bernoulli-logit 混合模型：固定效应为 model + condition（参考分别为 SmolVLA base 与 clean），随机效应为 task_id 随机截距；采用 statsmodels <code>BinomialBayesMixedGLM</code> 变分贝叶斯近似。OR 与 95% 可信区间来自后验均值 ±1.96 后验 SD。每套件 {n_tasks} 个任务；方差参数本身仍有不确定性，该分析是对精确任务级符号翻转检验的参数化补充，不替代后者。</div>
<h2>模型效应（相对 SmolVLA base，跨条件平均）</h2>
{table}
<h2>任务随机截距标准差</h2>
{var_html}
<p>复现：<code>python scripts/analyze_vla_mixed_effects.py</code>（需 <code>statsmodels>=0.14</code>）。</p>
</body></html>"""
    (OUT / "mixed_effects_report.html").write_text(html_text, encoding="utf-8")
    print("wrote", OUT / "mixed_effects_model_effects.csv")
    print(model_df.to_string(index=False))


if __name__ == "__main__":
    main()
