#!/usr/bin/env python3
"""Deep-ensemble uncertainty calibration and long-horizon world-model audit.

Runs the existing locomotion world-model ensembles for horizons up to 100,
records ensemble disagreement, and evaluates an isotropic Gaussian predictive
distribution on a held-out episode split (even episodes calibrate residual
variance, odd episodes evaluate NLL/coverage and uncertainty-error ranking).
"""
from __future__ import annotations

import base64
import html
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rl_controlbench.embodied.locomotion_world_model import run_locomotion_benchmark

OUT = ROOT / "docs" / "showcase" / "world_model_uncertainty"
RUNS = ROOT / "runs" / "world_model_uncertainty"
HORIZONS = (1, 5, 10, 20, 50, 100)
ENVS = [
    ("walker2d", "Walker2d 300k", "models/sac_walker2d.zip", "models/world_model_mujoco_walker2d.pt", 17),
    ("ant", "Ant 80k (floor=0.05)", "models/sac_ant.zip", "models/world_model_mujoco_ant_robust.pt", 105),
    ("hopper", "Hopper 120k", "models/sac_hopper.zip", "models/world_model_mujoco_hopper.pt", 11),
    ("humanoid", "Humanoid 250k", "models/sac_humanoid.zip", "models/world_model_mujoco_humanoid.pt", 348),
]
KEY_CONDITIONS = ["nominal", "obs_noise_0.02", "action_delay_2", "mass_0.9"]


def calibrate_ensemble(frame: pd.DataFrame, obs_dim: int) -> pd.DataFrame:
    rows = []
    for (env, condition, horizon), group in frame.groupby(["env", "condition", "horizon"], sort=False):
        calibration = group[group["episode"] % 2 == 0]
        test = group[group["episode"] % 2 == 1]
        if calibration.empty or test.empty:
            continue
        episodic_var = calibration["ensemble_std_norm"].to_numpy(dtype=float) ** 2
        residual_var = float(np.mean(calibration["nmse"].to_numpy(dtype=float) - episodic_var))
        residual_var = max(residual_var, 1e-6)
        variance = np.maximum(test["ensemble_std_norm"].to_numpy(dtype=float) ** 2 + residual_var, 1e-6)
        nmse = test["nmse"].to_numpy(dtype=float)
        nll_per_dim = 0.5 * (np.log(2.0 * np.pi * variance) + nmse / variance)
        chi2_stat = obs_dim * nmse / variance
        lo90, hi90 = chi2.ppf(0.05, obs_dim), chi2.ppf(0.95, obs_dim)
        lo95, hi95 = chi2.ppf(0.025, obs_dim), chi2.ppf(0.975, obs_dim)
        rho, rho_p = spearmanr(
            test["ensemble_std_norm"].to_numpy(dtype=float), np.sqrt(nmse)
        )
        median_std = float(np.median(test["ensemble_std_norm"].to_numpy(dtype=float)))
        high = test[test["ensemble_std_norm"] > median_std]
        low = test[test["ensemble_std_norm"] <= median_std]
        ratio = (
            float(high["nmse"].mean() / low["nmse"].mean())
            if len(high) and len(low) and low["nmse"].mean() > 0 else float("nan")
        )
        rows.append(
            {
                "env": env,
                "condition": condition,
                "horizon": int(horizon),
                "obs_dim": int(obs_dim),
                "n_calibration": int(len(calibration)),
                "n_test": int(len(test)),
                "residual_var": residual_var,
                "test_nmse": float(np.mean(nmse)),
                "mean_ensemble_std_norm": float(test["ensemble_std_norm"].mean()),
                "gaussian_nll_per_dim": float(np.mean(nll_per_dim)),
                "coverage_90": float(np.mean((chi2_stat >= lo90) & (chi2_stat <= hi90))),
                "coverage_95": float(np.mean((chi2_stat >= lo95) & (chi2_stat <= hi95))),
                "spearman_rho_std_vs_error": float(rho) if np.isfinite(rho) else float("nan"),
                "spearman_p": float(rho_p) if np.isfinite(rho_p) else float("nan"),
                "high_low_half_nmse_ratio": ratio,
            }
        )
    return pd.DataFrame(rows)


def make_plots(summary: pd.DataFrame, calibration: pd.DataFrame) -> tuple[Path, Path]:
    plot_dir = OUT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "nominal": "#0072B2", "obs_noise_0.02": "#D55E00",
        "action_delay_2": "#009E73", "mass_0.9": "#CC79A7",
    }
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.0), layout="constrained")
    for ax, (env, title, *_rest) in zip(axes.ravel(), ENVS):
        sub = summary[(summary["env"] == env) & (summary["condition"].isin(KEY_CONDITIONS))]
        for condition in KEY_CONDITIONS:
            group = sub[sub["condition"] == condition].sort_values("horizon")
            if group.empty:
                continue
            ax.plot(
                group["horizon"], group["nmse_mean"], marker="o", markersize=3.5,
                color=colors[condition], label=condition,
            )
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Open-loop rollout horizon (steps)")
        ax.set_ylabel("NMSE (log scale)")
        ax.grid(alpha=0.25, which="both")
    axes[0, 0].legend(fontsize=7.5)
    long_path = plot_dir / "long_horizon_nmse.png"
    fig.savefig(long_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.0), layout="constrained")
    for ax, (env, title, *_rest) in zip(axes.ravel(), ENVS):
        sub = calibration[(calibration["env"] == env) & (calibration["condition"] == "nominal")].sort_values("horizon")
        if sub.empty:
            continue
        ax.plot(sub["horizon"], 100 * sub["coverage_90"], marker="o", color="#0072B2", label="90% coverage")
        ax.plot(sub["horizon"], 100 * sub["coverage_95"], marker="s", color="#D55E00", label="95% coverage")
        ax.axhline(90, color="#0072B2", linestyle=":", linewidth=1)
        ax.axhline(95, color="#D55E00", linestyle=":", linewidth=1)
        ax.set_ylim(0, 105)
        ax.set_title(f"{title} (nominal)", fontsize=10)
        ax.set_xlabel("Open-loop rollout horizon (steps)")
        ax.set_ylabel("Held-out chi-square interval coverage (%)")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7.5)
    cal_path = plot_dir / "nominal_coverage.png"
    fig.savefig(cal_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return long_path, cal_path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    rollout_frames, summary_frames, calibration_frames = [], [], []
    for env, title, policy_path, world_model_path, obs_dim in ENVS:
        run_dir = RUNS / env
        print(f"[{env}] evaluating horizons {HORIZONS} ...", flush=True)
        result = run_locomotion_benchmark(
            env,
            policy_path=ROOT / policy_path,
            world_model_path=ROOT / world_model_path,
            out_dir=run_dir,
            episodes=8,
            episode_steps=130,
            starts=10,
            horizons=HORIZONS,
            policy_episodes=1,
            policy_steps=5,
            seed=0,
            device="auto",
            overwrite=True,
        )
        rollouts = pd.read_csv(Path(result["run_dir"]) / "world_model_rollouts.csv")
        summary = pd.read_csv(Path(result["run_dir"]) / "world_model_summary.csv")
        rollouts.insert(0, "env", env)
        summary.insert(0, "env", env)
        rollout_frames.append(rollouts)
        summary_frames.append(summary)
        calibration_frames.append(calibrate_ensemble(rollouts, obs_dim))
    rollouts_all = pd.concat(rollout_frames, ignore_index=True)
    summary_all = pd.concat(summary_frames, ignore_index=True)
    calibration_all = pd.concat(calibration_frames, ignore_index=True)
    rollouts_all.to_csv(OUT / "long_horizon_rollouts.csv", index=False, encoding="utf-8")
    summary_all.to_csv(OUT / "long_horizon_summary.csv", index=False, encoding="utf-8")
    calibration_all.to_csv(OUT / "calibration_summary.csv", index=False, encoding="utf-8")

    long_plot, coverage_plot = make_plots(summary_all, calibration_all)
    title_by_env = {env: title for env, title, *_rest in ENVS}
    key = calibration_all[
        (calibration_all["condition"].isin(["nominal", "obs_noise_0.02", "action_delay_2"]))
        & (calibration_all["horizon"].isin([1, 20, 100]))
    ].copy()
    key["environment"] = key["env"].map(title_by_env)
    display = key[
        [
            "environment", "condition", "horizon", "n_test", "test_nmse",
            "mean_ensemble_std_norm", "gaussian_nll_per_dim", "coverage_90",
            "coverage_95", "spearman_rho_std_vs_error", "high_low_half_nmse_ratio",
        ]
    ].copy()
    for col, spec in [
        ("test_nmse", ".3f"), ("mean_ensemble_std_norm", ".3f"),
        ("gaussian_nll_per_dim", ".3f"), ("spearman_rho_std_vs_error", ".3f"),
        ("high_low_half_nmse_ratio", ".2f"),
    ]:
        display[col] = display[col].map(lambda v: "—" if pd.isna(v) else format(float(v), spec))
    for col in ("coverage_90", "coverage_95"):
        display[col] = display[col].map(lambda v: "—" if pd.isna(v) else f"{100*float(v):.1f}%")
    table = display.to_html(index=False, border=0, escape=True)

    nominal_long = summary_all[
        (summary_all["condition"] == "nominal") & (summary_all["horizon"].isin([1, 20, 50, 100]))
    ].copy()
    nominal_long["environment"] = nominal_long["env"].map(title_by_env)
    long_table = nominal_long[
        ["environment", "horizon", "n", "nmse_mean", "rmse_mean", "ensemble_std_norm_mean"]
    ].to_html(index=False, border=0, escape=True, float_format=lambda v: f"{v:.4f}")
    img_long = base64.b64encode(long_plot.read_bytes()).decode("ascii")
    img_cov = base64.b64encode(coverage_plot.read_bytes()).decode("ascii")
    h100 = summary_all[(summary_all["condition"] == "nominal") & (summary_all["horizon"] == 100)].set_index("env")["nmse_mean"]
    h100_obs = summary_all[(summary_all["condition"] == "obs_noise_0.02") & (summary_all["horizon"] == 100)].set_index("env")["nmse_mean"]
    nominal_cal = calibration_all[calibration_all["condition"] == "nominal"]
    cov90_min, cov90_max = float(nominal_cal["coverage_90"].min()), float(nominal_cal["coverage_90"].max())
    best_idx = calibration_all["spearman_rho_std_vs_error"].idxmax()
    best = calibration_all.loc[best_idx]
    findings = (
        f"标称 h=100 开环 NMSE：Walker2d {h100.get('walker2d', float('nan')):.2f}、"
        f"Ant {h100.get('ant', float('nan')):.2f}、Hopper {h100.get('hopper', float('nan')):.1f}、"
        f"Humanoid {h100.get('humanoid', float('nan')):.1f}；观测噪声 0.02 下 h=100 分别为 "
        f"{h100_obs.get('walker2d', float('nan')):.2f} / {h100_obs.get('ant', float('nan')):.2f} / "
        f"{h100_obs.get('hopper', float('nan')):.1f} / {h100_obs.get('humanoid', float('nan')):.1f}。"
        f"标称条件下留出 episode 的 90% 卡方区间实际覆盖率为 {100*cov90_min:.1f}%–{100*cov90_max:.1f}%，"
        f"明显低于名义 90%，说明仅靠集成分歧 + 各向同性残差校准不足以覆盖跨轨迹难度差异。"
        f"不确定性排序在 {best['env']} / {best['condition']} / h={int(best['horizon'])} 上相关系数最高"
        f"（Spearman ρ={best['spearman_rho_std_vs_error']:.3f}），但并非所有环境成立：Ant 标称 h=100 的 "
        f"ρ={calibration_all[(calibration_all['env']=='ant') & (calibration_all['condition']=='nominal') & (calibration_all['horizon']==100)]['spearman_rho_std_vs_error'].iloc[0]:.3f}，"
        f"提示长时域规划前需要异方差/概率世界模型或更强的不确定性校准。"
    )

    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>World-model deep-ensemble uncertainty and long-horizon audit</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1260px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.6}}
table{{border-collapse:collapse;width:100%;font-size:.78rem;margin:.6rem 0}}th,td{{border-bottom:1px solid #e4e7eb;padding:.3rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}
a{{color:#0072b2;text-decoration:none}}a:hover{{text-decoration:underline}}</style>
</head><body><h1>世界模型深度集成不确定性校准与长时域开环评测（h=1–100）</h1>
<p><a href="../index.html">← 展示总览</a> · CSV：<a href="long_horizon_summary.csv">长时域汇总</a> / <a href="calibration_summary.csv">校准明细</a> / <a href="long_horizon_rollouts.csv">逐样本 rollout</a></p>
<div class="note">5 模型集成按成员独立滚动，预测均值与成员标准差共同构成认知不确定性；在偶数 episode 上按矩估计残差方差，在奇数 episode 上评估各向同性高斯预测分布（按观测维度做卡方区间覆盖率）。这是开环校准，不是规划器或安全认证；各向同性假设与实际误差结构可能不匹配，覆盖率偏低本身就是重要阴性信号。评测环境：Walker2d / Ant（floor=0.05）/ Hopper / Humanoid，7 个扰动条件，每条件 8 episode × 10 起点。</div>
<p><b>核心发现：</b>{html.escape(findings)}</p>
<h2>长时域开环误差（标称）</h2>
<img src="data:image/png;base64,{img_long}" alt="Long-horizon world model NMSE">
{long_table}
<h2>标称条件下集成预测区间覆盖率（h=1–100）</h2>
<img src="data:image/png;base64,{img_cov}" alt="Calibrated coverage by horizon">
<h2>留出集不确定性校准（h=1 / 20 / 100）</h2>
{table}
<p>说明：<code>test_nmse</code> 与 <code>ensemble_std_norm</code> 均在标准化观测单位；<code>gaussian_nll_per_dim</code> 为每维高斯负对数似然；<code>coverage_90/95</code> 使用卡方区间；<code>spearman_rho_std_vs_error</code> 衡量集成标准差与误差大小的秩相关；<code>high_low_half_nmse_ratio</code> 为高不确定一半与低不确定一半样本的 NMSE 比。复现：<code>python scripts/evaluate_world_model_uncertainty.py</code>。</p>
</body></html>"""
    (OUT / "report.html").write_text(html_text, encoding="utf-8")
    print("wrote", OUT / "report.html")
    print(calibration_all[(calibration_all["condition"] == "nominal") & (calibration_all["horizon"].isin([1, 20, 100]))][
        ["env", "horizon", "test_nmse", "mean_ensemble_std_norm", "gaussian_nll_per_dim", "coverage_90", "coverage_95", "spearman_rho_std_vs_error"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
