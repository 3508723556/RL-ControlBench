from __future__ import annotations

import base64
import html as html_lib
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SHOW = ROOT / "docs" / "showcase" / "locomotion_multiseed"
ENVS = [
    ("walker2d", "Walker2d (300k)", [
        "eval_walker2d_e10", "eval_walker2d_seed1_e10", "eval_walker2d_seed2_e10",
        "eval_walker2d_seed3_e10", "eval_walker2d_seed4_e10",
    ]),
    ("ant", "Ant (80k, floor=0.05)", [
        "eval_ant_robust_e10", "eval_ant_robust_seed1_e10", "eval_ant_robust_seed2_e10",
        "eval_ant_robust_seed3_e10", "eval_ant_robust_seed4_e10",
    ]),
    ("hopper", "Hopper (120k)", [
        "eval_hopper_seed0_e10", "eval_hopper_seed1_e10", "eval_hopper_seed2_e10",
    ]),
    ("humanoid", "Humanoid (250k)", [
        "eval_humanoid_seed0_e10", "eval_humanoid_seed1_e10", "eval_humanoid_seed2_e10",
    ]),
]
CONDITIONS = [
    "nominal", "obs_noise_0.02", "obs_noise_0.05", "action_noise_0.2",
    "action_delay_2", "mass_0.9", "mass_1.1",
]


def sanitize(text: str) -> str:
    text = re.sub(r"/home/[^/\s\"']+", "~", text)
    return (
        text.replace(str(ROOT) + "\\", "").replace(str(ROOT) + "/", "")
        .replace(str(Path.home()), "~")
    )


def main() -> None:
    SHOW.mkdir(parents=True, exist_ok=True)
    policy_rows, wm_rows = [], []
    available_envs = []
    for env, title, folders in ENVS:
        existing = [folder for folder in folders if (RUNS / folder / "policy_summary.csv").exists()]
        if not existing:
            continue
        available_envs.append((env, title, existing))
        for seed, folder in enumerate(existing):
            pdir = RUNS / folder
            if not (pdir / "policy_summary.csv").exists():
                raise FileNotFoundError(f"missing {pdir / 'policy_summary.csv'}")
            pol = pd.read_csv(pdir / "policy_summary.csv")
            wm = pd.read_csv(pdir / "world_model_summary.csv")
            for _, r in pol.iterrows():
                policy_rows.append({
                    "env": env, "seed": seed, "condition": str(r["condition"]),
                    "n_episodes": int(r["n"]),
                    "mean_survival_steps": float(r["mean_survival_steps"]),
                    "fall_rate": float(r["fall_rate"]),
                    "mean_x_velocity": float(r["mean_x_velocity"]),
                    "mean_episode_return": float(r["mean_episode_return"]),
                    "mean_control_energy": float(r["mean_control_energy"]),
                })
            for _, r in wm.iterrows():
                wm_rows.append({
                    "env": env, "seed": seed, "condition": str(r["condition"]),
                    "horizon": int(r["horizon"]),
                    "nmse_mean": float(r["nmse_mean"]), "rmse_mean": float(r["rmse_mean"]),
                })
    if policy_rows:
        policy = pd.DataFrame(policy_rows)
        world = pd.DataFrame(wm_rows)
    else:
        policy_path = SHOW / "policy_per_seed.csv"
        wm_path = SHOW / "wm_per_seed.csv"
        if not (policy_path.exists() and wm_path.exists()):
            raise FileNotFoundError("no raw runs/ evaluation folders and no committed per-seed CSVs found")
        policy = pd.read_csv(policy_path)
        world = pd.read_csv(wm_path)
        titles = {env: title for env, title, _ in ENVS}
        available_envs = [
            (env, titles.get(env, env), sorted(policy[policy["env"] == env]["seed"].unique().tolist()))
            for env in policy["env"].drop_duplicates()
        ]
    policy_agg = (
        policy.groupby(["env", "condition"], sort=False)
        .agg(
            seeds=("seed", "nunique"), episodes_per_seed=("n_episodes", "mean"),
            survival_mean=("mean_survival_steps", "mean"), survival_std=("mean_survival_steps", "std"),
            fall_mean=("fall_rate", "mean"), fall_std=("fall_rate", "std"),
            velocity_mean=("mean_x_velocity", "mean"), velocity_std=("mean_x_velocity", "std"),
            return_mean=("mean_episode_return", "mean"), return_std=("mean_episode_return", "std"),
            energy_mean=("mean_control_energy", "mean"), energy_std=("mean_control_energy", "std"),
        )
        .reset_index()
    )
    wm_agg = (
        world.groupby(["env", "condition", "horizon"], sort=False)
        .agg(
            seeds=("seed", "nunique"),
            nmse_mean=("nmse_mean", "mean"), nmse_std=("nmse_mean", "std"),
            rmse_mean=("rmse_mean", "mean"), rmse_std=("rmse_mean", "std"),
        )
        .reset_index()
    )
    policy.to_csv(SHOW / "policy_per_seed.csv", index=False, encoding="utf-8")
    policy_agg.to_csv(SHOW / "policy_multiseed.csv", index=False, encoding="utf-8")
    wm_agg.to_csv(SHOW / "wm_multiseed.csv", index=False, encoding="utf-8")
    world.to_csv(SHOW / "wm_per_seed.csv", index=False, encoding="utf-8")

    plot_dir = SHOW / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    colors = {"walker2d": "#0072B2", "ant": "#D55E00", "hopper": "#009E73", "humanoid": "#CC79A7"}
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6), layout="constrained")
    x = np.arange(len(CONDITIONS))
    for ax, (env, title, _) in zip(axes.ravel(), available_envs):
        sub = policy_agg[policy_agg["env"] == env].set_index("condition")
        means = [float(sub.loc[c, "survival_mean"]) if c in sub.index else np.nan for c in CONDITIONS]
        stds = [float(sub.loc[c, "survival_std"]) if c in sub.index else 0.0 for c in CONDITIONS]
        ax.bar(x, means, yerr=stds, capsize=3, color=colors[env], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(CONDITIONS, rotation=30, ha="right", fontsize=7.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Survival steps (mean ± std over seeds)")
        ax.grid(axis="y", alpha=0.25)
    policy_plot = plot_dir / "locomotion_multiseed_overview.png"
    fig.savefig(policy_plot, dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6), layout="constrained")
    for ax, (env, title, _) in zip(axes.ravel(), available_envs):
        sub = wm_agg[(wm_agg["env"] == env) & (wm_agg["horizon"] == 20)].set_index("condition")
        means = [float(sub.loc[c, "nmse_mean"]) if c in sub.index else np.nan for c in CONDITIONS]
        stds = [float(sub.loc[c, "nmse_std"]) if c in sub.index else 0.0 for c in CONDITIONS]
        ax.bar(x, means, yerr=stds, capsize=3, color=colors[env], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(CONDITIONS, rotation=30, ha="right", fontsize=7.5)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("h=20 rollout NMSE (log scale, mean ± std)")
        ax.grid(axis="y", alpha=0.25, which="both")
    wm_plot = plot_dir / "locomotion_wm_overview.png"
    fig.savefig(wm_plot, dpi=220, bbox_inches="tight")
    plt.close(fig)

    def pm(mean: float, std: float, digits: int) -> str:
        if pd.isna(std):
            return f"{mean:.{digits}f} (1 seed)"
        return f"{mean:.{digits}f} ± {std:.{digits}f}"

    def policy_table() -> str:
        rows = []
        for env, title, _ in available_envs:
            sub = policy_agg[policy_agg["env"] == env].set_index("condition")
            for c in CONDITIONS:
                if c not in sub.index:
                    continue
                r = sub.loc[c]
                rows.append(
                    f"<tr><td>{html_lib.escape(title)}</td><td><code>{html_lib.escape(c)}</code></td>"
                    f"<td>{int(r['seeds'])}</td><td>{int(round(r['episodes_per_seed']))}</td>"
                    f"<td>{pm(r['survival_mean'], r['survival_std'], 1)}</td>"
                    f"<td>{pm(r['fall_mean'], r['fall_std'], 2)}</td>"
                    f"<td>{pm(r['velocity_mean'], r['velocity_std'], 3)}</td>"
                    f"<td>{pm(r['return_mean'], r['return_std'], 1)}</td></tr>"
                )
        return "".join(rows)

    def wm_table() -> str:
        rows = []
        for env, title, _ in available_envs:
            for h in (1, 20):
                sub = wm_agg[(wm_agg["env"] == env) & (wm_agg["horizon"] == h)].set_index("condition")
                for c in CONDITIONS:
                    if c not in sub.index:
                        continue
                    r = sub.loc[c]
                    rows.append(
                        f"<tr><td>{html_lib.escape(title)}</td><td><code>{html_lib.escape(c)}</code></td>"
                        f"<td>{int(r['seeds'])}</td><td>h={h}</td>"
                        f"<td>{pm(r['nmse_mean'], r['nmse_std'], 4)}</td>"
                        f"<td>{pm(r['rmse_mean'], r['rmse_std'], 4)}</td></tr>"
                    )
        return "".join(rows)

    img_policy = base64.b64encode(policy_plot.read_bytes()).decode("ascii")
    img_wm = base64.b64encode(wm_plot.read_bytes()).decode("ascii")
    seed_summary = "；".join(f"{env} {len(folders)} 种子" for env, _, folders in available_envs)
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>RL-ControlBench — Locomotion multi-seed robustness</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1220px;margin:2rem auto;padding:0 1rem;color:#1f2933}}
table{{border-collapse:collapse;width:100%;font-size:.78rem}}th,td{{border-bottom:1px solid #e4e7eb;padding:.34rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#eff6ff;border-left:4px solid #1d4ed8;padding:.7rem 1rem;color:#1e3a8a;margin:1rem 0}}
a{{color:#0072b2;text-decoration:none}}a:hover{{text-decoration:underline}}</style></head><body>
<h1>运动控制多随机种子鲁棒性：Walker2d / Ant / Hopper / Humanoid</h1>
<p>每条件策略评测 <b>10 回合</b> × 最多 1000 步；世界模型 rollout 每条件 8 回合 × 10 起点（Hopper/Humanoid 与各自单环境协议一致）。当前参与聚合的独立训练种子：{seed_summary}。Ant 世界模型使用 <code>--state-std-floor 0.05</code> 修复近常量接触力特征的噪声放大。</p>
<div class="note">表格为跨种子的 mean ± std（样本标准差 ddof=1）。NMSE 分母使用带 floor 的状态标准差，同时报告原始状态单位 RMSE。seed 0 即仓库正式检查点。</div>
<h2>策略生存步数（10 回合/条件，跨种子 mean ± std）</h2>
<img src="data:image/png;base64,{img_policy}" alt="Locomotion policy multi-seed overview">
<div style="overflow-x:auto"><table>
<tr><th>环境</th><th>条件</th><th>种子</th><th>每种子回合</th><th>生存步数</th><th>fall_rate</th><th>前进速度</th><th>回报</th></tr>
{policy_table()}
</table></div>
<h2>世界模型 rollout 误差（跨种子 mean ± std）</h2>
<img src="data:image/png;base64,{img_wm}" alt="Locomotion world-model multi-seed overview">
<div style="overflow-x:auto"><table>
<tr><th>环境</th><th>条件</th><th>种子</th><th>horizon</th><th>NMSE</th><th>Raw RMSE</th></tr>
{wm_table()}
</table></div>
<h2>文件</h2>
<ul>
<li><a href="policy_multiseed.csv">policy_multiseed.csv</a> · <a href="policy_per_seed.csv">policy_per_seed.csv</a></li>
<li><a href="wm_multiseed.csv">wm_multiseed.csv</a> · <a href="wm_per_seed.csv">wm_per_seed.csv</a></li>
<li>单环境报告：<a href="../walker2d_world_model/report.html">Walker2d seed 0</a> · <a href="../ant_world_model/report.html">Ant seed 0</a> · <a href="../ant_world_model/robust_normalization_report.html">Ant 归一化消融</a> · <a href="../hopper_world_model/report.html">Hopper seed 0</a> · <a href="../humanoid_world_model/report.html">Humanoid seed 0</a></li>
</ul>
<footer style="color:#52606d;font-size:.85rem;margin-top:2rem;border-top:1px solid #d9e2ec;padding-top:1rem">
RL-ControlBench Contributors · MIT License · 本页为离线自包含文件，不加载外部脚本、样式或字体。</footer>
</body></html>"""
    (SHOW / "report.html").write_text(html_text, encoding="utf-8")
    print("multiseed showcase written to", SHOW)
    print(policy_agg.to_string(index=False))


if __name__ == "__main__":
    main()
