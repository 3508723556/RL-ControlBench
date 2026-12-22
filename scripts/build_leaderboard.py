from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHOW = ROOT / "docs" / "showcase"


def pct(v):
    return f"{100 * float(v):.1f}%"


def signed_pts(v):
    return f"{100 * float(v):+.1f} pts"


def ci_text(low, high):
    return f"[{100 * float(low):+.1f}, {100 * float(high):+.1f}]"


def unified_blocks(scorecard_path, pairs_path, suites, n_units_label, holm_label="6 组内"):
    unified = pd.read_csv(scorecard_path)
    unified_pairs = pd.read_csv(pairs_path)
    sections = []
    for suite_key, title in suites:
        df = unified[unified["task_suite"] == suite_key].sort_values("mean_perturbed_success", ascending=False)
        rows = []
        for rank, (_, r) in enumerate(df.iterrows(), start=1):
            rows.append(
                f"<tr><td>{rank}</td><td>{html.escape(str(r['model']))}</td>"
                f"<td>{pct(r['nominal_success'])}</td>"
                f"<td>{pct(r['mean_perturbed_success'])}</td>"
                f"<td>{html.escape(str(r['worst_condition']))} ({pct(r['worst_condition_success'])})</td>"
                f"<td>{float(r['robustness_retention']):.3f}</td>"
                f"<td>{signed_pts(r['performance_drop'])}</td>"
                f"<td>{int(r['n_episodes'])}</td></tr>"
            )
        pair_rows = []
        psub = unified_pairs[unified_pairs["suite"] == suite_key]
        if psub.empty:
            aliases = {suite_key, suite_key.replace("libero_", "")}
            if suite_key == "libero_10":
                aliases.add("long10")
            psub = unified_pairs[unified_pairs["suite"].isin(aliases)]
        for _, r in psub.iterrows():
            pair_rows.append(
                f"<tr><td>{html.escape(str(r['model_a']))} − {html.escape(str(r['model_b']))}</td>"
                f"<td>{int(r['n_units'])}</td>"
                f"<td>{pct(r['success_a'])}</td><td>{pct(r['success_b'])}</td>"
                f"<td>{signed_pts(r['mean_diff'])}</td>"
                f"<td>{ci_text(r['diff_ci95_low'], r['diff_ci95_high'])}</td>"
                f"<td>{float(r['perm_p_two_sided']):.3f}</td>"
                f"<td>{float(r.get('p_holm', float('nan'))):.3f}</td></tr>"
            )
        sections.append(
            f"<h3>{title}（{n_units_label}）</h3>"
            f'<div class="scroll"><table><tr><th>排名</th><th>模型</th><th>clean</th><th>平均扰动</th>'
            f'<th>最差扰动条件</th><th>保持率</th><th>性能下降</th><th>总回合</th></tr>'
            f"{''.join(rows)}</table></div>"
            f'<div class="scroll" style="margin-top:.6rem"><table><tr><th>配对对比（A−B）</th><th>聚类数</th>'
            f'<th>A 成功</th><th>B 成功</th><th>配对差</th><th>95% bootstrap CI</th><th>原始置换 p</th>'
            f'<th>Holm p（{holm_label}）</th></tr>'
            f"{''.join(pair_rows)}</table></div>"
        )
    return "".join(sections)


def main() -> None:
    tasks6_scorecard = SHOW / "vla_unified_tasks6" / "scorecard" / "vla_scorecard.csv"
    tasks6_pairs = SHOW / "vla_unified_tasks6" / "paired_summary.csv"
    unified_blocks_24 = unified_blocks(
        tasks6_scorecard,
        tasks6_pairs,
        [("libero_spatial", "Spatial"), ("libero_goal", "Goal")],
        "240 回合/模型，n=48/条件，48 聚类，6 任务，action_steps=10",
        "12 组内",
    )
    unified_blocks_12 = unified_blocks(
        tasks6_scorecard,
        tasks6_pairs,
        [("libero_object", "Object"), ("libero_10", "Long-10")],
        "120 回合/模型，n=24/条件，24 聚类，6 任务，action_steps=10",
        "12 组内",
    )

    adaptive_metrics = pd.read_csv(SHOW / "vla_adaptive_iterative" / "adaptive_metrics.csv")
    adaptive_pairs = pd.read_csv(SHOW / "vla_adaptive_iterative" / "paired_summary.csv")
    adaptive_rows = "".join(
        f"<tr><td>{html.escape(str(r['model']))}</td>"
        f"<td>{html.escape(str(r['condition']))}</td>"
        f"<td>{int(r['n_success'])}/{int(r['n'])}</td>"
        f"<td>{r['mean_queries']:.0f}</td>"
        f"<td>{r['mean_action_shift_l2']:.4f}</td>"
        f"<td>{r['mean_steps']:.1f}</td></tr>"
        for _, r in adaptive_metrics.iterrows()
    )
    adaptive_pair_rows = "".join(
        f"<tr><td>{html.escape(str(r['model']))}</td>"
        f"<td>{pct(r['success_a'])}</td><td>{pct(r['success_b'])}</td>"
        f"<td>{signed_pts(r['mean_diff'])}</td>"
        f"<td>{ci_text(r['diff_ci95_low'], r['diff_ci95_high'])}</td>"
        f"<td>{float(r['perm_p_two_sided']):.3f}</td><td>{float(r['p_holm']):.3f}</td></tr>"
        for _, r in adaptive_pairs.iterrows()
    )

    ad_summary = pd.read_csv(SHOW / "vla_attack_defense_v2" / "condition_summary.csv")
    ad_pairs = pd.read_csv(SHOW / "vla_attack_defense_v2" / "paired_summary.csv")
    defense_cond_order = [
        "clean", "clean_purify", "clean_purify_v2", "compound_visual_action",
        "compound_visual_action_purify", "compound_visual_action_purify_v2",
        "adaptive_patch_12", "adaptive_patch_12_purify", "adaptive_patch_36",
        "adaptive_patch_36_purify", "adaptive_patch_36_purify_v2",
        "adaptive_patch_72", "adaptive_patch_36_size32",
    ]
    defense_models = list(dict.fromkeys(ad_summary["model"].astype(str).tolist()))
    defense_rows = []
    for model in defense_models:
        sub = ad_summary[ad_summary["model"] == model].set_index("condition")
        cells = []
        for cond in defense_cond_order:
            if cond in sub.index:
                r = sub.loc[cond]
                cells.append(f"<td>{int(r['n_success'])}/{int(r['n'])}</td>")
            else:
                cells.append("<td>—</td>")
        defense_rows.append(f"<tr><td>{html.escape(model)}</td>{''.join(cells)}</tr>")
    defense_pair_rows = "".join(
        f"<tr><td>{html.escape(str(r['model']))}</td>"
        f"<td>{html.escape(str(r['family']))}</td>"
        f"<td>{html.escape(str(r['comparison']))}</td>"
        f"<td>{signed_pts(r['mean_diff'])}</td>"
        f"<td>{ci_text(r['diff_ci95_low'], r['diff_ci95_high'])}</td>"
        f"<td>{float(r['perm_p_two_sided']):.3f}</td><td>{float(r['p_holm']):.3f}</td></tr>"
        for _, r in ad_pairs.iterrows()
    )

    attack_summary = pd.read_csv(SHOW / "vla_gradient_policy_defense" / "attack_summary.csv")
    attack_paired = pd.read_csv(SHOW / "vla_gradient_policy_defense" / "attack_paired.csv")
    grad_cond_order = [
        ("clean", "clean"), ("gradient", "梯度"), ("blackbox_12", "黑盒 12q"),
        ("blackbox_36", "黑盒 36q"), ("blackbox_72", "黑盒 72q"), ("size32", "黑盒 36q/32px"),
    ]
    grad_models = list(dict.fromkeys(attack_summary["model"].astype(str).tolist()))
    grad_rows = []
    for model in grad_models:
        sub = attack_summary[attack_summary["model"] == model].set_index("condition")
        cells = []
        shift = "—"
        for cond, _label in grad_cond_order:
            if cond in sub.index:
                r = sub.loc[cond]
                cells.append(f"<td>{int(r['n_success'])}/{int(r['n'])}</td>")
                if cond == "gradient" and pd.notna(r.get("mean_action_shift_l2")):
                    shift = f"{float(r['mean_action_shift_l2']):.3f}"
            else:
                cells.append("<td>—</td>")
        grad_rows.append(f"<tr><td>{html.escape(model)}</td>{''.join(cells)}<td>{shift}</td></tr>")
    grad_pair_rows = "".join(
        f"<tr><td>{html.escape(str(r['model']))}</td><td>{html.escape(str(r['comparison']))}</td>"
        f"<td>{pct(r['success_a'])}</td><td>{pct(r['success_b'])}</td>"
        f"<td>{signed_pts(r['mean_diff'])}</td>"
        f"<td>{ci_text(r['diff_ci95_low'], r['diff_ci95_high'])}</td>"
        f"<td>{float(r['perm_p_two_sided']):.3f}</td><td>{float(r['p_holm']):.3f}</td></tr>"
        for _, r in attack_paired.iterrows()
    )

    defense_v3 = pd.read_csv(SHOW / "vla_gradient_policy_defense" / "defense_summary.csv")
    defense_v3_pairs = pd.read_csv(SHOW / "vla_gradient_policy_defense" / "defense_paired.csv")
    dv3_order = [
        "clean", "clean_v1", "clean_v2", "clean_v3",
        "compound", "compound_v1", "compound_v2", "compound_v3",
        "adaptive36", "adaptive36_v1", "adaptive36_v2", "adaptive36_v3",
    ]
    dv3_models = list(dict.fromkeys(defense_v3["model"].astype(str).tolist()))
    dv3_rows = []
    for model in dv3_models:
        sub = defense_v3[defense_v3["model"] == model].set_index("condition")
        cells = []
        for cond in dv3_order:
            if cond in sub.index:
                r = sub.loc[cond]
                cells.append(f"<td>{int(r['n_success'])}/{int(r['n'])}</td>")
            else:
                cells.append("<td>—</td>")
        dv3_rows.append(f"<tr><td>{html.escape(model)}</td>{''.join(cells)}</tr>")
    keep_pairs = {
        "compound: v3 vs none", "adaptive36: v3 vs none",
        "compound: v3 vs v2", "adaptive36: v3 vs v2",
    }
    dv3_pair_rows = "".join(
        f"<tr><td>{html.escape(str(r['model']))}</td><td>{html.escape(str(r['comparison']))}</td>"
        f"<td>{signed_pts(r['mean_diff'])}</td>"
        f"<td>{ci_text(r['diff_ci95_low'], r['diff_ci95_high'])}</td>"
        f"<td>{float(r['perm_p_two_sided']):.3f}</td><td>{float(r['p_holm']):.3f}</td></tr>"
        for _, r in defense_v3_pairs[defense_v3_pairs["comparison"].isin(keep_pairs)].iterrows()
    )

    gd_summary = pd.read_csv(SHOW / "vla_gradient_policy_defense" / "gradient_defense_v3_summary.csv")
    gd_pairs = pd.read_csv(SHOW / "vla_gradient_policy_defense" / "gradient_defense_v3_paired.csv")
    gd_models = list(dict.fromkeys(gd_summary["model"].astype(str).tolist()))
    gd_rows = []
    for model in gd_models:
        sub = gd_summary[gd_summary["model"] == model].set_index("condition")
        cells = []
        for cond in ("clean_purify_v3", "gradient_no_defense", "gradient_defense_aware_v3"):
            if cond in sub.index:
                r = sub.loc[cond]
                cells.append(f"<td>{int(r['n_success'])}/{int(r['n'])}</td>")
            else:
                cells.append("<td>—</td>")
        shift_row = sub.loc["gradient_defense_aware_v3"] if "gradient_defense_aware_v3" in sub.index else None
        shift = f"{float(shift_row['mean_action_shift_l2']):.3f}" if shift_row is not None and pd.notna(shift_row["mean_action_shift_l2"]) else "—"
        gd_rows.append(f"<tr><td>{html.escape(model)}</td>{''.join(cells)}<td>{shift}</td></tr>")
    gd_pair_rows = "".join(
        f"<tr><td>{html.escape(str(r['model']))}</td><td>{html.escape(str(r['comparison']))}</td>"
        f"<td>{signed_pts(r['mean_diff'])}</td>"
        f"<td>{ci_text(r['diff_ci95_low'], r['diff_ci95_high'])}</td>"
        f"<td>{float(r['perm_p_two_sided']):.3f}</td><td>{float(r['p_holm']):.3f}</td></tr>"
        for _, r in gd_pairs.iterrows()
    )

    def ms_pm(mean, std, digits: int) -> str:
        value = f"{float(mean):.{digits}f}"
        if pd.isna(std):
            return f"{value} (1 seed)"
        return f"{value}±{float(std):.{digits}f}"

    ms_policy = pd.read_csv(SHOW / "locomotion_multiseed" / "policy_multiseed.csv")
    ms_world = pd.read_csv(SHOW / "locomotion_multiseed" / "wm_multiseed.csv")
    ms_loco_rows = []
    for _, r in ms_policy.iterrows():
        env = str(r["env"])
        cond = str(r["condition"])
        w1 = ms_world[(ms_world["env"] == env) & (ms_world["condition"] == cond) & (ms_world["horizon"] == 1)]
        w20 = ms_world[(ms_world["env"] == env) & (ms_world["condition"] == cond) & (ms_world["horizon"] == 20)]
        ms_loco_rows.append(
            f"<tr><td>{env}</td><td><code>{html.escape(cond)}</code></td><td>{int(r['seeds'])}</td>"
            f"<td>{ms_pm(r['survival_mean'], r['survival_std'], 1)}</td>"
            f"<td>{ms_pm(r['fall_mean'], r['fall_std'], 2)}</td>"
            f"<td>{ms_pm(r['velocity_mean'], r['velocity_std'], 3)}</td>"
            f"<td>{ms_pm(r['return_mean'], r['return_std'], 1)}</td>"
            f"<td>{ms_pm(w1['nmse_mean'].iloc[0], w1['nmse_std'].iloc[0], 4)}</td>"
            f"<td>{ms_pm(w20['nmse_mean'].iloc[0], w20['nmse_std'].iloc[0], 4)}</td></tr>"
        )

    loco_rows = []
    for env in ["hopper", "humanoid"]:
        policy_path = SHOW / f"{env}_world_model" / "policy_summary.csv"
        world_path = SHOW / f"{env}_world_model" / "world_model_summary.csv"
        if not policy_path.exists():
            continue
        policy = pd.read_csv(policy_path)
        world = pd.read_csv(world_path)
        for _, r in policy.iterrows():
            cond = str(r["condition"])
            h1 = world[(world["condition"] == cond) & (world["horizon"] == 1)]
            h20 = world[(world["condition"] == cond) & (world["horizon"] == 20)]
            loco_rows.append(
                f"<tr><td>{env}</td><td><code>{html.escape(cond)}</code></td>"
                f"<td>{float(r['mean_survival_steps']):.1f}</td>"
                f"<td>{float(r['fall_rate']):.2f}</td>"
                f"<td>{float(r['mean_x_velocity']):.3f}</td>"
                f"<td>{float(r['mean_episode_return']):.1f}</td>"
                f"<td>{float(h1['nmse_mean'].iloc[0]):.4f}</td>"
                f"<td>{float(h20['nmse_mean'].iloc[0]):.4f}</td></tr>"
            )

    mpc_rows = ""
    mpc_path = SHOW / "mujoco_world_model_mpc" / "summary.csv"
    if mpc_path.exists():
        mpc_df = pd.read_csv(mpc_path)
        mpc_df = mpc_df[mpc_df["policy"].astype(str) == "world-model-mpc-tuned"]
        mpc_rows = "".join(
            f"<tr><td><code>{html.escape(str(r['condition']))}</code></td>"
            f"<td>{pct(r['success_mean'])}</td><td>{float(r['fell_mean']):.2f}</td>"
            f"<td>{float(r['rmse_mean']):.4f}</td>"
            f"<td>{float(r['control_energy_mean']):.1f}</td></tr>"
            for _, r in mpc_df.iterrows()
        )

    cross = pd.read_csv(SHOW / "vla_crosssuite" / "scorecard" / "vla_scorecard.csv")
    cross_rows = []
    model_suites = {}
    for _, r in cross.iterrows():
        model_suites.setdefault(str(r["model"]), {})[str(r["task_suite"])] = r
    suite_order = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    for model, suites in model_suites.items():
        cells = []
        for suite in suite_order:
            r = suites.get(suite)
            if r is None:
                cells.append("<td>—</td>")
            else:
                cells.append(
                    f"<td>{pct(r['nominal_success'])} / {pct(r['mean_perturbed_success'])} / "
                    f"{float(r['robustness_retention']):.3f}</td>"
                )
        cross_rows.append(f"<tr><td>{html.escape(model)}</td>{''.join(cells)}</tr>")

    compound = pd.read_csv(SHOW / "vla_compound_adaptive" / "summary.csv")
    comp_conditions = ["clean", "compound_visual_action", "compound_sensor_language", "adaptive_visual_patch"]
    comp_models = list(dict.fromkeys(compound["model"].astype(str).tolist()))
    comp_rows = []
    for model in comp_models:
        sub = compound[compound["model"] == model].set_index("condition")
        cells = []
        for c in comp_conditions:
            if c in sub.index:
                r = sub.loc[c]
                cells.append(f"<td>{int(r['n_success'])}/{int(r['n'])} ({pct(r['success_rate'])})</td>")
            else:
                cells.append("<td>—</td>")
        comp_rows.append(f"<tr><td>{html.escape(model)}</td>{''.join(cells)}</tr>")

    wm_unc = pd.read_csv(SHOW / "world_model_uncertainty" / "long_horizon_summary.csv")
    wm_cal = pd.read_csv(SHOW / "world_model_uncertainty" / "calibration_summary.csv")
    cov_min = 100.0 * float(wm_cal[wm_cal["condition"] == "nominal"]["coverage_90"].min())
    cov_max = 100.0 * float(wm_cal[wm_cal["condition"] == "nominal"]["coverage_90"].max())
    wm_unc_rows = []
    for env, label in [
        ("walker2d", "Walker2d"), ("ant", "Ant"), ("hopper", "Hopper"), ("humanoid", "Humanoid"),
    ]:
        sub = wm_unc[(wm_unc["env"] == env) & (wm_unc["condition"] == "nominal")].set_index("horizon")
        obs100 = wm_unc[(wm_unc["env"] == env) & (wm_unc["condition"] == "obs_noise_0.02") & (wm_unc["horizon"] == 100)]
        wm_unc_rows.append(
            f"<tr><td>{label}</td><td>{float(sub.loc[1, 'nmse_mean']):.3f}</td>"
            f"<td>{float(sub.loc[20, 'nmse_mean']):.3f}</td>"
            f"<td>{float(sub.loc[50, 'nmse_mean']):.3f}</td>"
            f"<td>{float(sub.loc[100, 'nmse_mean']):.3f}</td>"
            f"<td>{float(obs100['nmse_mean'].iloc[0]):.3f}</td></tr>"
        )
    op_model = pd.read_csv(SHOW / "vla_operational_audit" / "summary_by_model.csv")
    op_rows = []
    for _, r in op_model.iterrows():
        op_rows.append(
            f"<tr><td>{html.escape(str(r['model']))}</td><td>{int(r['n'])}</td>"
            f"<td>{pct(r['success_rate'])}</td><td>{float(r['mean_policy_p95_ms']):.1f}</td>"
            f"<td>{float(r['mean_action_delta_l2']):.3f}</td>"
            f"<td>{pct(r['mean_saturation_frac'])}</td>"
            f"<td>{float(r['mean_peak_gpu_memory_mb']):.0f}</td></tr>"
        )
    v17_blocks = f"""
<h2>1. v1.7.0 新增：世界模型深度集成不确定性与 VLA 运行遥测</h2>
<p class="lead"><b>世界模型长时域与校准：</b>5 成员集成逐成员独立滚动，7 条件 × 8 episode × 10 起点，horizon=1/5/10/20/50/100。标称条件下留出 episode 的 90% 卡方区间实际覆盖率 {cov_min:.1f}%–{cov_max:.1f}%（名义 90%），集成分歧与误差的秩相关在部分环境较强、在 Ant 标称 h=100 为 −0.307，不能直接作为规划安全约束。报告：<a href="showcase/world_model_uncertainty/report.html">world_model_uncertainty/report.html</a>。</p>
<div class="scroll"><table>
<tr><th>环境</th><th>标称 h=1 NMSE</th><th>h=20</th><th>h=50</th><th>h=100</th><th>obs0.02 h=100</th></tr>
{''.join(wm_unc_rows)}
</table></div>
<p class="lead" style="margin-top:1rem"><b>VLA 运行遥测：</b>LIBERO Goal 任务 0/4/7 × 4 初始状态（n=12/条件 × 6 条件 = 72 回合/模型），统一 action_steps=10。P95 延迟为动作块模型前向步（P50≈1–2 ms 为缓存步），共享 4090 耗时受竞争影响；饱和率≥0.5 的回合为 0，高动作变化（>2×clean 均值）在失败回合中更常见。报告：<a href="showcase/vla_operational_audit/report.html">vla_operational_audit/report.html</a>。</p>
<div class="scroll"><table>
<tr><th>模型</th><th>回合</th><th>成功率</th><th>策略 P95 (ms)</th><th>动作变化 L2</th><th>饱和率</th><th>峰值显存 (MB)</th></tr>
{''.join(op_rows)}
</table></div>
"""
    ten_score = pd.read_csv(SHOW / "vla_unified_tasks10" / "scorecard" / "vla_scorecard.csv")
    ten_pairs = pd.read_csv(SHOW / "vla_unified_tasks10" / "paired_summary.csv").set_index(["suite", "tag"])
    ten_hier = pd.read_csv(SHOW / "vla_unified_tasks10" / "hierarchical" / "paired_hierarchical_summary.csv").set_index(["suite_key", "model_a", "model_b"])
    ten_pairs_simple = pd.read_csv(SHOW / "vla_unified_tasks10" / "paired_summary.csv")
    ten_score_rows = []
    for _, r in ten_score.iterrows():
        ten_score_rows.append(
            f"<tr><td>{html.escape(str(r['model']))}</td>"
            f"<td>{pct(r['nominal_success'])} / {pct(r['mean_perturbed_success'])} / {float(r['robustness_retention']):.3f}</td>"
            f"<td>{html.escape(str(r['worst_condition']))} ({pct(r['worst_condition_success'])})</td>"
            f"<td>{int(r['n_episodes'])}</td></tr>"
        )
    ten_pair_rows = []
    for _, r in ten_pairs_simple.iterrows():
        hr = ten_hier.loc[(r["suite"], r["model_a"], r["model_b"])]
        ten_pair_rows.append(
            f"<tr><td>{html.escape(str(r['suite']))}</td>"
            f"<td>{html.escape(str(r['model_a']))} − {html.escape(str(r['model_b']))}</td>"
            f"<td>{int(r['n_units'])}</td><td>{signed_pts(r['mean_diff'])}</td>"
            f"<td>{float(r['p_holm']):.3f}</td>"
            f"<td>{float(hr['task_perm_p_two_sided']):.4f}</td>"
            f"<td>{float(hr['p_holm_task']):.3f}</td></tr>"
        )
    ten_unit_sig = int((ten_pairs_simple["p_holm"] < 0.05).sum())
    ten_task_sig = int((ten_hier["p_holm_task"] < 0.05).sum())
    v18_blocks = f"""
<h2>0. v1.8.0 新增：完整 10 任务统一 VLA 协议（3600 回合）</h2>
<p class="lead">四个 LIBERO 套件全部任务 0–9 × 5 条件 × 3 模型，统一 <code>action_steps=10</code>、seed=1000：Spatial/Goal 80 聚类（n=80/条件，400 回合/模型/套件），Object/Long-10 40 聚类（n=40/条件，200 回合/模型/套件），每模型 1200 回合。单元级 <b>{ten_unit_sig}/12</b> 通过 Holm；10 任务精确任务级符号翻转（2¹⁰=1024，最小 p=0.001953）<b>{ten_task_sig}/12</b> 通过 Holm。报告：<a href="showcase/vla_unified_tasks10/report.html">vla_unified_tasks10/report.html</a> · <a href="showcase/vla_unified_tasks10/hierarchical/report.html">任务层级</a> · <a href="showcase/vla_unified_tasks10/extended/mixed_effects_report.html">混合模型</a>。</p>
<div class="scroll"><table>
<tr><th>模型 · 套件</th><th>clean / 平均扰动 / 保持率</th><th>最差条件</th><th>总回合</th></tr>
{''.join(ten_score_rows)}
</table></div>
<div class="scroll" style="margin-top:.8rem"><table>
<tr><th>套件</th><th>对比</th><th>聚类</th><th>配对差</th><th>单元级 Holm</th><th>任务级精确 p</th><th>任务级 Holm</th></tr>
{''.join(ten_pair_rows)}
</table></div>
"""
    lora_pairs = pd.read_csv(SHOW / "vla_lora_policy_defense" / "paired_summary.csv")
    lora_order = {"v3": 0, "v2": 1, "v1": 2}
    lora_cond_order = {
        "clean": 0, "blur_r8": 1, "action_delay_5": 2,
        "compound_visual_action_strong": 3, "compound_sensor_language": 4,
        "gradient_patch_adaptive": 5,
    }
    lora_rows = []
    for _, r in lora_pairs.iterrows():
        n = 12
        sa = int(round(float(r["success_a"]) * n))
        sb = int(round(float(r["success_b"]) * n))
        lora_rows.append(
            f"<tr><td>{html.escape(str(r['variant']))}</td><td>{html.escape(str(r['model']))}</td>"
            f"<td>{html.escape(str(r['condition']))}</td><td>{sa}/{n}</td><td>{sb}/{n}</td>"
            f"<td>{float(r['mean_diff']) * -100:+.1f} pts</td>"
            f"<td>{float(r['perm_p_two_sided']):.3f}</td><td>{float(r['p_holm']):.3f}</td></tr>"
        )
    v19_blocks = f"""
<h2>0. v1.9.0 新增：策略权重级 LoRA 防御（Goal，n=12/条件，试点）</h2>
<p class="lead">冻结 SmolVLA 基座，在 action expert 最后 4 层与动作投影层训练 LoRA（v2/v3：rank=4、alpha=8、33 个模块/237,888 参数）。v1 在评测任务 0/4/7 上单视图训练，clean MSE 恶化并导致 base clean 12/12→6/12；v2/v3 改为在 Goal 1/2/3/5/6/8/9 上训练（评测 0/4/7 留出）、clean/corrupt 配对双视图、留出验证帧，并在 clean 约束内选检查点（v3 另加 exact clean-budget penalty 与梯度裁剪）。表中“提升”列按 LoRA − baseline 显示，正值为 LoRA 更高。</p>
<p class="lead"><b>结果：</b>v3 两模型 clean 均保持 12/12；Plus 在 blur_r8（9/12→10/12）与 5 步延迟（8/12→9/12）各 +1 回合，base 在自适应梯度补丁上 5/12→6/12；v2 Plus 在 blur_r8（9→10）与强复合扰动（6→7）各 +1 回合。全部配对经各自组内 Holm 校正后均不显著（v3 0/12、v2 0/6、v1 0/12），属于小样本初步信号，不能宣称已获得可靠净收益。报告：<a href="showcase/vla_lora_policy_defense/report.html">vla_lora_policy_defense/report.html</a> · <a href="showcase/vla_lora_policy_defense/paired_summary.csv">配对 CSV</a> · <a href="showcase/vla_lora_policy_defense/training_summary.csv">训练摘要</a>。</p>
<div class="scroll"><table>
<tr><th>variant</th><th>模型</th><th>条件</th><th>baseline</th><th>LoRA</th><th>LoRA − baseline</th><th>置换 p</th><th>Holm p（组内）</th></tr>
{''.join(lora_rows)}
</table></div>
"""
    lora10_pairs = pd.read_csv(SHOW / "vla_lora_tasks10" / "paired_summary.csv")
    lora10_seeds = pd.read_csv(SHOW / "vla_lora_tasks10" / "seed_sensitivity_summary.csv")
    lora10_rows = []
    for _, r in lora10_pairs.iterrows():
        n = 40
        sa = int(round(float(r["baseline_success"]) * n))
        sb = int(round(float(r["lora_success"]) * n))
        lora10_rows.append(
            f"<tr><td>{html.escape(str(r['model']))}</td><td>{html.escape(str(r['condition']))}</td>"
            f"<td>{sa}/{n}</td><td>{sb}/{n}</td>"
            f"<td>{float(r['lora_minus_baseline']) * 100:+.1f} pts</td>"
            f"<td>{float(r['p_holm_unit']):.3f}</td>"
            f"<td>{float(r['task_perm_p_two_sided']):.4f}</td>"
            f"<td>{float(r['p_holm_task']):.3f}</td></tr>"
        )
    lora10_seed_rows = []
    for _, r in lora10_seeds.iterrows():
        std_text = "—" if pd.isna(r["diff_std"]) else f"{float(r['diff_std']) * 100:.1f}"
        lora10_seed_rows.append(
            f"<tr><td>{html.escape(str(r['model']))}</td><td>{html.escape(str(r['condition']))}</td>"
            f"<td>{html.escape(str(r['per_seed_counts']))}</td>"
            f"<td>{float(r['diff_mean']) * 100:+.1f} pts</td>"
            f"<td>{std_text}</td></tr>"
        )
    v110_blocks = f"""
<h2>0. v1.10.0 新增：LoRA 全 10 任务 Goal 确认性评测（n=40/条件）</h2>
<p class="lead">把 clean 约束 LoRA v3 扩到 LIBERO Goal 任务 0–9 × 4 初始状态（40 个匹配聚类，n=40/条件），补齐 10 任务 strong compound / sensor+language / 自适应梯度 baseline；另训 seed 1/2 复核训练 seed 方差，并做 v4 双扰动最坏情况（<code>--corrupt-views 2 --corruption-aggregation max</code>）消融。结果：12 组“模型×条件”配对的单元级 Holm 与 10 任务精确任务级符号翻转 Holm 均为 <b>0/12 显著</b>；base clean 36→35/40、delay 20→18/40、梯度 11→15/40（单元 p=0.308、任务 p=0.438），Plus clean 37→37、blur 16→16、delay 14→15、strong 6→6、梯度 18→19。3 任务 n=12 的 seed 0 +1 改善在 seed 1/2 回落到 0 或负值；v4 验证 MSE 略降但闭环仍只有不显著的 +1 回合量级。报告：<a href="showcase/vla_lora_tasks10/report.html">vla_lora_tasks10/report.html</a> · <a href="showcase/vla_lora_tasks10/paired_summary.csv">配对 CSV</a> · <a href="showcase/vla_lora_tasks10/seed_sensitivity_summary.csv">多种子 CSV</a>。</p>
<div class="scroll"><table>
<tr><th>模型</th><th>条件</th><th>baseline /40</th><th>LoRA v3 /40</th><th>LoRA − baseline</th><th>单元级 Holm</th><th>任务级精确 p</th><th>任务级 Holm</th></tr>
{''.join(lora10_rows)}
</table></div>
<div class="scroll" style="margin-top:.6rem"><table>
<tr><th>模型</th><th>条件</th><th>3 seed 成功数（/12）</th><th>LoRA−baseline 均值</th><th>标准差（pts）</th></tr>
{''.join(lora10_seed_rows)}
</table></div>
"""
    pgd_summary = pd.read_csv(SHOW / "vla_lora_policy_defense" / "pgd_linf_summary.csv")
    pgd_rows = "".join(
        f"<tr><td>{html.escape(str(r['model']))}</td><td>{html.escape(str(r['method']))}</td>"
        f"<td>{int(r['n_success'])}/{int(r['n'])}</td>"
        f"<td>{float(r['mean_action_shift_l2']):.2f}</td>"
        f"<td>{float(r['mean_chunk_shift_l2']):.2f}</td></tr>"
        for _, r in pgd_summary.iterrows()
    )
    v111_blocks = f"""
<h2>0. v1.11.0 新增：端到端 PGD 对抗式 LoRA v5 与全图 l_inf 评估（Goal，n=12/条件）</h2>
<p class="lead"><code>train-vla-lora</code> 新增随机起点 2 步全图 l_inf sign-PGD 对抗训练（ε=8/255、步长 2/255），并新增匹配的 <code>gradient_linf</code> 评估（逐相机 int8 delta ≤8 像素、每帧叠加）。结果为阴性：v5 base 退回 step 0 恒等适配；Plus 闭环 clean 12/12、blur 10/12、delay 8/12、strong 5/12（baseline 6）、自适应梯度补丁 7/12（baseline 10），6 组 Holm 均为 1.0；PGD-linf 下 Plus baseline / v3 / v5 均 9/12（配对差 0，p=1.0），base baseline 10/12。报告：<a href="showcase/vla_lora_policy_defense/pgd_linf_report.html">PGD-linf 报告</a> · <a href="showcase/vla_lora_policy_defense/report.html">LoRA v1–v5 总报告</a>。</p>
<div class="scroll"><table>
<tr><th>模型</th><th>方法</th><th>PGD-linf 成功</th><th>平均首动作偏移 L2</th><th>平均动作块偏移 L2</th></tr>
{pgd_rows}
</table></div>
"""
    html_text = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RL-ControlBench Leaderboard</title>
<style>
:root{{--bg:#f6f8fb;--card:#fff;--ink:#17212b;--muted:#556575;--line:#dce4ec;--accent:#0067b1;--warn:#a85a05}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}}
main{{max-width:1280px;margin:0 auto;padding:2.2rem 1rem 3rem}}a{{color:var(--accent);text-decoration:none}}a:hover{{text-decoration:underline}}
h1{{font-size:2rem;margin:.2rem 0}}h2{{font-size:1.25rem;margin:2rem 0 .7rem;border-bottom:1px solid var(--line);padding-bottom:.3rem}}
h3{{font-size:1.05rem;margin:1.2rem 0 .55rem}}.lead{{color:var(--muted)}}.scroll{{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}}
table{{border-collapse:collapse;width:100%;font-size:.8rem}}th,td{{border-bottom:1px solid var(--line);padding:.42rem .5rem;text-align:center;vertical-align:top}}
th{{background:#eef3f8;font-weight:650;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}
.note{{background:#fff9e9;border-left:4px solid var(--warn);border-radius:6px;padding:.8rem 1rem;color:#5d4314;margin:1rem 0;font-size:.9rem}}
code{{background:#eef3f8;padding:.06rem .3rem;border-radius:5px}}
footer{{margin-top:2.2rem;border-top:1px solid var(--line);padding-top:1rem;color:var(--muted);font-size:.84rem}}
</style></head><body><main>
<h1>RL-ControlBench Leaderboard</h1>
<p class="lead">当前仓库可验证结果的静态排行榜。不同实验协议分开展示，所有数字可追溯到各运行目录的逐回合 CSV 与配置。</p>
<div class="note"><b>重要提醒：</b>这不是公开投稿排行榜，而是可复现基线汇总。当前统一 VLA 协议覆盖四个 LIBERO 套件完整 10 个任务（0–9）：Spatial/Goal 为 80 聚类（n=80/条件），Object/Long-10 为 40 聚类（n=40/条件），共 3600 回合。单元级 12 组配对中 <b>9/12 通过 Holm</b>，10 任务任务级精确检验（2¹⁰=1024，最小 p=0.001953）<b>4/12 通过 Holm</b>（Spatial/Goal/Object base−pi0 与 Object Plus−pi0）；其余 8 组（含全部 Long-10）任务级不显著，需结合任务层级 CI。6 任务（0/1/4/5/7/8）历史对照保留（单元级 6/12、任务级 0/12）。攻击包含黑盒、白盒梯度与防御感知梯度（仅 SmolVLA base/Plus，Goal n=12，3 种子）与复合扰动强度对照（mild/medium/strong + sensor/language）；防御 v3 只训练输入净化器、策略权重冻结，21 组防御配对 Holm 后均不显著（p≥0.518，其中 20 组为 1.0）；v1.9.0 新增策略权重级 LoRA 适配，v2/v3 在 clean 约束下两模型 clean 均保持 12/12，Plus 在 blur/strong compound/delay 上有 +1 回合点估计；v1.10.0 在 Goal 全 10 任务 n=40/条件上复核，12 组“模型×条件”配对的单元级与任务级 Holm 均为 <b>0/12 显著</b>，3 任务 +1 改善在 seed 1/2 回落到 0 或负值，v4 双扰动最坏情况训练也仅得到不显著小效应；v1.11.0 的 v5 端到端 PGD 对抗训练为阴性（base 退回恒等、Plus 梯度补丁 7/12 vs baseline 10，PGD-linf 下 Plus baseline/v3/v5 均 9/12，n=12）。不同模型的训练数据、规模与动作分块设置不同，请结合置信区间与方法学说明阅读。</div>
{v111_blocks}
{v110_blocks}
{v19_blocks}
{v18_blocks}
{v17_blocks}
<h2>2. 统一动作分块 + 四套件 6 任务协议与任务层级分析（v1.5.0 历史对照，action_steps=10）</h2>
<p class="lead"><b>任务层级敏感性：</b>按任务有放回重采样、再在任务内重采样初始状态，并对 6 个任务均值差做精确符号翻转；12 组 Holm 后 <b>0/12 显著</b>。例如 Goal base−pi0 单元级 Holm 0.006，但任务级 p=0.03125、Holm 0.375；Goal Plus−pi0 任务级 p=0.1875、Holm 0.875。完整结果：<a href="showcase/vla_unified_tasks6/hierarchical/report.html">任务层级报告</a> · <a href="showcase/vla_unified_tasks6/hierarchical/paired_hierarchical_summary.csv">任务层级配对 CSV</a> · <a href="statistical_power.md">功效分析</a>。参数化补充：<a href="showcase/vla_unified_tasks6/extended/mixed_effects_report.html">任务随机截距 Logistic 混合模型</a>（Goal pi0 vs base OR 3.73 [2.86, 4.87]）与 <a href="showcase/vla_unified_tasks6/extended/continuous_metrics_report.html">连续指标</a>（Goal 超时率 base 68.3% / Plus 56.3% / pi0 37.1%）；官方 <code>lerobot-eval</code> clean Goal 对齐 <a href="showcase/vla_official_alignment/report.html">35/36 逐回合一致</a>。</p>
<p class="lead"><b>Spatial / Goal</b>：6 任务 × 8 初始状态（episode 0–7）× 5 条件 = 240 回合/模型/套件，n=48/条件，48 聚类。评分卡与 12 组 family 内 Holm 校正配对检验（单元级）：</p>
{unified_blocks_24}
<p class="lead" style="margin-top:.9rem"><b>Object / Long-10</b>：6 任务 × 4 初始状态（episode 0–3）× 5 条件 = 120 回合/模型/套件，n=24/条件，24 聚类。</p>
{unified_blocks_12}
<p class="lead">完整报告：<a href="showcase/vla_unified_tasks6/report.html">6 任务总览</a> · <a href="showcase/vla_unified_tasks6/scorecard/report.html">6 任务评分卡</a> · <a href="showcase/vla_unified_tasks6/paired_summary.csv">配对 CSV</a> · 历史 3 任务对照：<a href="showcase/vla_unified24/report.html">Spatial/Goal 24 聚类</a> · <a href="showcase/vla_unified12_other/report.html">Object/Long-10 12 聚类</a>。</p>

<h2>3. 白盒梯度补丁与策略级防御 v3（v1.4.0，Goal，n=12/条件）</h2>
<p class="lead">攻击：冻结 SmolVLA，经 <code>_get_action_chunk</code> 反传到 128×128 图像，24×24 补丁 30 步 sign-PGD（lr 0.08；base 9 候选，Plus 7 候选）；pi0 未做梯度反传。防御 v3：<code>resunet_v2</code> 用冻结 SmolVLA 动作块 MSE 训练（120 帧，验证动作 MSE 0.3447→0.1671），策略权重保持冻结。</p>
<div class="scroll"><table>
<tr><th>模型</th><th>clean</th><th>梯度</th><th>黑盒 12q</th><th>黑盒 36q</th><th>黑盒 72q</th><th>黑盒 36q/32px</th><th>梯度平均动作偏移</th></tr>
{''.join(grad_rows)}
</table></div>
<div class="scroll" style="margin-top:.6rem"><table>
<tr><th>模型</th><th>配对比较（A − B）</th><th>A 成功</th><th>B 成功</th><th>配对差</th><th>95% bootstrap CI</th><th>原始置换 p</th><th>Holm p（8 组内）</th></tr>
{grad_pair_rows}
</table></div>
<p class="lead" style="margin-top:.9rem">成功/12：</p>
<div class="scroll"><table>
<tr><th>模型</th><th>clean</th><th>clean+v1</th><th>clean+v2</th><th>clean+v3</th><th>复合</th><th>复合+v1</th><th>复合+v2</th><th>复合+v3</th><th>36q</th><th>36q+v1</th><th>36q+v2</th><th>36q+v3</th></tr>
{''.join(dv3_rows)}
</table></div>
<div class="scroll" style="margin-top:.6rem"><table>
<tr><th>模型</th><th>关键防御配对（A − B）</th><th>配对差</th><th>95% bootstrap CI</th><th>原始置换 p</th><th>Holm p（21 组内）</th></tr>
{dv3_pair_rows}
</table></div>
<p class="lead">v3 在复合扰动上点估计优于 v1/v2，Plus 6/12 略高于无防御 5/12（vs v2 原始 p=0.074，Holm 0.518），但全部 21 组防御配对 Holm 后均不显著（p≥0.518，其中 20 组为 1.0），仍无统计显著净收益。</p>

<h3 style="margin-top:1rem">2.1 防御感知白盒梯度补丁（v1.5.0，Goal，n=12/条件）</h3>
<p class="lead">24px 补丁贴到 128×128 原始观测，经可微 v3 <code>resunet_v2</code>（直通 uint8 量化）再反传到冻结 SmolVLA；30 步 sign-PGD、lr 0.08，base 9 候选 / Plus 7 候选。</p>
<div class="scroll"><table>
<tr><th>模型</th><th>clean+v3</th><th>梯度（无防御）</th><th>防御感知梯度+v3</th><th>防御感知平均动作偏移</th></tr>
{''.join(gd_rows)}
</table></div>
<div class="scroll" style="margin-top:.6rem"><table>
<tr><th>模型</th><th>配对比较（A − B）</th><th>配对差</th><th>95% bootstrap CI</th><th>原始置换 p</th><th>Holm p（4 组内）</th></tr>
{gd_pair_rows}
</table></div>
<p class="lead">v3 对固定梯度补丁有部分缓冲（base 5/12→7/12；Plus 无防御 10/12→7/12），但相对同防御 clean 11/12 均差 4 个回合，且 n=12 下 Holm 均不显著。3 种子（1000/1001/1002）成功数/12：无防御梯度 base 4.33±1.15、Plus 9.00±1.00；防御感知梯度 base 6.33±0.58、Plus 6.67±0.58。完整报告：<a href="showcase/vla_gradient_policy_defense/defense_aware_gradient_report.html">防御感知梯度报告</a> · <a href="showcase/vla_gradient_policy_defense/multiseed_attack_report.html">3 种子攻击方差</a> · <a href="showcase/vla_gradient_policy_defense/report.html">v1.4.0 梯度与防御 v3 报告</a>。</p>

<h3 style="margin-top:1rem">2.2 复合扰动强度对照（v1.6.0，Goal，n=12/条件）</h3>
<p class="lead">三档视觉+动作（mild/medium/strong）+ sensor/language 成功数/12：base 6/5/1/0、Plus 12/5/6/0、pi0 7/6/2/4。strong vs mild 为 −41.7 / −50.0 / −41.7 pts，12 组 Holm 后均不显著（最小 0.352）；Plus 上 medium 5/12 &lt; strong 6/12，强度并非严格单调。完整报告：<a href="showcase/vla_compound_strength/report.html">复合扰动强度对照</a>。</p>

<h2>4. 迭代式黑盒补丁与攻击缩放/防御 v1/v2（历史对照）</h2>
<p class="lead">3.1 迭代式黑盒自适应视觉补丁：12 vs 36 次查询（Goal，n=6/条件）。</p>
<div class="scroll"><table>
<tr><th>模型</th><th>条件</th><th>成功</th><th>平均查询数</th><th>平均动作偏移 L2</th><th>平均步数</th></tr>
{adaptive_rows}
</table></div>
<div class="scroll" style="margin-top:.6rem"><table>
<tr><th>模型（12q − 36q）</th><th>12q 成功</th><th>36q 成功</th><th>配对差</th><th>95% bootstrap CI</th><th>原始置换 p</th><th>Holm p（3 组内）</th></tr>
{adaptive_pair_rows}
</table></div>
<p class="lead" style="margin-top:.9rem">3.2 攻击缩放与防御 v1/v2（Goal，n=12/条件）。v1：3 层残差卷积（216 帧 agentview，通用扰动）；v2：<code>resunet_v2</code>（960 帧双相机，<code>eval_matched</code>，验证 MSE 0.0283→0.0137）；median/EMA：3×3 中值滤波 + 动作 EMA 0.5。</p>
<div class="scroll"><table>
<tr><th>模型</th><th>clean</th><th>clean+v1</th><th>clean+v2</th><th>复合</th><th>复合+v1</th><th>复合+v2</th><th>12q</th><th>12q+v1</th><th>36q</th><th>36q+v1</th><th>36q+v2</th><th>72q</th><th>36q 32px</th></tr>
{''.join(defense_rows)}
</table></div>
<div class="scroll" style="margin-top:.6rem"><table>
<tr><th>模型</th><th>family</th><th>配对比较（A − B）</th><th>配对差</th><th>95% bootstrap CI</th><th>原始置换 p</th><th>Holm p（13 组内）</th></tr>
{defense_pair_rows}
</table></div>
<p class="lead">完整报告：<a href="showcase/vla_adaptive_iterative/report.html">迭代自适应补丁</a> · <a href="showcase/vla_attack_defense_v2/report.html">攻击缩放与防御 v2</a> · <a href="showcase/vla_defense/report.html">防御 v1</a>。</p>

<h2>5. 运动控制：多随机种子 × 10 回合、Ant 鲁棒归一化与倒立摆 MPC</h2>
<p class="lead">Walker2d（300k，3 种子）、Ant（80k，5 种子）、Hopper（120k，3 种子）与 Humanoid（250k，单种子探索）每条件策略 <b>10 回合</b> × 最多 1000 步；表中为 mean±std（样本标准差 ddof=1）；世界模型为 5 模型集成，rollout 每条件 8 回合 × 10 起点（每步长 n=80）。Ant 使用 <code>--state-std-floor 0.05</code> 鲁棒归一化世界模型（保护 24 维近常量接触力特征）。</p>
<div class="scroll"><table>
<tr><th>环境</th><th>条件</th><th>种子数</th><th>生存步数</th><th>fall rate</th><th>前进速度</th><th>回报</th><th>WM h=1 NMSE</th><th>WM h=20 NMSE</th></tr>
{''.join(ms_loco_rows)}
</table></div>
<p class="lead" style="margin-top:.8rem">Humanoid 仍为单种子探索性基线：</p>
<div class="scroll"><table>
<tr><th>环境</th><th>条件</th><th>平均生存步数</th><th>fall rate</th><th>平均前进速度</th><th>平均回报</th><th>世界模型 h=1 NMSE</th><th>h=20 NMSE</th></tr>
{''.join(loco_rows)}
</table></div>
<p class="lead" style="margin-top:.8rem">倒立摆 CEM/MPC（v1.3.0 调参，13 工况 × 5 种子）：标称 4/5 收敛、跌倒 0、RMSE 0.043；延迟 2 步仍 0/5、控制能耗偏高（3424 vs LQR 226）。</p>
<div class="scroll"><table>
<tr><th>MPC 条件</th><th>成功率</th><th>跌倒率</th><th>RMSE</th><th>平均控制能耗</th></tr>
{mpc_rows}
</table></div>
<p class="lead">报告：<a href="showcase/locomotion_multiseed/report.html">Walker2d 3 / Ant 5 / Hopper 3 / Humanoid 1 种子 × 10 回合</a> · <a href="showcase/ant_world_model/robust_normalization_report.html">Ant 鲁棒归一化消融</a> · <a href="showcase/ant_world_model/noise_augmentation_ablation.csv">Ant 状态噪声增广（负结果）</a> · <a href="showcase/hopper_world_model/report.html">Hopper</a> · <a href="showcase/humanoid_world_model/report.html">Humanoid</a> · <a href="showcase/walker2d_world_model/report.html">Walker2d seed 0</a> · <a href="showcase/ant_world_model/report.html">Ant seed 0</a> · <a href="showcase/mujoco_world_model_mpc/report.html">MPC</a>。</p>

<h2>6. 跨 LIBERO 四套件矩阵（每条件 n=6，原生动作分块，历史探索）</h2>
<p class="lead">每格为 <b>clean / 平均扰动 / 保持率</b>；动作分块：SmolVLA base 10、SmolVLA-Plus 50、pi0 50。完整定义见 <a href="showcase/vla_crosssuite/scorecard/report.html">跨套件评分卡</a>。</p>
<div class="scroll"><table>
<tr><th>模型</th><th>Spatial</th><th>Object</th><th>Goal</th><th>Long-10</th></tr>
{''.join(cross_rows)}
</table></div>

<h2>7. 复合扰动与 12 查询自适应补丁早期试点（Goal，n=6/条件，action_steps=10）</h2>
<div class="scroll"><table>
<tr><th>模型</th><th>clean</th><th>复合：模糊+偏移+亮度+延迟+噪声</th><th>复合：30% 遮挡+腕部黑屏+指令劫持</th><th>自适应视觉补丁（12 查询）</th></tr>
{''.join(comp_rows)}
</table></div>
<p class="lead">完整报告：<a href="showcase/vla_compound_adaptive/report.html">复合扰动与自适应补丁试点</a>。</p>

<h2>8. 协议说明与局限</h2>
<ul>
<li>“平均扰动成功率”是 4 个非 clean 条件成功率的等权平均；“保持率”= 平均扰动 / clean；clean 为 0 时无定义。</li>
<li>统一 VLA 协议（v1.8.0）：四套件全部 10 个任务（0–9）；Spatial/Goal 为 8 个初始状态（80 聚类，n=80/条件），Object/Long-10 为 4 个初始状态（40 聚类，n=40/条件），共 3600 回合。单元级 9/12、任务级精确 4/12 Holm 显著；Long-10 三组及另外 5 组任务级不显著。6 任务（0/1/4/5/7/8）结果保留为历史对照（单元级 6/12、任务级 0/12）；早期复合扰动、迭代自适应试点与跨套件矩阵仍为 n=6。</li>
<li>统计（v1.8.0）：10 任务精确任务级符号翻转（2¹⁰=1024，最小双侧 p=0.001953 &lt; 12 组 Holm 首门槛 0.00417）实际 4/12 显著：Spatial/Goal/Object base−pi0 与 Object Plus−pi0；其余 8 组未过校正，跨任务结论应结合任务层级 CI。</li>
<li>攻击：黑盒（12/36/72 查询，24/32px）、白盒梯度与防御感知梯度（仅 SmolVLA base/Plus，Goal n=12，3 种子）均非最强攻击；pi0 未反传；3 种子防御感知梯度为 base 6.33±0.58、Plus 6.67±0.58（/12），仍远低于同防御 clean 11/12；复合扰动已对照 mild/medium/strong 三档 + sensor/language，但 12 组 Holm 后均不显著，且未做多补丁联合优化/迁移攻击。</li>
<li>防御：v1/v2 为测试时图像净化，v3 为策略动作损失训练的输入净化器（策略权重冻结）；v3 在复合扰动上点估计优于 v1/v2，但相对无防御仍无显著收益（全部 21 组防御配对 Holm 后均不显著，p≥0.518）。v1.9.0 已实现策略权重级 LoRA 适配（<code>train-vla-lora</code>）：v1 阴性试点出现 clean 崩溃；v2/v3 改用留出任务、双视图与 clean 约束后保持 clean 12/12。v1.10.0 在 Goal 全 10 任务 n=40/条件上确认：12 组配对单元级与任务级 Holm 均 0/12 显著，3 任务 +1 改善在 seed 1/2 上回落，v4 双扰动最坏情况训练仍不显著；v1.11.0 新增端到端 2 步全图 PGD 对抗式 LoRA（v5）与 <code>gradient_linf</code> 评估，v5 base 退回恒等、Plus 梯度补丁 7/12（baseline 10），PGD-linf 下 Plus baseline/v3/v5 均 9/12（p=1.0）。尚未做更大预算对抗微调、多攻击联合训练、pi0 梯度反传或跨仿真器/真机验证。</li>
<li>运动控制：Walker2d（3 种子）延迟 2 步种子方差极大（173.1±282.5）；Ant 5 种子标称 653.6±152.3、观测噪声 0.02 为 410.6±104.2（策略仍系统性降级），<code>state_std_floor=0.05</code> 使世界模型 h=20 obs0.02 NMSE 为 0.694±0.116（raw RMSE 0.662）；Hopper 3 种子标称 532.5±418.8（种子方差极大），延迟 2 步 72.3±56.1；Humanoid 单种子 10 回合标称 220.2 步；状态噪声增广仍为负结果；无运动模型内策略或 locomotion MPC。</li>
<li>世界模型不确定性（v1.7.0）：h=1–100 标称 NMSE 在 h=100 为 Walker2d 9.41 / Ant 0.65 / Hopper 58.95 / Humanoid 400.97；留出 episode 的 90% 卡方区间实际覆盖率仅 0%–87.5%，Ant 标称 h=100 集成标准差与误差秩相关为 −0.307；因此成员方差不足以直接构成可靠规划风险。VLA 运行遥测（v1.7.0，Goal 72 回合/模型）：P95 策略前向延迟约 156/208/211 ms（base/Plus/pi0），峰值显存约 923/937/8617 MB；强复合扰动使动作变化 L2 从 clean 的 0.10 升到 0.54–0.61，饱和率≥0.5 的回合为 0；仍缺任务进度/轨迹偏差遥测。</li>
<li>倒立摆 CEM/MPC 标称 4/5，但能耗高、2 步延迟 0/5、观测噪声 0.05 仅 1/5；无跨仿真器或真机验证；无外部真实用户、未上传 PyPI；已提供 CI 构建验证的 CPU Docker 镜像（GHCR，不含 PyTorch/MuJoCo/VLA GPU 栈），完整 VLA GPU 镜像仍不提供。</li>
<li>完整可复现基线、环境锁与命令见 <a href="benchmark_baseline.md">docs/benchmark_baseline.md</a> 与 <a href="reproducibility.md">docs/reproducibility.md</a>（GitHub 渲染版：<a href="https://github.com/3508723556/RL-ControlBench/blob/main/docs/benchmark_baseline.md">benchmark_baseline.md</a>）。</li>
</ul>
<p><a href="index.html">← 返回项目主页</a> · <a href="showcase/index.html">完整成果展示</a></p>
<footer>RL-ControlBench Contributors · MIT License · 静态离线页面，无外部脚本/字体依赖</footer>
</main></body></html>"""
    out = ROOT / "docs" / "leaderboard.html"
    out.write_text(html_text, encoding="utf-8")
    print("leaderboard written to", out)


if __name__ == "__main__":
    main()
