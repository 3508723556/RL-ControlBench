#!/usr/bin/env python3
"""Check that headline numbers in docs match committed CSV evidence.

This is intentionally a finite set of high-value consistency assertions rather
than a fragile parser for every number in Markdown.  It runs in CI alongside
``scripts/check_docs.py`` to catch accidental drift between results and prose.
"""
from __future__ import annotations

import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHOW = ROOT / "docs" / "showcase"


def normalize(text: str) -> str:
    return text.replace("−", "-").replace("–", "-").replace("—", "-")


def pct_half_up(value: float) -> str:
    return str((Decimal(str(round(float(value) * 100.0, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))) + "%"


def pts_half_up(value: float) -> str:
    signed = (Decimal(str(round(float(value) * 100.0, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    return f"{signed:+.1f} pts"


def check() -> list[str]:
    errors: list[str] = []
    checks = 0

    def require(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            errors.append(message)

    readme = normalize((ROOT / "README.md").read_text(encoding="utf-8"))
    report = normalize((ROOT / "docs" / "technical_report.md").read_text(encoding="utf-8"))
    baseline = normalize((ROOT / "docs" / "benchmark_baseline.md").read_text(encoding="utf-8"))
    power = normalize((ROOT / "docs" / "statistical_power.md").read_text(encoding="utf-8"))
    release17 = normalize((ROOT / "docs" / "release_notes_v1.7.0.md").read_text(encoding="utf-8"))
    release18 = normalize((ROOT / "docs" / "release_notes_v1.8.0.md").read_text(encoding="utf-8"))
    release19 = normalize((ROOT / "docs" / "release_notes_v1.9.0.md").read_text(encoding="utf-8"))
    release110 = normalize((ROOT / "docs" / "release_notes_v1.10.0.md").read_text(encoding="utf-8"))
    release111 = normalize((ROOT / "docs" / "release_notes_v1.11.0.md").read_text(encoding="utf-8"))
    combined = "\n".join([readme, report, baseline, power, release17, release18, release19, release110, release111])
    version = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    require(version is not None, "pyproject.toml version not found")
    if version:
        v = version.group(1)
        require(f"version-{v}-blue" in readme, f"README version badge is not {v}")
        require(f"version v{v}" in normalize((ROOT / "docs" / "index.html").read_text(encoding="utf-8")),
                f"docs/index.html version badge is not {v}")

    scorecard = pd.read_csv(SHOW / "vla_unified_tasks6" / "scorecard" / "vla_scorecard.csv")
    for row in scorecard.itertuples(index=False):
        for field in ("nominal_success", "mean_perturbed_success"):
            token = pct_half_up(getattr(row, field))
            require(token in report, f"technical_report missing {token} for {row.model} / {row.task_suite} ({field})")

    pairs = pd.read_csv(SHOW / "vla_unified_tasks6" / "paired_summary.csv")
    for row in pairs.itertuples(index=False):
        token = pts_half_up(row.mean_diff)
        require(token in combined, f"docs missing 6-task paired difference {token} ({row.tag})")

    hier = pd.read_csv(SHOW / "vla_unified_tasks6" / "hierarchical" / "paired_hierarchical_summary.csv")
    require(int((hier["p_holm_task"] < 0.05).sum()) == 0, "task-level Holm results changed unexpectedly")
    require("0/12" in power, "statistical_power.md missing 0/12 task-level Holm result")
    require("vla_unified_tasks6/hierarchical/report.html" in combined,
            "docs missing link to task-hierarchical report")
    require((SHOW / "vla_unified_tasks6" / "hierarchical" / "report.html").exists(),
            "task-hierarchical report.html missing")
    me_path = SHOW / "vla_unified_tasks6" / "extended" / "mixed_effects_model_effects.csv"
    cont_path = SHOW / "vla_unified_tasks6" / "extended" / "continuous_scope_summary.csv"
    require(me_path.exists() and cont_path.exists(), "extended VLA analysis outputs missing")
    if me_path.exists():
        me = pd.read_csv(me_path).set_index(["task_suite", "comparison"])
        goal_pi0 = me.loc[("libero_goal", "pi0 (finetuned) vs SmolVLA (base)"), "odds_ratio"]
        require(abs(float(goal_pi0) - 3.73) < 0.05, "Goal pi0 mixed-effects OR changed unexpectedly")
        require("3.73" in combined, "docs missing mixed-effects OR 3.73")
        require("mixed_effects_report.html" in combined, "docs missing mixed-effects report link")
    if cont_path.exists():
        cont = pd.read_csv(cont_path).set_index(["model", "task_suite", "scope"])
        require(abs(float(cont.loc[("SmolVLA (base)", "libero_goal", "overall"), "timeout_rate"]) - 0.683) < 0.01,
                "Goal base timeout rate changed unexpectedly")
        require("continuous_metrics_report.html" in combined, "docs missing continuous metrics report link")
    official_path = SHOW / "vla_official_alignment" / "official_clean_goal_summary.csv"
    require(official_path.exists(), "official LeRobot alignment summary missing")
    if official_path.exists():
        official = pd.read_csv(official_path)
        require(int(official["episode_outcomes_agreed"].sum()) == 35,
                "official alignment episode agreement changed unexpectedly")
        require(int(official["official_n_success"].sum()) == 35 and int(official["ours_n_success"].sum()) == 34,
                "official alignment success totals changed unexpectedly")
        require("35/36" in combined, "docs missing official alignment 35/36 result")

    ten_dir = SHOW / "vla_unified_tasks10"
    ten_score_path = ten_dir / "scorecard" / "vla_scorecard.csv"
    ten_pairs_path = ten_dir / "paired_summary.csv"
    ten_hier_path = ten_dir / "hierarchical" / "paired_hierarchical_summary.csv"
    require(all(p.exists() for p in (ten_score_path, ten_pairs_path, ten_hier_path)),
            "10-task VLA showcase outputs missing")
    if all(p.exists() for p in (ten_score_path, ten_pairs_path, ten_hier_path)):
        ten_score = pd.read_csv(ten_score_path)
        ten_pairs = pd.read_csv(ten_pairs_path)
        ten_hier = pd.read_csv(ten_hier_path)
        require(len(ten_score) == 12 and int(ten_score["n_tasks"].min()) == 10,
                "10-task scorecard should contain 12 model-suite rows with 10 tasks")
        require(int((ten_pairs["p_holm"] < 0.05).sum()) == 9,
                "10-task unit-level Holm significant count changed unexpectedly")
        require(int((ten_hier["p_holm_task"] < 0.05).sum()) == 4,
                "10-task task-level Holm significant count changed unexpectedly")
        goal_pi0 = ten_pairs[(ten_pairs["suite"] == "goal") & (ten_pairs["model_a"] == "SmolVLA (base)") & (ten_pairs["model_b"] == "pi0 (finetuned)")].iloc[0]
        require(abs(float(goal_pi0["mean_diff"]) + 0.365) < 0.002,
                "10-task Goal base-pi0 paired difference changed unexpectedly")
        task_pi0 = ten_hier[(ten_hier["suite_key"] == "goal") & (ten_hier["model_a"] == "SmolVLA (base)") & (ten_hier["model_b"] == "pi0 (finetuned)")].iloc[0]
        require(abs(float(task_pi0["p_holm_task"]) - 0.0234375) < 0.002,
                "10-task Goal base-pi0 task-level Holm p changed unexpectedly")
        score_row = ten_score[(ten_score["task_suite"] == "libero_goal") & (ten_score["model"].str.startswith("pi0"))].iloc[0]
        require(abs(float(score_row["nominal_success"]) - 0.8625) < 0.002,
                "10-task Goal pi0 clean success changed unexpectedly")
        require("vla_unified_tasks10/report.html" in combined,
                "docs missing 10-task VLA showcase link")
        require("9/12" in combined and "4/12" in combined,
                "docs missing 10-task unit/task-level significance counts")
        require("5.54" in combined and "-19.3" in combined,
                "docs missing 10-task mixed-model or paired result")
        ten_me = pd.read_csv(ten_dir / "extended" / "mixed_effects_model_effects.csv")
        goal_or = ten_me[(ten_me["task_suite"] == "libero_goal") & (ten_me["comparison"].str.startswith("pi0"))].iloc[0]
        require(abs(float(goal_or["odds_ratio"]) - 5.541) < 0.02,
                "10-task Goal pi0 mixed-effects OR changed unexpectedly")
        ten_cont = pd.read_csv(ten_dir / "extended" / "continuous_scope_summary.csv")
        base_goal = ten_cont[(ten_cont["model"] == "SmolVLA (base)") & (ten_cont["task_suite"] == "libero_goal") & (ten_cont["scope"] == "overall")].iloc[0]
        require(abs(float(base_goal["timeout_rate"]) - 0.7325) < 0.005,
                "10-task Goal base timeout rate changed unexpectedly")

    attack = pd.read_csv(SHOW / "vla_gradient_policy_defense" / "attack_summary.csv")
    for model in ("SmolVLA (base)", "SmolVLA (Plus)"):
        row = attack[(attack["model"] == model) & (attack["condition"] == "gradient")].iloc[0]
        token = f"{int(row['n_success'])}/{int(row['n'])}"
        require(token in combined, f"docs missing gradient attack result {model} {token}")
    defense = pd.read_csv(SHOW / "vla_gradient_policy_defense" / "defense_summary.csv")
    v3 = defense[(defense["model"] == "SmolVLA (Plus)") & (defense["condition"] == "compound_v3")].iloc[0]
    require(f"{int(v3['n_success'])}/{int(v3['n'])}" in combined, "docs missing v3 Plus compound result")
    defense_pairs = pd.read_csv(SHOW / "vla_gradient_policy_defense" / "defense_paired.csv")
    require(float(defense_pairs["p_holm"].min()) > 0.5, "defense paired Holm results changed unexpectedly")
    require("0.3447" in baseline and "0.1671" in baseline, "baseline missing v3 validation action MSE values")

    gd_summary = pd.read_csv(SHOW / "vla_gradient_policy_defense" / "gradient_defense_v3_summary.csv")
    for model in ("SmolVLA (base)", "SmolVLA (Plus)"):
        sub = gd_summary[gd_summary["model"] == model].set_index("condition")
        require(int(sub.loc["gradient_defense_aware_v3", "n_success"]) == 7,
                f"defense-aware gradient changed for {model}")
        require("7/12" in combined, f"docs missing defense-aware gradient 7/12 for {model}")
        require(int(sub.loc["clean_purify_v3", "n_success"]) == 11,
                f"clean+v3 reference changed for {model}")
    gd_pairs = pd.read_csv(SHOW / "vla_gradient_policy_defense" / "gradient_defense_v3_paired.csv")
    require(float(gd_pairs["p_holm"].min()) > 0.05, "defense-aware gradient Holm results changed unexpectedly")
    ms_attack_path = SHOW / "vla_gradient_policy_defense" / "multiseed_attack_summary.csv"
    require(ms_attack_path.exists(), "multi-seed attack summary missing")
    if ms_attack_path.exists():
        ms_attack = pd.read_csv(ms_attack_path).set_index(["model", "family"])
        require(abs(float(ms_attack.loc[("SmolVLA (base)", "gradient"), "success_count_mean"]) - 4.333) < 0.01,
                "multi-seed base gradient success changed")
        require("4.33±1.15" in combined and "6.67±0.58" in combined,
                "docs missing multi-seed attack results")
    compound_path = SHOW / "vla_compound_strength" / "summary.csv"
    require(compound_path.exists(), "compound strength summary missing")
    if compound_path.exists():
        compound = pd.read_csv(compound_path)
        base_vals = [
            str(int(compound[(compound["model"] == "SmolVLA (base)") & (compound["condition"] == c)].iloc[0]["n_success"]))
            for c in ("compound_visual_action_mild", "compound_visual_action_medium", "compound_visual_action_strong", "compound_sensor_language")
        ]
        require(base_vals == ["6", "5", "1", "0"], "compound strength counts changed unexpectedly")
        require("6/5/1/0" in combined, "docs missing compound strength 6/5/1/0")

    policy_ms = pd.read_csv(SHOW / "locomotion_multiseed" / "policy_multiseed.csv").set_index(["env", "condition"])
    wm_ms = pd.read_csv(SHOW / "locomotion_multiseed" / "wm_multiseed.csv").set_index(["env", "condition", "horizon"])
    tokens = [
        f"{policy_ms.loc[('walker2d', 'nominal'), 'survival_mean']:.1f}±{policy_ms.loc[('walker2d', 'nominal'), 'survival_std']:.1f}",
        f"{policy_ms.loc[('ant', 'nominal'), 'survival_mean']:.1f}±{policy_ms.loc[('ant', 'nominal'), 'survival_std']:.1f}",
        f"{policy_ms.loc[('walker2d', 'action_delay_2'), 'survival_mean']:.1f}±{policy_ms.loc[('walker2d', 'action_delay_2'), 'survival_std']:.1f}",
        f"{policy_ms.loc[('ant', 'obs_noise_0.02'), 'survival_mean']:.1f}±{policy_ms.loc[('ant', 'obs_noise_0.02'), 'survival_std']:.1f}",
        f"{wm_ms.loc[('ant', 'obs_noise_0.02', 20), 'nmse_mean']:.3f}±{wm_ms.loc[('ant', 'obs_noise_0.02', 20), 'nmse_std']:.3f}",
    ]
    for token in tokens:
        require(token in combined, f"docs missing locomotion multiseed value {token}")
    require(f"{wm_ms.loc[('ant', 'obs_noise_0.02', 20), 'rmse_mean']:.3f}" in combined,
            "docs missing Ant robust world-model raw RMSE 0.679")
    ablation = pd.read_csv(SHOW / "ant_world_model" / "normalization_fix_ablation.csv")
    row = ablation[(ablation["variant"] == "floor_0.05") & (ablation["condition"] == "obs_noise_0.02") & (ablation["horizon"] == 1)].iloc[0]
    require(float(row["nmse_mean"]) < 1.0 and float(row["rmse_mean"]) < 0.6,
            "Ant normalization ablation floor=0.05 result unexpected")

    wm_unc_path = SHOW / "world_model_uncertainty" / "long_horizon_summary.csv"
    wm_cal_path = SHOW / "world_model_uncertainty" / "calibration_summary.csv"
    require(wm_unc_path.exists() and wm_cal_path.exists(), "world-model uncertainty outputs missing")
    if wm_unc_path.exists() and wm_cal_path.exists():
        wm_unc = pd.read_csv(wm_unc_path).set_index(["env", "condition", "horizon"])
        wm_cal = pd.read_csv(wm_cal_path).set_index(["env", "condition", "horizon"])
        require(abs(float(wm_unc.loc[("walker2d", "nominal", 100), "nmse_mean"]) - 9.406) < 0.02,
                "Walker2d h=100 nominal NMSE changed unexpectedly")
        require(abs(float(wm_unc.loc[("hopper", "nominal", 100), "nmse_mean"]) - 58.954) < 0.1,
                "Hopper h=100 nominal NMSE changed unexpectedly")
        require(abs(float(wm_unc.loc[("humanoid", "nominal", 100), "nmse_mean"]) - 400.972) < 0.2,
                "Humanoid h=100 nominal NMSE changed unexpectedly")
        require(float(wm_cal.loc[("ant", "nominal", 100), "spearman_rho_std_vs_error"]) < 0,
                "Ant nominal h=100 uncertainty correlation changed unexpectedly")
        require("world_model_uncertainty/report.html" in combined,
                "docs missing world-model uncertainty report link")
        require("h=1–100" in combined or "h=1-100" in combined,
                "docs missing long-horizon h=1–100 mention")
        require("0%–87.5%" in combined or "0%-87.5%" in combined,
                "docs missing held-out coverage range 0%–87.5%")

    require((ROOT / "Dockerfile").exists(), "Dockerfile missing")
    require((ROOT / ".github" / "workflows" / "docker.yml").exists(), "Docker workflow missing")
    require("ghcr.io/3508723556/rl-controlbench" in combined,
            "docs missing GHCR image reference")
    require("tests-148%20passed" in readme, "README tests badge is not 148")
    control = pd.read_csv(SHOW / "control_demo" / "summary.csv")
    fixed = control["sampling"].eq("fixed")
    require(len(control) == 168 and int(fixed.sum()) == 120, "unexpected control sampling design")
    require(control.loc[fixed, "n_effective"].eq(1).all(), "fixed runs counted more than once")
    require(control.loc[fixed].filter(like="_ci95_").isna().all().all(), "fixed replays have CIs")
    paired = pd.read_csv(SHOW / "cem_randomized" / "episodes.csv")
    groups = pd.read_csv(SHOW / "cem_randomized" / "summary.csv")
    require(len(paired) == 1200 and paired["initial_state"].nunique() == 100,
            "randomized-start example must contain 100 distinct starts and 1,200 rows")
    require(paired.groupby("seed")["initial_state"].nunique().eq(1).all(),
            "initial state changes within a matched seed")
    require(not paired.duplicated(["seed", "policy", "delay_steps"]).any(),
            "duplicate seed, policy and delay in paired experiment")
    counts = paired.groupby(["policy", "delay_steps"])["success"].agg(["size", "sum"])
    require(len(counts) == 12 and counts["size"].eq(100).all(), "incomplete paired design")
    expected = {"pid": [100, 66, 0, 0], "lqr": [100, 100, 0, 0], "cem": [100, 100, 100, 0]}
    for policy, successes in expected.items():
        require(counts.loc[policy, "sum"].tolist() == successes, f"unexpected {policy} success counts")
    rates = groups.set_index(["policy", "delay_steps"])["success_mean"].sort_index()
    require(rates.equals(counts["sum"] / counts["size"]), "summary disagrees with episode counts")
    demo = (ROOT / "docs" / "demo_results.md").read_text("utf-8")
    require("PID 通过 66 组" in readme and "66/100" in demo,
            "paired PID result missing from docs")
    holdout = pd.read_csv(SHOW / "pd_holdout" / "episodes.csv")
    validation = pd.read_csv(SHOW / "pd_holdout" / "summary.csv")
    require(len(holdout) == 1600 and set(holdout["seed"]) == set(range(100, 200)),
            "unexpected validation seeds or episode count")
    require(holdout.groupby("seed")["initial_state"].nunique().eq(1).all()
            and not set(holdout["initial_state"]).intersection(paired["initial_state"]),
            "validation starts must be matched and distinct from the first sample")
    at_100ms = holdout.loc[holdout["delay_steps"].eq(2)].groupby("policy")
    require(at_100ms["success"].sum().to_dict() == {"pid": 0, "lqr": 0, "cem": 100, "my_pd": 100},
            "validation results at 100 ms have changed")
    for policy in ("my_pd", "cem"):
        for key, digits in (("rmse", 4), ("control_energy", 2)):
            value = at_100ms[key].mean().loc[policy]
            require(f"{value:.{digits}f}" in demo, f"{policy} {key} missing from validation notes")
    for frame in (control.loc[~fixed], groups, validation):
        for rate in ("success", "fell", "settled", "diverged"):
            low, high = frame[f"{rate}_ci95_low"], frame[f"{rate}_ci95_high"]
            require((low.ge(0) & high.le(1) & frame[f"{rate}_mean"].between(low, high)).all(),
                    f"invalid {rate} interval in control showcase")
    template_count = len(list((ROOT / "src" / "rl_controlbench" / "templates").glob("*.yaml")))
    require(template_count == 21, f"expected 21 bundled templates, found {template_count}")
    grid = pd.read_csv(SHOW / "sensitivity" / "episodes.csv", float_precision="round_trip")
    scores = pd.read_csv(SHOW / "sensitivity" / "sensitivity.csv")
    require(len(grid) == 6000 and set(grid.seed) == set(range(200, 300)),
            "sensitivity grid must use 100 starts and 6000 episodes")
    require(grid.groupby("seed").initial_state.nunique().eq(1).all()
            and grid.initial_state.nunique() == 100
            and not set(grid.initial_state).intersection(pd.concat([paired, holdout]).initial_state),
            "sensitivity starts must be paired and distinct from both earlier sets")
    require(len(scores) == 240 and scores.n.eq(100).all() and scores.n_effective.eq(100).all(),
            "expected 60 cells and four tolerance levels")
    keys = ["policy", "condition"]
    for tol in (.01, .02, .03, .05):
        flags = ~grid.fell & ~grid.diverged & grid.dwell_peak_abs_error.le(tol + 1e-12)
        counted = grid.assign(passed=flags).groupby(keys).passed.sum()
        recorded = scores.loc[scores.tolerance.eq(tol)].set_index(keys).n_success.sort_index()
        require(counted.equals(recorded), f"incorrect sensitivity scores at {tol}")
    require(grid.success.eq(~grid.fell & ~grid.diverged
                            & grid.dwell_peak_abs_error.le(grid.base_tolerance + 1e-12)).all(),
            "default success disagrees with dwell window")
    focus = scores.loc[scores.y_value.eq(1) & scores.x_value.eq(2)]
    notes = (ROOT / "docs" / "sensitivity.md").read_text(encoding="utf-8")
    for policy, label in [("pid_default", "默认 PID"), ("pid_2_02_1", "低增益 PID"),
                          ("pd_example", "示例 PD"), ("lqr", "LQR"), ("cem", "CEM")]:
        rows = focus.loc[focus.policy.eq(policy)].sort_values("tolerance")
        counts = " | ".join(map(str, rows.n_success))
        require(f"| {label} | {counts} | {rows.rmse_mean.iloc[0]:.4f} | "
                f"{rows.control_energy_mean.iloc[0]:.2f} |" in notes, f"incorrect figures for {policy}")

    scan = SHOW / "boundary"
    calibration = pd.read_csv(scan / "calibration" / "episodes.csv")
    evaluation = pd.read_csv(scan / "episodes.csv")
    cells = pd.read_csv(scan / "boundary_points.csv")
    limits = pd.read_csv(scan / "boundaries.csv")
    trials = pd.read_csv(scan / "tuning.csv")
    require(len(calibration) == 3360 and set(calibration.seed) == set(range(300, 310))
            and len(evaluation) == 10500 and set(evaluation.seed) == set(range(400, 500)),
            "unexpected calibration or evaluation sample")
    for frame in (calibration, evaluation):
        require(frame.groupby("seed").initial_state.nunique().eq(1).all()
                and not frame.duplicated(keys + ["seed"]).any(), "boundary samples must be paired")
    require(not set(evaluation.initial_state).intersection(calibration.initial_state)
            and evaluation.initial_state.nunique() == 100, "boundary holdout must be independent")
    require(len(trials) == 16 and trials.n.eq(210).all()
            and trials.set_index("candidate").passed.sort_index().equals(calibration.groupby("policy").success.sum())
            and set(trials.loc[trials.selected, "candidate"]) == {"pid_4", "lqr_4"}
            and trials.loc[trials.selected, "passed"].eq(141).all(), "incorrect calibration scores")
    require(len(cells) == 105 and cells.n.eq(100).all()
            and cells.set_index(keys).n_success.sort_index().equals(evaluation.groupby(keys).success.sum())
            and cells.filter(like="mode_").sum(axis=1).eq(cells.n).all()
            and cells.mode_success.eq(cells.n_success).all(), "invalid boundary counts")
    require(cells.status.eq("pass").eq(cells.success_ci95_low.ge(.9)).all()
            and cells.status.eq("fail").eq(cells.success_ci95_high.lt(.9)).all(), "incorrect Wilson status")
    require(len(limits) == 15 and limits.criterion.eq("wilson").all() and limits.target.eq(.9).all()
            and limits.first_fail_ms.eq(limits.prefix_limit_ms + 50).all()
            and not limits.reentry.any(), "incorrect delay limits")
    notes = (ROOT / "docs" / "boundary.md").read_text(encoding="utf-8")
    for policy, label in [("pid_default", "默认 PID"), ("lqr_default", "默认 LQR"), ("cem", "固定 CEM"),
                          ("pid_tuned", "整定 PID（PD）"), ("lqr_tuned", "整定 LQR")]:
        rows = limits.loc[limits.policy.eq(policy)].sort_values("value")
        passed = cells.loc[cells.policy.eq(policy) & cells.status.eq("pass")].groupby("value").delay_ms.max()
        require(rows.prefix_limit_ms.tolist() == passed.tolist() and len(rows) == 3,
                f"unexpected passing grid for {policy}")
        values = " | ".join(map(str, rows.prefix_limit_ms.astype(int)))
        require(f"| {label} | {values} |" in notes, f"incorrect delay limits for {policy}")

    lora_dir = SHOW / "vla_lora_policy_defense"
    lora_train_path = lora_dir / "training_summary.csv"
    lora_pairs_path = lora_dir / "paired_summary.csv"
    require(lora_train_path.exists() and lora_pairs_path.exists(), "LoRA defense summaries missing")
    require((lora_dir / "report.html").exists(), "LoRA defense report missing")
    require((lora_dir / "plots" / "lora_success_overview.png").exists(), "LoRA defense overview plot missing")
    if lora_train_path.exists() and lora_pairs_path.exists():
        lora_train = pd.read_csv(lora_train_path).set_index(["variant", "model"])
        lora_pairs = pd.read_csv(lora_pairs_path)
        require(int(lora_train.loc[("v2", "SmolVLA (base)"), "best_step"]) == 0,
                "v2 base should remain the identity step-0 adapter")
        require(int(lora_train.loc[("v2", "SmolVLA (Plus)"), "best_step"]) == 40,
                "v2 Plus best_step changed unexpectedly")
        require(int(lora_train.loc[("v3", "SmolVLA (base)"), "best_step"]) == 80,
                "v3 base best_step changed unexpectedly")
        require(int(lora_train.loc[("v3", "SmolVLA (Plus)"), "best_step"]) == 90,
                "v3 Plus best_step changed unexpectedly")
        require(abs(float(lora_train.loc[("v3", "SmolVLA (base)"), "val_corrupt_mse_after"]) - 0.13846) < 1e-4,
                "v3 base validation corrupt MSE changed unexpectedly")
        require(abs(float(lora_train.loc[("v3", "SmolVLA (Plus)"), "val_corrupt_mse_after"]) - 0.09825) < 1e-4,
                "v3 Plus validation corrupt MSE changed unexpectedly")
        require(abs(float(lora_train.loc[("v1", "SmolVLA (base)"), "val_clean_mse_after"]) - 0.004135) < 1e-5,
                "v1 base clean MSE change missing")
        require(set(lora_pairs["variant"]) == {"v1", "v2", "v3", "v4", "v5"}, "LoRA variants changed unexpectedly")
        for variant_id, expected_n in (("v1", 12), ("v2", 6), ("v3", 12), ("v4", 12), ("v5", 6)):
            sub = lora_pairs[lora_pairs["variant"] == variant_id]
            require(len(sub) == expected_n, f"LoRA {variant_id} pair count changed unexpectedly")
            require(float(sub["p_holm"].min()) > 0.05, f"LoRA {variant_id} unexpectedly has a Holm-significant pair")
        v3 = lora_pairs[lora_pairs["variant"] == "v3"]
        v3_clean = v3[v3["condition"] == "clean"].set_index("model")
        require(all(abs(float(v3_clean.loc[model, "success_b"]) - 1.0) < 1e-9 for model in v3_clean.index),
                "v3 clean success should remain 12/12 for both models")
        v3_plus = v3[v3["model"] == "SmolVLA (Plus)"].set_index("condition")
        require(abs(float(v3_plus.loc["blur_r8", "success_b"]) - 10 / 12) < 1e-6,
                "v3 Plus blur_r8 count changed unexpectedly")
        require(abs(float(v3_plus.loc["action_delay_5", "success_b"]) - 9 / 12) < 1e-6,
                "v3 Plus delay_5 count changed unexpectedly")
        v3_base_grad = v3[(v3["model"] == "SmolVLA (base)") & (v3["condition"] == "gradient_patch_adaptive")].iloc[0]
        require(abs(float(v3_base_grad["success_b"]) - 0.5) < 1e-6,
                "v3 base adaptive gradient success changed unexpectedly")
        for token in ("0.138460", "0.098250", "0.004135", "0.007210", "5/12→6/12", "9/12→10/12"):
            require(token in combined, f"docs missing LoRA result token {token}")
        require("vla_lora_policy_defense/report.html" in combined, "docs missing LoRA defense report link")

    lora10_dir = SHOW / "vla_lora_tasks10"
    lora10_pairs_path = lora10_dir / "paired_summary.csv"
    lora10_seed_path = lora10_dir / "seed_sensitivity_summary.csv"
    lora10_train_path = lora10_dir / "training_summary.csv"
    require(
        all(p.exists() for p in (lora10_pairs_path, lora10_seed_path, lora10_train_path)),
        "full 10-task LoRA summaries missing",
    )
    require((lora10_dir / "report.html").exists(), "full 10-task LoRA report missing")
    require((lora10_dir / "plots" / "lora_tasks10_success.png").exists(), "full 10-task LoRA success plot missing")
    require((lora10_dir / "plots" / "lora_tasks10_forest.png").exists(), "full 10-task LoRA forest plot missing")
    if all(p.exists() for p in (lora10_pairs_path, lora10_seed_path, lora10_train_path)):
        lora10 = pd.read_csv(lora10_pairs_path)
        lora10_seed = pd.read_csv(lora10_seed_path)
        lora10_train = pd.read_csv(lora10_train_path)
        require(len(lora10) == 12, "full 10-task LoRA pair count changed unexpectedly")
        require(int((lora10["p_holm_unit"] < 0.05).sum()) == 0,
                "full 10-task LoRA unit-level Holm result changed unexpectedly")
        require(int((lora10["p_holm_task"] < 0.05).sum()) == 0,
                "full 10-task LoRA task-level Holm result changed unexpectedly")
        require(int(lora10["n_tasks"].min()) == 10 and int(lora10["n_units"].min()) == 40,
                "full 10-task LoRA protocol dimensions changed unexpectedly")
        lookup = lora10.set_index(["model", "condition"])
        expected = {
            ("SmolVLA (base)", "clean"): 35 / 40,
            ("SmolVLA (base)", "action_delay_5"): 18 / 40,
            ("SmolVLA (base)", "gradient_patch_adaptive"): 15 / 40,
            ("SmolVLA (Plus)", "clean"): 37 / 40,
            ("SmolVLA (Plus)", "blur_r8"): 16 / 40,
            ("SmolVLA (Plus)", "action_delay_5"): 15 / 40,
            ("SmolVLA (Plus)", "gradient_patch_adaptive"): 19 / 40,
        }
        for key, value in expected.items():
            require(abs(float(lookup.loc[key, "lora_success"]) - value) < 1e-6,
                    f"full 10-task LoRA success changed for {key}")
        require(set(lora10_seed["seeds"]) == {3}, "LoRA seed summary should cover 3 seeds")
        seed_lookup = lora10_seed.set_index(["model", "condition"])
        require(seed_lookup.loc[("SmolVLA (Plus)", "blur_r8"), "per_seed_counts"] == "s0:10/12,s1:9/12,s2:9/12",
                "Plus blur 3-seed counts changed unexpectedly")
        require(seed_lookup.loc[("SmolVLA (base)", "action_delay_5"), "per_seed_counts"] == "s0:8/12,s1:7/12,s2:6/12",
                "base delay 3-seed counts changed unexpectedly")
        require(int(lora10_train["seed"].nunique()) == 3, "LoRA training summary should cover 3 seeds")
        require("vla_lora_tasks10/report.html" in combined, "docs missing full 10-task LoRA report link")
        for token in ("0.136888", "0.098027", "vla_lora_tasks10/report.html"):
            require(token in combined, f"docs missing v1.10 LoRA token {token}")
        if lora_train_path.exists():
            v4_base = lora_train.loc[("v4", "SmolVLA (base)")]
            v4_plus = lora_train.loc[("v4", "SmolVLA (Plus)")]
            require(int(v4_base["best_step"]) == 80 and int(v4_plus["best_step"]) == 90,
                    "v4 best_step values changed unexpectedly")
            require(int(v4_base["corrupt_views"]) == 2 and v4_base["corruption_aggregation"] == "max",
                    "v4 multi-view metadata changed unexpectedly")
            v5_base = lora_train.loc[("v5", "SmolVLA (base)")]
            v5_plus = lora_train.loc[("v5", "SmolVLA (Plus)")]
            require(int(v5_base["best_step"]) == 0, "v5 base should be the identity step-0 adapter")
            require(int(v5_plus["best_step"]) == 20, "v5 Plus best_step changed unexpectedly")
            require(int(v5_plus["adversarial_steps"]) == 2, "v5 adversarial metadata missing")
            v5_pairs = lora_pairs[lora_pairs["variant"] == "v5"]
            require(len(v5_pairs) == 6, "v5 paired results should cover Plus only")

    pgd_summary_path = SHOW / "vla_lora_policy_defense" / "pgd_linf_summary.csv"
    require(pgd_summary_path.exists(), "PGD-linf summary missing")
    if pgd_summary_path.exists():
        pgd_summary = pd.read_csv(pgd_summary_path).set_index(["model", "method"])
        require(int(pgd_summary.loc[("SmolVLA (base)", "baseline"), "n_success"]) == 10,
                "PGD-linf base baseline success changed unexpectedly")
        for method in ("baseline", "v3 LoRA", "v5 PGD-LoRA"):
            require(int(pgd_summary.loc[("SmolVLA (Plus)", method), "n_success"]) == 9,
                    f"PGD-linf Plus {method} success changed unexpectedly")
        require(int(pgd_summary["delta_max_pixels"].max()) == 8, "PGD-linf delta bound should be 8 pixels")
        require("vla_lora_policy_defense/pgd_linf_report.html" in combined,
                "docs missing PGD-linf report link")
        require((SHOW / "vla_lora_policy_defense" / "pgd_linf_report.html").exists(),
                "PGD-linf report file missing")
        require((SHOW / "vla_lora_policy_defense" / "pgd_linf_paired.csv").exists(),
                "PGD-linf paired CSV missing")
        pgd_pairs = pd.read_csv(SHOW / "vla_lora_policy_defense" / "pgd_linf_paired.csv")
        require(len(pgd_pairs) == 2 and (pgd_pairs["perm_p_two_sided"] > 0.05).all(),
                "PGD-linf paired tests changed unexpectedly")

    op_model_path = SHOW / "vla_operational_audit" / "summary_by_model.csv"
    op_cond_path = SHOW / "vla_operational_audit" / "summary_by_condition.csv"
    require(op_model_path.exists() and op_cond_path.exists(), "VLA operational audit CSVs missing")
    if op_model_path.exists() and op_cond_path.exists():
        op_model = pd.read_csv(op_model_path).set_index("model")
        op_cond = pd.read_csv(op_cond_path).set_index(["model", "condition"])
        require(abs(float(op_model.loc["SmolVLA (base)", "mean_policy_p95_ms"]) - 156.17) < 0.5,
                "VLA operational base p95 changed unexpectedly")
        require(abs(float(op_model.loc["pi0 (finetuned)", "mean_peak_gpu_memory_mb"]) - 8617.46) < 2.0,
                "VLA operational pi0 peak GPU memory changed unexpectedly")
        require(abs(float(op_cond.loc[("SmolVLA (base)", "compound_visual_action_strong"), "mean_action_delta_l2"]) - 0.611) < 0.005,
                "VLA operational strong-compound action delta changed unexpectedly")
        require("vla_operational_audit/report.html" in combined,
                "docs missing VLA operational audit report link")
        require("156" in combined and "208" in combined and "211" in combined,
                "docs missing VLA operational p95 latency results")
        require("40.0%" in combined and "58.8%" in combined and "30.6%" in combined,
                "docs missing VLA high-action-variation failure shares")

    lock = (ROOT / "requirements-vla.lock.txt").read_text(encoding="utf-8")
    for pinned in ("torch==2.11.0+cu128", "lerobot==0.7.1", "hf_libero==0.1.6", "robosuite==1.4.0", "mujoco==3.3.7"):
        require(pinned in lock, f"VLA lock missing {pinned}")
    require("-e git+https://github.com" not in lock, "VLA lock should install local repo, not a pinned remote commit")

    require("0.05/12" in power, "statistical_power.md missing Holm power simulation threshold")
    print(f"docs numbers check passed ({checks} assertions)")
    return errors


def main() -> int:
    errors = check()
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
