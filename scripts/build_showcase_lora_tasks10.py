#!/usr/bin/env python3
"""Build the v1.10 full 10-task LIBERO Goal LoRA defense showcase.

Primary protocol:
- LIBERO Goal tasks 0-9 x 4 initial states = 40 matched clusters, n=40/condition.
- Conditions: clean, blur_r8, action_delay_5, compound_visual_action_strong,
  compound_sensor_language, plus adaptive gradient patch.
- Baseline: no-LoRA SmolVLA base / Plus (clean/blur/delay from the committed
  v1.8 10-task full protocol, episodes 0-3; strong/sensor and gradient from new
  10-task no-LoRA runs).
- LoRA: clean-constrained v3 LoRA adapter (seed 0), trained only on Goal tasks
  1/2/3/5/6/8/9, so tasks 0/4/7 are held out and tasks 1/2/3/5/6/8/9 are seen.
- Supplementary: seed 1 and seed 2 adapters evaluated on the original 3-task
  (0/4/7) n=12/condition pilot to quantify adapter training-seed variance.
"""
from __future__ import annotations

import html
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from rl_controlbench.embodied.vla_hierarchy import build_hierarchical_paired_summary
from rl_controlbench.embodied.vla_stats import adjust_pvalues_holm, build_paired_vla_tables

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SHOW = ROOT / "docs" / "showcase" / "vla_lora_tasks10"
EXPERIMENTS = SHOW / "experiments"
MODELS = [("base", "SmolVLA (base)"), ("plus", "SmolVLA (Plus)")]
EVAL_CONDITIONS = [
    "clean", "blur_r8", "action_delay_5",
    "compound_visual_action_strong", "compound_sensor_language",
]
ALL_CONDITIONS = EVAL_CONDITIONS + ["gradient_patch_adaptive"]
BASE10_DIR = ROOT / "docs" / "showcase" / "vla_unified_tasks10" / "experiments"
HELD_OUT_TASKS = {0, 4, 7}
MAX_EPISODE_STEPS = 300


def sanitize(text: str) -> str:
    text = re.sub(r"/home/[^/\s\"']+", "~", text)
    return text.replace(str(ROOT), ".")


def copy_sanitized(src: Path, dest: Path) -> None:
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
            target.write_text(sanitize(item.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def load_episodes(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["success"] = (
        frame["success"].astype(str).str.lower().isin(["true", "1", "1.0", "yes"]).astype(int)
    )
    return frame


def resolve_run(folder: str, committed: Path) -> Path:
    source = RUNS / folder
    if (source / "vla_episodes.csv").exists():
        copy_sanitized(source, committed)
    if not (committed / "vla_episodes.csv").exists():
        raise FileNotFoundError(f"missing run {committed}")
    return committed


def build_baseline_episodes(key: str, dest: Path, *, extra_path: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    base10 = load_episodes(BASE10_DIR / f"{key}_goal" / "vla_episodes.csv")
    base10 = base10[
        (base10["episode"] <= 3)
        & (base10["condition"].isin(["clean", "blur_r8", "action_delay_5"]))
    ].copy()
    extra = load_episodes(extra_path)
    extra = extra[
        extra["condition"].isin(["compound_visual_action_strong", "compound_sensor_language"])
    ].copy()
    combined = pd.concat([base10, extra], ignore_index=True)
    combined.to_csv(dest / "vla_episodes.csv", index=False)
    provenance = {
        "baseline": "no LoRA",
        "clean_blur_delay_source": f"docs/showcase/vla_unified_tasks10/experiments/{key}_goal/vla_episodes.csv (episodes 0-3)",
        "strong_sensor_source": f"runs/lora_t10_{key}_extra",
        "rows": int(len(combined)),
        "tasks": sorted(int(x) for x in combined["task_id"].unique()),
        "conditions": sorted(combined["condition"].unique().tolist()),
    }
    (dest / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest / "vla_episodes.csv"


def load_training_rows() -> pd.DataFrame:
    import torch

    rows = []
    specs = [("v3", "seed0", ROOT / "models" / "vla_lora_smolvla_{key}_v3.pt")]
    specs += [
        ("v3", f"seed{seed}", ROOT / "models" / f"vla_lora_smolvla_{{key}}_v3_seed{seed}.pt")
        for seed in (1, 2)
    ]
    for variant, seed_label, template in specs:
        for key, label in MODELS:
            path = Path(str(template).format(key=key))
            if not path.exists():
                continue
            payload = torch.load(path, map_location="cpu", weights_only=False)
            rows.append({
                "variant": variant,
                "seed": 0 if seed_label == "seed0" else int(seed_label.replace("seed", "")),
                "model": label,
                "checkpoint": path.name,
                "best_step": payload.get("best_step"),
                "steps": payload.get("steps"),
                "train_frames": payload.get("train_frames"),
                "val_frames": payload.get("val_samples"),
                "task_ids": ",".join(str(x) for x in payload.get("task_ids", [])),
                "lora_parameter_count": payload.get("lora_parameter_count"),
                "val_corrupt_mse_before": payload.get("val_action_mse_corrupt_before"),
                "val_corrupt_mse_after": payload.get("val_action_mse_corrupt_after"),
                "val_clean_mse_before": payload.get("val_action_mse_clean_before"),
                "val_clean_mse_after": payload.get("val_action_mse_clean_after"),
                "clean_mse_limit": payload.get("clean_mse_limit"),
                "seconds": payload.get("seconds"),
            })
    return pd.DataFrame(rows)


def _compare_condition(
    base_frame: pd.DataFrame,
    lora_frame: pd.DataFrame,
    condition: str,
    *,
    output_condition: str | None = None,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> dict:
    base_sub = base_frame[base_frame["condition"] == condition].copy()
    lora_sub = lora_frame[lora_frame["condition"] == condition].copy()
    if base_sub.empty or lora_sub.empty:
        raise ValueError(f"missing rows for condition {condition!r}")
    with tempfile.TemporaryDirectory(prefix="lora10_pair_") as tmp:
        tmp_root = Path(tmp)
        a_dir, b_dir = tmp_root / "baseline", tmp_root / "lora"
        a_dir.mkdir()
        b_dir.mkdir()
        base_sub.assign(condition="compare").to_csv(a_dir / "vla_episodes.csv", index=False)
        lora_sub.assign(condition="compare").to_csv(b_dir / "vla_episodes.csv", index=False)
        overall, _ = build_paired_vla_tables(
            a_dir, b_dir, labels=["baseline", "LoRA v3"], n_resamples=n_resamples, seed=seed
        )
    unit = overall.iloc[0].to_dict()
    hier = build_hierarchical_paired_summary(
        base_sub, lora_sub, labels=("baseline", "LoRA v3"),
        n_resamples=n_resamples, seed=seed,
    )
    return {
        "condition": output_condition or condition,
        "n_matched_episodes": int(unit["n_matched_episodes"]),
        "n_units": int(unit["n_units"]),
        "n_tasks": int(unit["n_tasks"]),
        "baseline_success": float(unit["success_a"]),
        "lora_success": float(unit["success_b"]),
        "lora_minus_baseline": -float(unit["mean_diff"]),
        "unit_ci95_low": -float(unit["diff_ci95_high"]),
        "unit_ci95_high": -float(unit["diff_ci95_low"]),
        "unit_perm_p_two_sided": float(unit["perm_p_two_sided"]),
        "task_ci95_low": -float(hier["hier_ci95_high"]),
        "task_ci95_high": -float(hier["hier_ci95_low"]),
        "task_perm_p_two_sided": float(hier["task_perm_p_two_sided"]),
        "task_perm_exact": bool(hier["task_perm_exact"]),
        "only_lora": int(unit["only_b"]),
        "only_baseline": int(unit["only_a"]),
        "both_success": int(unit["both_success"]),
        "both_fail": int(unit["both_fail"]),
    }


def build_paired_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    per_task_rows = []
    for key, label in MODELS:
        base_extra_dir = resolve_run(f"lora_t10_{key}_extra", EXPERIMENTS / f"baseline_extra_{key}")
        base_path = build_baseline_episodes(
            key, EXPERIMENTS / f"baseline_{key}", extra_path=base_extra_dir / "vla_episodes.csv"
        )
        base_frame = load_episodes(base_path)
        lora_dir = resolve_run(f"lora_t10_v3_eval_{key}", EXPERIMENTS / f"lora_v3_{key}")
        lora_frame = load_episodes(lora_dir / "vla_episodes.csv")
        grad_base_dir = resolve_run(f"lora_t10_grad_{key}", EXPERIMENTS / f"grad_baseline_{key}")
        grad_lora_dir = resolve_run(f"lora_t10_v3_grad_{key}", EXPERIMENTS / f"grad_lora_v3_{key}")
        grad_base = load_episodes(grad_base_dir / "vla_episodes.csv")
        grad_lora = load_episodes(grad_lora_dir / "vla_episodes.csv")

        for condition in EVAL_CONDITIONS:
            row = _compare_condition(base_frame, lora_frame, condition)
            row["model"] = label
            rows.append(row)
        grad_row = _compare_condition(
            grad_base, grad_lora, "gradient_patch",
            output_condition="gradient_patch_adaptive",
        )
        grad_row["model"] = label
        rows.append(grad_row)

        for condition in ALL_CONDITIONS:
            raw_condition = "gradient_patch" if condition == "gradient_patch_adaptive" else condition
            b = grad_base if condition == "gradient_patch_adaptive" else base_frame
            l = grad_lora if condition == "gradient_patch_adaptive" else lora_frame
            merged = (
                b[b["condition"] == raw_condition][["task_id", "episode", "seed", "success"]]
                .rename(columns={"success": "baseline_success"})
                .merge(
                    l[l["condition"] == raw_condition][["task_id", "episode", "seed", "success"]]
                    .rename(columns={"success": "lora_success"}),
                    on=["task_id", "episode", "seed"], how="outer", validate="one_to_one",
                )
            )
            for task_id, group in merged.groupby("task_id", sort=True):
                per_task_rows.append({
                    "model": label,
                    "condition": condition,
                    "task_id": int(task_id),
                    "split": "held_out" if int(task_id) in HELD_OUT_TASKS else "seen",
                    "n": int(len(group)),
                    "baseline_success": float(group["baseline_success"].mean()),
                    "lora_success": float(group["lora_success"].mean()),
                    "lora_minus_baseline": float(
                        group["lora_success"].mean() - group["baseline_success"].mean()
                    ),
                })

    pairs = pd.DataFrame(rows)
    pairs["p_holm_unit"] = adjust_pvalues_holm(pairs["unit_perm_p_two_sided"].tolist())
    pairs["p_holm_task"] = adjust_pvalues_holm(pairs["task_perm_p_two_sided"].tolist())
    return pairs, pd.DataFrame(per_task_rows)


def build_split_summary(pairs: pd.DataFrame, per_task: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, condition), group in per_task.groupby(["model", "condition"], sort=False):
        for split in ("all", "held_out", "seen"):
            sub = group if split == "all" else group[group["split"] == split]
            if sub.empty:
                continue
            pair_row = pairs[(pairs["model"] == model) & (pairs["condition"] == condition)].iloc[0]
            rows.append({
                "model": model,
                "condition": condition,
                "split": split,
                "n_tasks": int(sub["task_id"].nunique()),
                "n_episodes": int(sub["n"].sum()),
                "baseline_success": float(sub["baseline_success"].mean()),
                "lora_success": float(sub["lora_success"].mean()),
                "lora_minus_baseline": float(sub["lora_minus_baseline"].mean()),
                "unit_holm_p": float(pair_row["p_holm_unit"]),
                "task_holm_p": float(pair_row["p_holm_task"]),
            })
    return pd.DataFrame(rows)


def _paired_telemetry_mean(b: pd.DataFrame, l: pd.DataFrame, column: str) -> tuple[float | None, float | None]:
    if column not in b.columns or column not in l.columns:
        return None, None
    bv = pd.to_numeric(b[column], errors="coerce").dropna()
    lv = pd.to_numeric(l[column], errors="coerce").dropna()
    if len(bv) != len(b) or len(lv) != len(l) or not len(b):
        return None, None
    return float(bv.mean()), float(lv.mean())


def _mean_nonnull(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.mean()) if len(values) else None


def build_run_summary() -> pd.DataFrame:
    rows = []
    for key, label in MODELS:
        sources = {
            "baseline": load_episodes(EXPERIMENTS / f"baseline_{key}" / "vla_episodes.csv"),
            "lora": load_episodes(EXPERIMENTS / f"lora_v3_{key}" / "vla_episodes.csv"),
            "grad_baseline": load_episodes(EXPERIMENTS / f"grad_baseline_{key}" / "vla_episodes.csv"),
            "grad_lora": load_episodes(EXPERIMENTS / f"grad_lora_v3_{key}" / "vla_episodes.csv"),
        }
        for condition in ALL_CONDITIONS:
            raw = "gradient_patch" if condition == "gradient_patch_adaptive" else condition
            b = sources["grad_baseline"] if condition == "gradient_patch_adaptive" else sources["baseline"]
            l = sources["grad_lora"] if condition == "gradient_patch_adaptive" else sources["lora"]
            b = b[b["condition"] == raw]
            l = l[l["condition"] == raw]
            bdelta, ldelta = _paired_telemetry_mean(b, l, "mean_action_delta_l2")
            bp95, lp95 = _paired_telemetry_mean(b, l, "policy_step_ms_p95")
            bmem, lmem = _paired_telemetry_mean(b, l, "peak_gpu_memory_mb")
            bwall, lwall = _paired_telemetry_mean(b, l, "wall_time_s")
            rows.append({
                "model": label,
                "condition": condition,
                "n_baseline": int(len(b)),
                "n_lora": int(len(l)),
                "baseline_success": float(b["success"].mean()),
                "lora_success": float(l["success"].mean()),
                "baseline_timeout_rate": float(((b["success"] == 0) & (b["steps"] >= MAX_EPISODE_STEPS)).mean()),
                "lora_timeout_rate": float(((l["success"] == 0) & (l["steps"] >= MAX_EPISODE_STEPS)).mean()),
                "baseline_mean_wall_time_s": bwall,
                "lora_mean_wall_time_s": lwall,
                "baseline_action_delta_l2": bdelta,
                "lora_action_delta_l2": ldelta,
                "baseline_policy_p95_ms": bp95,
                "lora_policy_p95_ms": lp95,
                "baseline_peak_gpu_mb": bmem,
                "lora_peak_gpu_mb": lmem,
            })
    return pd.DataFrame(rows)


def _seed_eval_frame(key: str, seed: int) -> pd.DataFrame | None:
    if seed == 0:
        candidates = [
            RUNS / f"lora_v3_eval_{key}",
            ROOT / "docs" / "showcase" / "vla_lora_policy_defense" / "experiments" / f"v3_eval_{key}",
        ]
    else:
        candidates = [
            RUNS / f"lora_v3_seed{seed}_eval_{key}",
            EXPERIMENTS / f"seed{seed}_{key}",
        ]
    for path in candidates:
        csv_path = path / "vla_episodes.csv"
        if csv_path.exists():
            return load_episodes(csv_path)
    return None


def build_seed_sensitivity(seeds: tuple[int, ...] = (0, 1, 2)) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for key, label in MODELS:
        baseline = load_episodes(
            ROOT / "docs" / "showcase" / "vla_operational_audit" / "experiments" / key / "vla_episodes.csv"
        )
        for seed in seeds:
            frame = _seed_eval_frame(key, seed)
            if frame is None:
                continue
            for condition in EVAL_CONDITIONS:
                b = baseline[baseline["condition"] == condition]
                l = frame[frame["condition"] == condition]
                if b.empty or l.empty:
                    continue
                rows.append({
                    "model": label,
                    "seed": int(seed),
                    "condition": condition,
                    "n": int(len(l)),
                    "baseline_success": float(b["success"].mean()),
                    "lora_success": float(l["success"].mean()),
                    "lora_minus_baseline": float(l["success"].mean() - b["success"].mean()),
                })
    by_seed = pd.DataFrame(rows)
    if by_seed.empty:
        return by_seed, pd.DataFrame()
    summary_rows = []
    for (model, condition), group in by_seed.groupby(["model", "condition"], sort=False):
        summary_rows.append({
            "model": model,
            "condition": condition,
            "seeds": int(group["seed"].nunique()),
            "baseline_success": float(group["baseline_success"].iloc[0]),
            "lora_success_mean": float(group["lora_success"].mean()),
            "lora_success_std": float(group["lora_success"].std(ddof=1)) if len(group) > 1 else float("nan"),
            "diff_mean": float(group["lora_minus_baseline"].mean()),
            "diff_std": float(group["lora_minus_baseline"].std(ddof=1)) if len(group) > 1 else float("nan"),
            "per_seed_counts": ",".join(
                f"s{int(r.seed)}:{int(round(r.lora_success * r.n))}/{int(r.n)}"
                for r in group.itertuples(index=False)
            ),
        })
    return by_seed, pd.DataFrame(summary_rows)


def _plot_success(run_summary: pd.DataFrame) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    short = ["clean", "blur_r8", "delay5", "strong\ncompound", "sensor+\nlanguage", "gradient\npatch"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), sharey=True)
    x = np.arange(len(ALL_CONDITIONS))
    width = 0.38
    for ax, (_, model_label) in zip(axes.flat, MODELS):
        sub = run_summary[run_summary["model"] == model_label].set_index("condition")
        base = [100 * float(sub.loc[c, "baseline_success"]) for c in ALL_CONDITIONS]
        lora = [100 * float(sub.loc[c, "lora_success"]) for c in ALL_CONDITIONS]
        ax.bar(x - width / 2, base, width, label="baseline (no LoRA)", color="#0072B2")
        ax.bar(x + width / 2, lora, width, label="LoRA v3", color="#D55E00")
        for xi, val in zip(x - width / 2, base):
            ax.text(xi, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=7)
        for xi, val in zip(x + width / 2, lora):
            ax.text(xi, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=8)
        ax.set_ylim(0, 108)
        ax.set_title(f"{model_label} · Goal 10 tasks (n=40/condition)", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper right", fontsize=8, frameon=False)
    axes[0].set_ylabel("Success rate (%)")
    fig.suptitle("Clean-constrained LoRA v3 vs no-LoRA baseline across all 10 LIBERO Goal tasks", fontsize=11)
    fig.tight_layout()
    out = SHOW / "plots" / "lora_tasks10_success.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_forest(pairs: pd.DataFrame) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    short = {
        "clean": "clean", "blur_r8": "blur_r8", "action_delay_5": "delay5",
        "compound_visual_action_strong": "strong compound",
        "compound_sensor_language": "sensor+language",
        "gradient_patch_adaptive": "gradient patch",
    }
    rows = pairs.reset_index(drop=True)
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.2, 5.8), layout="constrained")
    ax.axvline(0.0, color="#7b8794", linestyle="--", linewidth=1.0)
    for idx, r in rows.iterrows():
        unit_lo, unit_hi = 100 * r["unit_ci95_low"], 100 * r["unit_ci95_high"]
        task_lo, task_hi = 100 * r["task_ci95_low"], 100 * r["task_ci95_high"]
        ax.plot([unit_lo, unit_hi], [idx + 0.13, idx + 0.13], color="#0072B2", lw=2.0)
        ax.plot([task_lo, task_hi], [idx - 0.13, idx - 0.13], color="#D55E00", lw=2.0)
        point = 100 * r["lora_minus_baseline"]
        ax.plot(point, idx, marker="o", color="#1f2933", ms=4.5)
        ax.annotate(
            f"{point:+.1f}  p_task(Holm)={r['p_holm_task']:.3f}",
            (point, idx), xytext=(7, 0), textcoords="offset points", va="center", fontsize=7.5,
        )
    labels = [
        f"{'base' if 'base' in r['model'] else 'Plus'} · {short.get(r['condition'], r['condition'])}"
        for _, r in rows.iterrows()
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("LoRA v3 − baseline paired success difference (percentage points)")
    ax.set_title("Paired effect across Goal 10 tasks: unit 95% CI (blue) vs task 95% CI (orange)")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    out = SHOW / "plots" / "lora_tasks10_forest.png"
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return out


def _fmt_count(rate: float, n: int = 40) -> str:
    return f"{int(round(float(rate) * n))}/{n} ({100 * float(rate):.1f}%)"


def _write_report(
    pairs: pd.DataFrame,
    split: pd.DataFrame,
    per_task: pd.DataFrame,
    run_summary: pd.DataFrame,
    seed_by_seed: pd.DataFrame,
    seed_summary: pd.DataFrame,
    training: pd.DataFrame,
    success_plot: Path,
    forest_plot: Path,
) -> None:
    unit_sig = int((pairs["p_holm_unit"] < 0.05).sum())
    task_sig = int((pairs["p_holm_task"] < 0.05).sum())
    pair_rows = []
    for _, r in pairs.iterrows():
        pair_rows.append(
            "<tr>"
            f"<td>{html.escape(str(r['model']))}</td><td>{html.escape(str(r['condition']))}</td>"
            f"<td>{_fmt_count(r['baseline_success'])}</td><td>{_fmt_count(r['lora_success'])}</td>"
            f"<td>{100 * r['lora_minus_baseline']:+.1f} pts</td>"
            f"<td>[{100 * r['unit_ci95_low']:+.1f}, {100 * r['unit_ci95_high']:+.1f}]</td>"
            f"<td>{r['unit_perm_p_two_sided']:.4f}</td><td>{r['p_holm_unit']:.3f}</td>"
            f"<td>[{100 * r['task_ci95_low']:+.1f}, {100 * r['task_ci95_high']:+.1f}]</td>"
            f"<td>{r['task_perm_p_two_sided']:.4f}</td><td>{r['p_holm_task']:.3f}</td>"
            "</tr>"
        )

    split_pivot_rows = []
    for (model, condition), group in split.groupby(["model", "condition"], sort=False):
        g = group.set_index("split")
        if "all" not in g.index:
            continue
        def _cell(idx: str, field: str) -> str:
            if idx not in g.index:
                return "—"
            return f"{100 * float(g.loc[idx, field]):+.1f}"
        split_pivot_rows.append(
            f"<tr><td>{html.escape(str(model))}</td><td>{html.escape(str(condition))}</td>"
            f"<td>{_fmt_count(g.loc['all', 'baseline_success'])}</td>"
            f"<td>{_fmt_count(g.loc['all', 'lora_success'])}</td>"
            f"<td>{_cell('all', 'lora_minus_baseline')}</td>"
            f"<td>{_cell('held_out', 'lora_minus_baseline')}</td>"
            f"<td>{_cell('seen', 'lora_minus_baseline')}</td></tr>"
        )

    telemetry_rows = []
    for _, r in run_summary.iterrows():
        def _num(v, digits=3):
            return "—" if pd.isna(v) else f"{float(v):.{digits}f}"
        telemetry_rows.append(
            f"<tr><td>{html.escape(str(r['model']))}</td><td>{html.escape(str(r['condition']))}</td>"
            f"<td>{100 * r['baseline_success']:.1f}% → {100 * r['lora_success']:.1f}%</td>"
            f"<td>{100 * r['baseline_timeout_rate']:.1f}% → {100 * r['lora_timeout_rate']:.1f}%</td>"
            f"<td>{_num(r['baseline_action_delta_l2'])} → {_num(r['lora_action_delta_l2'])}</td>"
            f"<td>{_num(r['baseline_policy_p95_ms'], 1)} → {_num(r['lora_policy_p95_ms'], 1)}</td>"
            f"<td>{_num(r['baseline_peak_gpu_mb'], 0)} → {_num(r['lora_peak_gpu_mb'], 0)}</td></tr>"
        )

    seed_rows = []
    for _, r in seed_summary.iterrows():
        mean = 100 * float(r["diff_mean"])
        std = "—" if pd.isna(r["diff_std"]) else f"{100 * float(r['diff_std']):.1f}"
        seed_rows.append(
            f"<tr><td>{html.escape(str(r['model']))}</td><td>{html.escape(str(r['condition']))}</td>"
            f"<td>{int(r['seeds'])}</td><td>{html.escape(str(r['per_seed_counts']))}</td>"
            f"<td>{mean:+.1f} pts</td><td>{std}</td></tr>"
        )

    training_rows = []
    for _, r in training.iterrows():
        training_rows.append(
            f"<tr><td>seed {int(r['seed'])}</td><td>{html.escape(str(r['model']))}</td>"
            f"<td>{html.escape(str(r['task_ids']))}</td>"
            f"<td>{int(r['steps'])} / {int(r['best_step'])}</td>"
            f"<td>{float(r['val_corrupt_mse_before']):.4f} → {float(r['val_corrupt_mse_after']):.4f}</td>"
            f"<td>{float(r['val_clean_mse_before']):.5f} → {float(r['val_clean_mse_after']):.5f}</td>"
            f"<td>{float(r['seconds']):.0f}</td></tr>"
        )

    clean_lines = []
    for model in ("SmolVLA (base)", "SmolVLA (Plus)"):
        row = pairs[(pairs["model"] == model) & (pairs["condition"] == "clean")].iloc[0]
        grad = pairs[(pairs["model"] == model) & (pairs["condition"] == "gradient_patch_adaptive")].iloc[0]
        clean_lines.append(
            f"{model}：clean {_fmt_count(row['baseline_success'])} → {_fmt_count(row['lora_success'])}"
            f"（{100 * row['lora_minus_baseline']:+.1f} pts，unit Holm {row['p_holm_unit']:.3f}，"
            f"task Holm {row['p_holm_task']:.3f}）；自适应梯度补丁 "
            f"{_fmt_count(grad['baseline_success'])} → {_fmt_count(grad['lora_success'])}"
            f"（task Holm {grad['p_holm_task']:.3f}）"
        )

    img_success = success_plot.relative_to(SHOW).as_posix()
    img_forest = forest_plot.relative_to(SHOW).as_posix()
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Full 10-task LoRA defense evaluation</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1320px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.6}}
table{{border-collapse:collapse;width:100%;font-size:.78rem;margin:.6rem 0}}th,td{{border-bottom:1px solid #e4e7eb;padding:.34rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb;border-radius:8px}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}
code{{background:#f7f9fb;padding:.08rem .3rem}}a{{color:#0072b2;text-decoration:none}}a:hover{{text-decoration:underline}}</style>
</head><body><h1>完整 10 任务 LIBERO Goal 上的策略权重级 LoRA 防御评估</h1>
<p><a href="../index.html">← 展示总览</a> · CSV：<a href="paired_summary.csv">配对总览</a> / <a href="paired_by_condition_tasklevel.csv">配对明细</a> / <a href="split_summary.csv">留出/已见任务拆分</a> / <a href="per_task_summary.csv">逐任务</a> / <a href="run_summary.csv">运行与遥测</a> / <a href="seed_sensitivity_summary.csv">多种子</a> / <a href="training_summary.csv">训练摘要</a></p>
<div class="note">本轮把 v1.9.0 的 Goal 3 任务（n=12）试点扩展到 <b>Goal 全部 10 个任务 × 4 个初始状态 = 40 个匹配聚类单元（n=40/条件）</b>，统一 seed=1000、action_steps=10、max_episode_steps=300。LoRA v3 adapter 仅在 Goal 1/2/3/5/6/8/9 上训练，因此任务 0/4/7 是严格留出，任务 1/2/3/5/6/8/9 是已见任务；下文同时报告 all / held-out / seen 三组。clean/blur_r8/action_delay_5 的 no-LoRA baseline 来自已提交 v1.8 完整 10 任务协议（episodes 0–3）；strong compound 与 sensor+language baseline 为本次新跑的 10 任务无 LoRA 对照；自适应梯度补丁 baseline 与 LoRA 版本均在 10 任务上重新优化（24px sign-PGD，seed 1000）。</div>
<p><b>核心结果：</b>12 组“模型 × 条件”配对中，单元级 Holm 显著 <b>{unit_sig}/12</b>，10 任务精确任务级符号翻转（2¹⁰=1024，最小双侧 p=0.001953）经 12 组 Holm 后显著 <b>{task_sig}/12</b>。{'；'.join(html.escape(x) for x in clean_lines)}。</p>
<img src="{img_success}" alt="LoRA v3 vs baseline success across 10 Goal tasks">
<h2>配对结果（LoRA v3 − baseline，正值为 LoRA 更高）</h2>
<div style="overflow-x:auto"><table>
<tr><th>模型</th><th>条件</th><th>baseline</th><th>LoRA v3</th><th>配对差</th>
<th>unit 95% CI (pts)</th><th>unit 置换 p</th><th>unit Holm（12 组）</th>
<th>task 95% CI (pts)</th><th>task 精确 p</th><th>task Holm（12 组）</th></tr>
{''.join(pair_rows)}
</table></div>
<img src="{img_forest}" alt="Unit-level and task-level paired effect forest plot">
<h2>留出任务 0/4/7 vs 已见任务 1/2/3/5/6/8/9</h2>
<p>下表“总差/留出差/已见差”均为 LoRA−baseline 成功率差（百分点）；留出任务仅 3 个（n=12），只作方向性参考，不能替代任务级检验。</p>
<div style="overflow-x:auto"><table>
<tr><th>模型</th><th>条件</th><th>baseline</th><th>LoRA v3</th><th>总差</th><th>留出差（0/4/7）</th><th>已见差（7 任务）</th></tr>
{''.join(split_pivot_rows)}
</table></div>
<h2>运行与连续遥测（baseline → LoRA v3）</h2>
<p>动作变化 L2、策略 P95 与峰值显存只在双方均完整记录（n=40）时展示；clean/blur_r8/delay 的无 LoRA 基线来自 v1.8 旧协议，未记录这些遥测字段，因此显示“—”。共享 4090 的延迟受竞争影响，不是纯推理基准。</p>
<div style="overflow-x:auto"><table>
<tr><th>模型</th><th>条件</th><th>成功率</th><th>timeout 率</th><th>平均动作变化 L2</th><th>策略 P95 (ms)</th><th>峰值显存 (MB)</th></tr>
{''.join(telemetry_rows)}
</table></div>
<h2>多种子敏感性（原 3 任务 n=12/条件试点）</h2>
<p>seed 1/2 仅在同一 v3 配方与训练任务上改变 LoRA 训练 seed（不同采集帧与初始化），在任务 0/4/7 上重新闭环评测；seed 0 为全 10 任务主实验的 adapter。该表用于展示训练 seed 方差，不替代全 10 任务主结论。</p>
<div style="overflow-x:auto"><table>
<tr><th>模型</th><th>条件</th><th>seed 数</th><th>各 seed 成功数</th><th>平均差（LoRA−baseline）</th><th>标准差（pts）</th></tr>
{''.join(seed_rows)}
</table></div>
<h2>训练检查点摘要</h2>
<div style="overflow-x:auto"><table>
<tr><th>训练 seed</th><th>模型</th><th>训练任务</th><th>steps / best_step</th><th>验证扰动 MSE</th><th>验证 clean MSE</th><th>耗时 (s)</th></tr>
{''.join(training_rows)}
</table></div>
<p>方法与局限：v3 冻结 SmolVLA 基座，在 action expert 最后 4 层与动作投影层训练 33 个 LoRA 模块（rank 4 / 237,888 参数），每步使用 clean+corrupt 双视图，并以 clean 预算惩罚与梯度裁剪约束标称行为。当前仅评测 SmolVLA base/Plus，pi0 未接入；仍无跨仿真器/真机、无 LoRA 对抗微调或多攻击联合训练、无外部真实用户；n=40/条件跨 10 个任务，但仅 3 个任务严格留出，统计结论应结合任务层级 CI 与效应量阅读。复现：<code>python scripts/build_showcase_lora_tasks10.py</code>。</p>
</body></html>"""
    (SHOW / "report.html").write_text(html_text, encoding="utf-8")


def main() -> None:
    SHOW.mkdir(parents=True, exist_ok=True)
    if EXPERIMENTS.exists():
        shutil.rmtree(EXPERIMENTS)
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    for seed in (1, 2):
        for key, _ in MODELS:
            src = RUNS / f"lora_v3_seed{seed}_eval_{key}"
            if (src / "vla_episodes.csv").exists():
                copy_sanitized(src, EXPERIMENTS / f"seed{seed}_{key}")

    pairs, per_task = build_paired_tables()
    pairs.to_csv(SHOW / "paired_summary.csv", index=False, encoding="utf-8")
    pairs.to_csv(SHOW / "paired_by_condition_tasklevel.csv", index=False, encoding="utf-8")
    per_task.to_csv(SHOW / "per_task_summary.csv", index=False, encoding="utf-8")
    split = build_split_summary(pairs, per_task)
    split.to_csv(SHOW / "split_summary.csv", index=False, encoding="utf-8")
    run_summary = build_run_summary()
    run_summary.to_csv(SHOW / "run_summary.csv", index=False, encoding="utf-8")
    seed_by_seed, seed_summary = build_seed_sensitivity()
    seed_by_seed.to_csv(SHOW / "seed_sensitivity_by_seed.csv", index=False, encoding="utf-8")
    seed_summary.to_csv(SHOW / "seed_sensitivity_summary.csv", index=False, encoding="utf-8")
    training = load_training_rows()
    training.to_csv(SHOW / "training_summary.csv", index=False, encoding="utf-8")

    success_plot = _plot_success(run_summary)
    forest_plot = _plot_forest(pairs)
    _write_report(
        pairs, split, per_task, run_summary, seed_by_seed, seed_summary, training,
        success_plot, forest_plot,
    )
    print("wrote", SHOW / "report.html")
    print(
        "unit Holm significant:",
        int((pairs["p_holm_unit"] < 0.05).sum()), "/", len(pairs),
        "| task Holm significant:",
        int((pairs["p_holm_task"] < 0.05).sum()), "/", len(pairs),
    )
    print(
        pairs[["model", "condition", "baseline_success", "lora_success", "lora_minus_baseline", "p_holm_unit", "p_holm_task"]]
        .round(4)
        .to_string(index=False)
    )
    print("seed rows:", len(seed_by_seed), "training rows:", len(training))


if __name__ == "__main__":
    main()
