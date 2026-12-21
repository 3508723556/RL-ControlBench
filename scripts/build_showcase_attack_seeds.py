from __future__ import annotations

import html
import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SHOW = ROOT / "docs" / "showcase" / "vla_gradient_policy_defense"
FAMILIES = [
    ("SmolVLA (base)", "gradient", "gradient_patch", "gradient_patch_base", "gradient_patch_base_seed{seed}"),
    ("SmolVLA (Plus)", "gradient", "gradient_patch", "gradient_patch_plus", "gradient_patch_plus_seed{seed}"),
    ("SmolVLA (base)", "defense_aware_v3", "gradient_patch_purify_v3", "gradient_patch_v3_defended", "gradient_patch_v3_defended_seed{seed}"),
    ("SmolVLA (Plus)", "defense_aware_v3", "gradient_patch_purify_v3", "gradient_patch_v3_defended_plus", "gradient_patch_v3_defended_plus_seed{seed}"),
]
SEEDS = [1000, 1001, 1002]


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
        elif item.suffix.lower() in {".json", ".html", ".csv", ".txt", ".md"}:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(sanitize(item.read_text(encoding="utf-8")), encoding="utf-8")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def resolve_run(folder: str) -> Path | None:
    for candidate in (RUNS / folder, SHOW / "experiments" / folder):
        if (candidate / "vla_summary.csv").exists():
            return candidate
    return None


def main() -> None:
    per_seed = []
    for model, family, condition, seed0_dir, pattern in FAMILIES:
        for seed in SEEDS:
            folder = seed0_dir if seed == 1000 else pattern.format(seed=seed)
            run_dir = resolve_run(folder)
            if run_dir is None:
                continue
            summary = pd.read_csv(run_dir / "vla_summary.csv")
            row = summary[summary["condition"] == condition].iloc[0]
            episodes = pd.read_csv(run_dir / "vla_episodes.csv")
            shifts = []
            for text in episodes[episodes["condition"] == condition]["adaptive_patch"].dropna():
                meta = json.loads(text)
                if "action_shift_l2" in meta:
                    shifts.append(float(meta["action_shift_l2"]))
            per_seed.append(
                {
                    "model": model, "family": family, "condition": condition, "seed": seed,
                    "n": int(row["n"]), "n_success": int(row["n_success"]),
                    "success_rate": float(row["success_rate"]),
                    "mean_action_shift_l2": sum(shifts) / len(shifts) if shifts else float("nan"),
                    "run_dir": folder,
                }
            )
            if seed != 1000 and run_dir.parent != SHOW / "experiments":
                copy_sanitized(run_dir, SHOW / "experiments" / folder)
    df = pd.DataFrame(per_seed)
    df.to_csv(SHOW / "multiseed_attack_per_seed.csv", index=False, encoding="utf-8")
    agg = (
        df.groupby(["model", "family"], sort=False)
        .agg(
            seeds=("seed", "nunique"),
            episodes_per_seed=("n", "mean"),
            success_count_mean=("n_success", "mean"), success_count_std=("n_success", "std"),
            success_rate_mean=("success_rate", "mean"), success_rate_std=("success_rate", "std"),
            pooled_success=("n_success", "sum"), pooled_n=("n", "sum"),
            action_shift_mean=("mean_action_shift_l2", "mean"), action_shift_std=("mean_action_shift_l2", "std"),
        )
        .reset_index()
    )
    agg["pooled_success_rate"] = agg["pooled_success"] / agg["pooled_n"]
    agg.to_csv(SHOW / "multiseed_attack_summary.csv", index=False, encoding="utf-8")

    plot_dir = SHOW / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"{m}\n{f}" for m, f in zip(agg["model"], agg["family"])]
    x = range(len(agg))
    fig, ax = plt.subplots(figsize=(9.2, 4.4), layout="constrained")
    ax.bar(x, agg["success_rate_mean"], yerr=agg["success_rate_std"], capsize=4, color="#0072B2")
    for idx, (mean, n) in enumerate(zip(agg["success_rate_mean"], agg["seeds"])):
        ax.annotate(f"{100*mean:.1f}%\n({int(n)} seeds)", (idx, mean), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Attack success rate (mean ± std over seeds)")
    ax.set_title("Gradient attack seed variance (Goal, n=12 per seed)")
    ax.grid(axis="y", alpha=0.25)
    plot_path = plot_dir / "multiseed_attack_overview.png"
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    display = agg.copy()
    display["success_mean"] = [f"{a:.1f}/{b:.0f}" for a, b in zip(display["success_count_mean"], display["episodes_per_seed"])]
    display["success_std"] = display["success_count_std"].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}")
    display["pooled"] = [f"{int(a)}/{int(b)} ({100*c:.1f}%)" for a, b, c in zip(display["pooled_success"], display["pooled_n"], display["pooled_success_rate"])]
    display["shift"] = display["action_shift_mean"].map(lambda v: "—" if pd.isna(v) else f"{v:.3f}")
    table = display[["model", "family", "seeds", "success_mean", "success_std", "pooled", "shift"]].to_html(index=False, border=0, escape=True)
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gradient attack multi-seed variance</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1120px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.6}}
table{{border-collapse:collapse;width:100%;font-size:.82rem;margin:.6rem 0}}th,td{{border-bottom:1px solid #e4e7eb;padding:.35rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}</style>
</head><body><h1>白盒/防御感知梯度补丁的随机种子方差（Goal，每种子 n=12）</h1>
<p><a href="report.html">← 返回梯度攻击与防御报告</a> · <a href="defense_aware_gradient_report.html">防御感知梯度报告</a> · CSV：<a href="multiseed_attack_summary.csv">汇总</a> / <a href="multiseed_attack_per_seed.csv">逐种子</a></p>
<div class="note">每个种子使用相同任务 0/4/7 与 episode 0–3，但改变 <code>--seed</code>（1000/1001/1002），从而改变补丁初始化与策略流匹配噪声。表中每种子成功数 mean±std（n=3 seeds），并给出池化 36 回合成功率；这是对单一 seed 攻击结果的稳健性检查，不是更大任务覆盖。</div>
<img src="plots/multiseed_attack_overview.png" alt="Gradient attack multi-seed overview">
{table}
</body></html>"""
    (SHOW / "multiseed_attack_report.html").write_text(html_text, encoding="utf-8")
    print("wrote", SHOW / "multiseed_attack_report.html")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
