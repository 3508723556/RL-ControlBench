from __future__ import annotations

import html
import re
import shutil
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from rl_controlbench.embodied.vla_stats import adjust_pvalues_holm, build_paired_vla_tables

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SHOW = ROOT / "docs" / "showcase" / "vla_compound_strength"
MODELS = [("base", "SmolVLA (base)"), ("plus", "SmolVLA (Plus)"), ("pi0", "pi0 (finetuned)")]
CONDITIONS = [
    "compound_visual_action_mild", "compound_visual_action_medium",
    "compound_visual_action_strong", "compound_sensor_language",
]
PAIRINGS = [
    ("compound_visual_action_medium", "compound_visual_action_mild", "medium vs mild"),
    ("compound_visual_action_strong", "compound_visual_action_medium", "strong vs medium"),
    ("compound_visual_action_strong", "compound_visual_action_mild", "strong vs mild"),
    ("compound_sensor_language", "compound_visual_action_medium", "sensor_language vs medium"),
]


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


def subset(source: Path, condition: str, out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    frame = pd.read_csv(source / "vla_episodes.csv")
    sub = frame[frame["condition"] == condition].copy()
    sub["condition"] = "compare"
    sub.to_csv(out / "vla_episodes.csv", index=False)
    return out


def main() -> None:
    SHOW.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    pair_rows = []
    for key, label in MODELS:
        source = RUNS / f"compound_strength_{key}"
        committed = SHOW / "experiments" / key
        run_dir = source if (source / "vla_summary.csv").exists() else committed
        if not (run_dir / "vla_summary.csv").exists():
            raise FileNotFoundError(f"missing {run_dir}")
        if run_dir != committed:
            copy_sanitized(run_dir, committed)
        summary = pd.read_csv(run_dir / "vla_summary.csv")
        for condition in CONDITIONS:
            row = summary[summary["condition"] == condition].iloc[0]
            summary_rows.append(
                {
                    "model": label, "condition": condition, "n": int(row["n"]),
                    "n_success": int(row["n_success"]), "success_rate": float(row["success_rate"]),
                    "success_ci95_low": float(row["success_ci95_low"]),
                    "success_ci95_high": float(row["success_ci95_high"]),
                }
            )
        for idx, (cond_a, cond_b, text) in enumerate(PAIRINGS):
            with tempfile.TemporaryDirectory(prefix=f"compound_{key}_") as tmp:
                tmp_a = Path(tmp) / "a"
                tmp_b = Path(tmp) / "b"
                subset(run_dir, cond_a, tmp_a)
                subset(run_dir, cond_b, tmp_b)
                overall, _ = build_paired_vla_tables(tmp_a, tmp_b, labels=[cond_a, cond_b], n_resamples=2000, seed=0)
            row = overall.iloc[0].to_dict()
            row["model"] = label
            row["comparison"] = text
            pair_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    pair_df = pd.DataFrame(pair_rows)
    pair_df["p_holm"] = adjust_pvalues_holm(pair_df["perm_p_two_sided"].tolist())
    summary_df.to_csv(SHOW / "summary.csv", index=False, encoding="utf-8")
    pair_df.to_csv(SHOW / "paired_conditions.csv", index=False, encoding="utf-8")

    plot_dir = SHOW / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.6, 4.2), layout="constrained")
    x = range(len(MODELS))
    width = 0.2
    colors = ["#56B4E9", "#0072B2", "#D55E00", "#009E73"]
    for i, cond in enumerate(CONDITIONS):
        vals = []
        for _, label in MODELS:
            r = summary_df[(summary_df["model"] == label) & (summary_df["condition"] == cond)]
            vals.append(100 * float(r["success_rate"].iloc[0]) if not r.empty else 0.0)
        ax.bar([v + (i - 1.5) * width for v in x], vals, width=width, color=colors[i], label=cond)
    ax.set_xticks(list(x))
    ax.set_xticklabels([label for _, label in MODELS])
    ax.set_ylabel("Closed-loop success (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Compound perturbation strength sweep (Goal, n=12 per condition)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    plot_path = plot_dir / "compound_strength_overview.png"
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    display = summary_df.copy()
    display["success"] = [f"{a}/{b} ({100*c:.1f}%)" for a, b, c in zip(display["n_success"], display["n"], display["success_rate"])]
    table = display[["model", "condition", "success"]].to_html(index=False, border=0, escape=True)
    pair_display = pair_df.assign(
        diff=lambda d: d["mean_diff"].map(lambda v: f"{100*v:+.1f} pts"),
        ci=lambda d: [f"[{100*a:+.1f}, {100*b:+.1f}]" for a, b in zip(d["diff_ci95_low"], d["diff_ci95_high"])],
        raw_p=lambda d: d["perm_p_two_sided"].map(lambda v: f"{v:.3f}"),
        holm=lambda d: d["p_holm"].map(lambda v: f"{v:.3f}"),
    )[["model", "comparison", "diff", "ci", "raw_p", "holm"]]
    pair_table = pair_display.to_html(index=False, border=0, escape=True)
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VLA compound perturbation strength sweep</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1120px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.6}}
table{{border-collapse:collapse;width:100%;font-size:.84rem;margin:.6rem 0}}th,td{{border-bottom:1px solid #e4e7eb;padding:.36rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}</style>
</head><body><h1>VLA 复合扰动强度对照（Goal，n=12/条件）</h1>
<p><a href="../index.html">← 返回成果展示</a> · CSV：<a href="summary.csv">summary.csv</a> / <a href="paired_conditions.csv">paired_conditions.csv</a></p>
<div class="note">三档视觉+动作复合扰动（mild: blur2/shift8/brightness-0.08/delay2/action_noise0.05；medium: blur4/shift16/brightness-0.15/delay3/noise0.1；strong: blur6/shift24/brightness-0.25/delay4/noise0.15），以及传感器+语言组合（30% 遮挡 + wrist 黑屏 + 指令覆盖）。任务 0/4/7 × 4 初始状态，n=12/条件，action_steps=10；配对检验 family=12，Holm 校正。仍只有 3 个任务与有限参数档位。</div>
<img src="plots/compound_strength_overview.png" alt="Compound perturbation strength sweep">
{table}
{pair_table}
</body></html>"""
    (SHOW / "report.html").write_text(html_text, encoding="utf-8")
    print("wrote", SHOW / "report.html")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
