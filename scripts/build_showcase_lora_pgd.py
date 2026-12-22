#!/usr/bin/env python3
"""Build the PGD-l_inf evaluation report for LoRA v3/v5 (Goal tasks 0/4/7, n=12)."""
from __future__ import annotations

import html
import json
import re
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from rl_controlbench.embodied.vla_stats import build_paired_vla_tables

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SHOW = ROOT / "docs" / "showcase" / "vla_lora_policy_defense"
EXPERIMENTS = SHOW / "experiments"
RUNS_SPEC = [
    ("baseline_base", "SmolVLA (base)", "baseline"),
    ("baseline_plus", "SmolVLA (Plus)", "baseline"),
    ("v3_plus", "SmolVLA (Plus)", "v3 LoRA"),
    ("v5_plus", "SmolVLA (Plus)", "v5 PGD-LoRA"),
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
        elif item.suffix.lower() in {".json", ".html", ".csv", ".txt", ".md", ".yaml", ".yml"}:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(sanitize(item.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def load_run(run_name: str, committed_name: str) -> tuple[Path, pd.DataFrame]:
    src = RUNS / run_name
    dest = EXPERIMENTS / committed_name
    if (src / "vla_episodes.csv").exists():
        copy_sanitized(src, dest)
    csv_path = dest / "vla_episodes.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"missing run {csv_path}")
    frame = pd.read_csv(csv_path)
    frame["success"] = frame["success"].astype(str).str.lower().isin(["true", "1", "1.0", "yes"]).astype(int)
    return dest, frame


def paired_vs_baseline(base_dir: Path, lora_dir: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="pgd_pair_") as tmp:
        root = Path(tmp)
        a, b = root / "baseline", root / "lora"
        a.mkdir()
        b.mkdir()
        for source, target in [(base_dir / "vla_episodes.csv", a), (lora_dir / "vla_episodes.csv", b)]:
            frame = pd.read_csv(source)
            sub = frame[frame["condition"] == "pgd_linf"].copy()
            sub["condition"] = "compare"
            sub.to_csv(target / "vla_episodes.csv", index=False)
        overall, _ = build_paired_vla_tables(a, b, labels=["baseline", "LoRA"], n_resamples=2000, seed=0)
    row = overall.iloc[0].to_dict()
    return {
        "baseline_success": float(row["success_a"]),
        "lora_success": float(row["success_b"]),
        "lora_minus_baseline": -float(row["mean_diff"]),
        "unit_ci95_low": -float(row["diff_ci95_high"]),
        "unit_ci95_high": -float(row["diff_ci95_low"]),
        "perm_p_two_sided": float(row["perm_p_two_sided"]),
    }


def main() -> None:
    rows = []
    paths = {}
    for suffix, model, method in RUNS_SPEC:
        run_dir, frame = load_run(f"lora_pgd_linf_{suffix}", f"pgd_linf_{suffix}")
        paths[suffix] = run_dir
        metas = [json.loads(str(value)) for value in frame["adaptive_patch"]] if "adaptive_patch" in frame else []
        meta = metas[0] if metas else {}
        def _mean(field: str):
            values = [float(m[field]) for m in metas if m.get(field) is not None]
            return sum(values) / len(values) if values else None
        rows.append({
            "model": model,
            "method": method,
            "run": suffix,
            "n": int(len(frame)),
            "n_success": int(frame["success"].sum()),
            "success_rate": float(frame["success"].mean()),
            "mean_action_shift_l2": _mean("action_shift_l2"),
            "mean_chunk_shift_l2": _mean("chunk_shift_l2"),
            "delta_max_pixels": meta.get("delta_max_pixels"),
            "epsilon": meta.get("epsilon"),
            "gradient_steps": meta.get("gradient_steps"),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(SHOW / "pgd_linf_summary.csv", index=False, encoding="utf-8")

    pair_rows = []
    base_plus = paths["baseline_plus"]
    for suffix, label in [("v3_plus", "v3 LoRA"), ("v5_plus", "v5 PGD-LoRA")]:
        row = paired_vs_baseline(base_plus, paths[suffix])
        row.update({"model": "SmolVLA (Plus)", "method": label})
        pair_rows.append(row)
    paired = pd.DataFrame(pair_rows)
    paired.to_csv(SHOW / "pgd_linf_paired.csv", index=False, encoding="utf-8")
    summary_rows = "".join(
        f"<tr><td>{html.escape(str(r['model']))}</td><td>{html.escape(str(r['method']))}</td>"
        f"<td>{int(r['n_success'])}/{int(r['n'])} ({100 * float(r['success_rate']):.1f}%)</td>"
        f"<td>{float(r['mean_action_shift_l2']):.3f}</td><td>{float(r['mean_chunk_shift_l2']):.3f}</td>"
        f"<td>{int(r['delta_max_pixels'])}/255</td></tr>"
        for _, r in summary.iterrows()
    )
    pair_html = "".join(
        f"<tr><td>{html.escape(str(r['method']))}</td>"
        f"<td>{int(round(float(r['baseline_success']) * 12))}/12 → {int(round(float(r['lora_success']) * 12))}/12</td>"
        f"<td>{100 * float(r['lora_minus_baseline']):+.1f} pts</td>"
        f"<td>[{100 * float(r['unit_ci95_low']):+.1f}, {100 * float(r['unit_ci95_high']):+.1f}]</td>"
        f"<td>{float(r['perm_p_two_sided']):.3f}</td></tr>"
        for _, r in paired.iterrows()
    )
    pair_text = "；".join(
        f"{r['method']} {int(round(float(r['baseline_success']) * 12))}/12→"
        f"{int(round(float(r['lora_success']) * 12))}/12（{100 * float(r['lora_minus_baseline']):+.1f} pts，"
        f"置换 p={float(r['perm_p_two_sided']):.3f}）"
        for _, r in paired.iterrows()
    )
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>PGD-l_inf LoRA evaluation</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.6}}
table{{border-collapse:collapse;width:100%;font-size:.84rem;margin:.8rem 0}}th,td{{border-bottom:1px solid #e4e7eb;padding:.4rem;text-align:center}}
th{{background:#f0f4f8}}.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813}}a{{color:#0072b2;text-decoration:none}}</style>
</head><body><h1>全图 l_inf PGD 攻击下的 LoRA 对比（Goal 0/4/7，n=12）</h1>
<p><a href="report.html">← LoRA v1–v5 总报告</a> · CSV：<a href="pgd_linf_summary.csv">汇总</a> / <a href="pgd_linf_paired.csv">配对</a></p>
<div class="note">攻击：<code>configs/vla_lora_pgd_linf.yaml</code>，全图随机起点 2 步 sign-PGD，ε=8/255、步长 2/255，通过冻结 SmolVLA 动作块最大化相对 clean 动作的误差；求得逐相机 int8 扰动后，在每个回合的每一帧上叠加（保持动力学，不做逐帧重优化）。这是有限预算的灰盒评估，不是认证鲁棒性；n=12 仅作试点。</div>
<h2>单模型结果</h2><table><tr><th>模型</th><th>方法</th><th>成功</th><th>首动作偏移 L2</th><th>动作块偏移 L2</th><th>最大像素扰动</th></tr>{summary_rows}</table>
<h2>Plus：相对 no-LoRA baseline 的配对（LoRA − baseline）</h2><table><tr><th>方法</th><th>baseline → LoRA</th><th>配对差</th><th>95% bootstrap CI</th><th>置换 p（未校正）</th></tr>{pair_html}</table>
<p>Plus 相对 baseline：{html.escape(pair_text)}。小样本 n=12 下均不能宣称显著优势；base 的 v5 在 clean 约束内选择了 step 0 恒等适配。复现：<code>python scripts/build_showcase_lora_pgd.py</code>。</p>
</body></html>"""
    (SHOW / "pgd_linf_report.html").write_text(html_text, encoding="utf-8")
    print("wrote", SHOW / "pgd_linf_report.html")
    print(summary[["model", "method", "n_success", "n", "mean_chunk_shift_l2"]].to_string(index=False))
    print(paired.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
