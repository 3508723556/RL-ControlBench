#!/usr/bin/env python3
"""Build the LoRA policy-weight defense showcase (Goal tasks 0/4/7, n=12/condition).

Variants:
- v1: same-task single-view LoRA pilot (historical negative result).
- v2: held-out training tasks + paired clean/corrupt loss + clean-constrained
  validation checkpoint selection.
- v3: v2 plus an exact clean-budget penalty and gradient clipping.
- v4: v3 plus two independent corrupted views per step with worst-case max
  aggregation (multi-perturbation training ablation).
- v5: v3 plus two-step end-to-end full-image l_inf PGD adversarial views
  generated through the frozen policy (adversarial LoRA training).
Only variants with a non-identity checkpoint (best_step > 0) and completed
closed-loop runs are included in paired tables; identity checkpoints are kept
in the training summary for transparency.
"""
from __future__ import annotations

import html
import json
import re
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from rl_controlbench.embodied.vla_stats import adjust_pvalues_holm, build_paired_vla_tables

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SHOW = ROOT / "docs" / "showcase" / "vla_lora_policy_defense"
EXPERIMENTS = SHOW / "experiments"
MODELS = [("base", "SmolVLA (base)"), ("plus", "SmolVLA (Plus)")]
EVAL_CONDITIONS = [
    "clean", "blur_r8", "action_delay_5",
    "compound_visual_action_strong", "compound_sensor_language",
]
VARIANTS = [
    {
        "id": "v5",
        "label": "v5 clean 预算 + 端到端 PGD 对抗训练",
        "suffix": "_v5",
        "eval": "lora_v5_eval_{key}",
        "grad": "lora_v5_grad_{key}",
        "summary": "v5 在 v3 配方基础上，每步对 clean 图像执行 2 步全图 l_inf sign-PGD（ε=8/255、步长 2/255），通过冻结策略最大化动作块相对 clean 参考的误差，再把生成的对抗视图与随机扰动视图、clean 视图一起训练 LoRA；clean 预算惩罚 500 与梯度裁剪 1.0 保持不变，用于检验真正端到端梯度对抗训练能否带来闭环收益。",
    },
    {
        "id": "v4",
        "label": "v4 clean 预算 + 双扰动最坏情况（max）",
        "suffix": "_v4",
        "eval": "lora_v4_eval_{key}",
        "grad": "lora_v4_grad_{key}",
        "summary": "v4 在 v3 基础上每步采样 2 个独立 corrupt 视图并取最坏（max）动作块 MSE，再加 clean 项与 clean 预算惩罚（500）、梯度裁剪 1.0；训练任务、rank=4、100 步与验证协议同 v3，用于检验多扰动最坏情况训练是否优于单视图。",
    },
    {
        "id": "v3",
        "label": "v3 留出任务 + clean 预算惩罚 + 梯度裁剪",
        "suffix": "_v3",
        "eval": "lora_v3_eval_{key}",
        "grad": "lora_v3_grad_{key}",
        "summary": "v3 在 v2 基础上加入 exact clean-budget penalty 500·max(0, clean MSE − limit) 与梯度裁剪 1.0；训练任务仍为 Goal 1/2/3/5/6/8/9，评测 0/4/7 留出，100 步、每 10 步验证并只在 clean 约束内选最优。",
    },
    {
        "id": "v2",
        "label": "v2 留出任务 + 配对双视图 + clean 约束",
        "suffix": "_v2",
        "eval": "lora_v2_eval_{key}",
        "grad": "lora_v2_grad_{key}",
        "summary": "v2 在 Goal 1/2/3/5/6/8/9 上训练（评测 0/4/7 完全留出），156 帧训练 + 12 帧留出验证；每步同时计算同一批样本的 clean 与 corrupt 动作块 MSE（clean_weight=2、corrupt_weight=1），无 clean 预算惩罚；160 步、rank=4、lr=8e-5，保存满足 clean 阈值的最低 corrupt MSE 检查点。base 在阈值内没有非零检查点（best_step=0，恒等适配），因此 v2 只对 Plus 做闭环评估。",
    },
    {
        "id": "v1",
        "label": "v1 同任务单视图试点（历史阴性）",
        "suffix": "",
        "eval": "lora_eval_{key}",
        "grad": "lora_grad_{key}",
        "summary": "v1 在评测任务 0/4/7 上训练，批次按 85% corrupt / 15% clean 混合，验证帧也参与训练，rank=8、alpha=16、200 步、lr=2e-4；尽管验证 corrupt MSE 下降，clean MSE 明显恶化（base 7e-5→4.1e-3、Plus 1.1e-4→7.2e-3），闭环 clean 未稳定保持。该试点保留为阴性对照。",
    },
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


def resolve_run(folder: str, committed: Path) -> Path | None:
    source = RUNS / folder
    if (source / "vla_episodes.csv").exists():
        copy_sanitized(source, committed)
    if not (committed / "vla_episodes.csv").exists():
        return None
    return committed


def load_training_rows() -> tuple[pd.DataFrame, dict[tuple[str, str], dict]]:
    rows, payloads = [], {}
    for variant in VARIANTS:
        for key, label in MODELS:
            path = ROOT / "models" / f"vla_lora_smolvla_{key}{variant['suffix']}.pt"
            if not path.exists():
                continue
            import torch
            payload = torch.load(path, map_location="cpu", weights_only=False)
            payloads[(variant["id"], key)] = payload
            rows.append({
                "variant": variant["id"],
                "model": label,
                "lora_rank": payload.get("lora_rank"),
                "lora_alpha": payload.get("lora_alpha"),
                "selected_modules": len(payload.get("selected_modules", [])),
                "lora_parameter_count": payload.get("lora_parameter_count"),
                "steps": payload.get("steps"),
                "best_step": payload.get("best_step"),
                "train_frames": payload.get("train_frames", payload.get("total_frames")),
                "total_frames": payload.get("total_frames", payload.get("train_frames")),
                "val_samples": payload.get("val_samples"),
                "task_ids": ",".join(str(x) for x in payload.get("task_ids", [])),
                "clean_weight": payload.get("clean_weight"),
                "corrupt_weight": payload.get("corrupt_weight"),
                "clean_penalty_weight": payload.get("clean_penalty_weight"),
                "corrupt_views": payload.get("corrupt_views", 1),
                "corruption_aggregation": payload.get("corruption_aggregation", "mean"),
                "adversarial_steps": payload.get("adversarial_steps", 0),
                "adversarial_epsilon": payload.get("adversarial_epsilon", 0.0),
                "adversarial_lr": payload.get("adversarial_lr", 0.0),
                "val_corrupt_mse_before": payload.get("val_action_mse_corrupt_before"),
                "val_corrupt_mse_after": payload.get("val_action_mse_corrupt_after"),
                "val_clean_mse_before": payload.get("val_action_mse_clean_before"),
                "val_clean_mse_after": payload.get("val_action_mse_clean_after"),
                "clean_mse_limit": payload.get("clean_mse_limit"),
                "seconds": payload.get("seconds"),
            })
    return pd.DataFrame(rows), payloads


def _pair_condition(
    baseline_episodes: Path, adapted_episodes: Path, condition: str, label: str,
) -> dict:
    with tempfile.TemporaryDirectory(prefix="lora_pair_") as tmp:
        tmp_root = Path(tmp)
        base_dir, lora_dir = tmp_root / "base", tmp_root / "lora"
        base_dir.mkdir(parents=True, exist_ok=True)
        lora_dir.mkdir(parents=True, exist_ok=True)
        for source, target in [(baseline_episodes, base_dir), (adapted_episodes, lora_dir)]:
            frame = pd.read_csv(source)
            sub = frame[frame["condition"] == condition].copy()
            sub["condition"] = "compare"
            sub.to_csv(target / "vla_episodes.csv", index=False)
        overall, _ = build_paired_vla_tables(
            base_dir, lora_dir, labels=["baseline", "LoRA"], n_resamples=2000, seed=0
        )
    row = overall.iloc[0].to_dict()
    row.update({"model": label, "condition": condition, "kind": "eval"})
    return row


def main() -> None:
    if EXPERIMENTS.exists():
        shutil.rmtree(EXPERIMENTS)
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    training, payloads = load_training_rows()

    baseline_eval = {
        "base": ROOT / "docs" / "showcase" / "vla_operational_audit" / "experiments" / "base" / "vla_episodes.csv",
        "plus": ROOT / "docs" / "showcase" / "vla_operational_audit" / "experiments" / "plus" / "vla_episodes.csv",
    }
    baseline_grad = {
        "base": ROOT / "docs" / "showcase" / "vla_gradient_policy_defense" / "experiments" / "gradient_patch_base" / "vla_episodes.csv",
        "plus": ROOT / "docs" / "showcase" / "vla_gradient_policy_defense" / "experiments" / "gradient_patch_plus" / "vla_episodes.csv",
    }

    pair_rows: list[dict] = []
    evaluated: set[tuple[str, str]] = set()
    for variant in VARIANTS:
        variant_rows: list[dict] = []
        for key, label in MODELS:
            payload = payloads.get((variant["id"], key))
            if payload is None:
                continue
            if "best_step" in payload and int(payload["best_step"]) <= 0:
                continue
            eval_dir = resolve_run(variant["eval"].format(key=key), EXPERIMENTS / f"{variant['id']}_eval_{key}")
            grad_dir = resolve_run(variant["grad"].format(key=key), EXPERIMENTS / f"{variant['id']}_grad_{key}")
            if eval_dir is None or grad_dir is None:
                continue
            evaluated.add((variant["id"], key))
            for condition in EVAL_CONDITIONS:
                row = _pair_condition(
                    baseline_eval[key], eval_dir / "vla_episodes.csv", condition, label
                )
                row.update({"variant": variant["id"], "variant_label": variant["label"]})
                variant_rows.append(row)
            with tempfile.TemporaryDirectory(prefix="lora_grad_pair_") as tmp:
                tmp_root = Path(tmp)
                base_dir, lora_dir = tmp_root / "base", tmp_root / "lora"
                base_dir.mkdir(parents=True, exist_ok=True)
                lora_dir.mkdir(parents=True, exist_ok=True)
                for source, target in [
                    (baseline_grad[key], base_dir),
                    (grad_dir / "vla_episodes.csv", lora_dir),
                ]:
                    frame = pd.read_csv(source)
                    sub = frame[frame["condition"] == "gradient_patch"].copy()
                    sub["condition"] = "compare"
                    sub.to_csv(target / "vla_episodes.csv", index=False)
                overall, _ = build_paired_vla_tables(
                    base_dir, lora_dir, labels=["baseline", "LoRA"], n_resamples=2000, seed=0
                )
            row = overall.iloc[0].to_dict()
            row.update({
                "variant": variant["id"], "variant_label": variant["label"],
                "model": label, "condition": "gradient_patch_adaptive", "kind": "gradient",
            })
            variant_rows.append(row)
        if variant_rows:
            holm = adjust_pvalues_holm([row["perm_p_two_sided"] for row in variant_rows])
            for row, adjusted in zip(variant_rows, holm):
                row["p_holm"] = adjusted
                row["n_holm_tests"] = len(variant_rows)
            pair_rows.extend(variant_rows)

    pairs = pd.DataFrame(pair_rows)
    if not pairs.empty:
        pairs.to_csv(SHOW / "paired_summary.csv", index=False, encoding="utf-8")
    training["evaluated"] = [
        (row.variant, "base" if "base" in row.model.lower() else "plus") in evaluated
        for row in training.itertuples(index=False)
    ]
    training.to_csv(SHOW / "training_summary.csv", index=False, encoding="utf-8")
    plot_path = _plot_overview(pairs, evaluated)
    _write_report(training, pairs, payloads, evaluated, plot_path)
    print("wrote", SHOW / "report.html")
    if not pairs.empty:
        print("evaluated variants:", sorted({row["variant"] for row in pair_rows}))
        print(pairs[["variant", "model", "condition", "success_a", "success_b", "mean_diff", "perm_p_two_sided", "p_holm"]].round(4).to_string(index=False))


def _fmt(rate: float, n: int = 12) -> str:
    return f"{100 * float(rate):.1f}% ({int(round(float(rate) * n))}/{n})"


def _plot_overview(pairs: pd.DataFrame, evaluated: set[tuple[str, str]]) -> Path | None:
    if pairs.empty:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    primary = next((v["id"] for v in VARIANTS if any(vid == v["id"] for vid, _ in evaluated)), None)
    if primary is None:
        return None
    sub = pairs[pairs["variant"] == primary]
    models = [label for key, label in MODELS if (primary, key) in evaluated]
    order = EVAL_CONDITIONS + ["gradient_patch_adaptive"]
    short = ["clean", "blur_r8", "delay5", "strong\ncompound", "sensor+\nlanguage", "gradient\npatch"]
    fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 4.2), squeeze=False)
    x = np.arange(len(order))
    width = 0.38
    for ax, model in zip(axes[0], models):
        frame = sub[sub["model"] == model].set_index("condition")
        base_vals = [100 * float(frame.loc[c, "success_a"]) if c in frame.index else np.nan for c in order]
        lora_vals = [100 * float(frame.loc[c, "success_b"]) if c in frame.index else np.nan for c in order]
        ax.bar(x - width / 2, base_vals, width, label="baseline (no LoRA)", color="#0072B2")
        ax.bar(x + width / 2, lora_vals, width, label=f"LoRA {primary}", color="#D55E00")
        for xi, val in zip(x - width / 2, base_vals):
            if not np.isnan(val):
                ax.text(xi, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=7)
        for xi, val in zip(x + width / 2, lora_vals):
            if not np.isnan(val):
                ax.text(xi, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=8)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Success rate (%)")
        ax.set_title(f"{model} · {primary} (n=12/condition)")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Policy-weight LoRA adaptation on held-out LIBERO Goal tasks 0/4/7", fontsize=11)
    fig.tight_layout()
    out = SHOW / "plots" / "lora_success_overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _write_report(
    training: pd.DataFrame,
    pairs: pd.DataFrame,
    payloads: dict[tuple[str, str], dict],
    evaluated: set[tuple[str, str]],
    plot_path: Path | None = None,
) -> None:
    table_sections = []
    headline_parts = []
    for variant in VARIANTS:
        sub = pairs[pairs["variant"] == variant["id"]] if not pairs.empty else pd.DataFrame()
        if sub.empty:
            note = ""
            if variant["id"] == "v2" and ("v2", "base") in payloads:
                note = "base 检查点在 clean 约束内没有非零改进（best_step=0），未做闭环评估。"
            table_sections.append(
                f"<h2>{html.escape(variant['label'])}</h2><p>{html.escape(variant['summary'])}</p>"
                f"<p class=\"muted\">无可用非恒等闭环结果。{html.escape(note)}</p>"
            )
            continue
        rows_html = []
        for _, r in sub.iterrows():
            rows_html.append(
                "<tr>"
                f"<td>{html.escape(str(r['model']))}</td><td>{html.escape(str(r['condition']))}</td>"
                f"<td>{_fmt(r['success_a'])}</td><td>{_fmt(r['success_b'])}</td>"
                f"<td>{100 * float(r['mean_diff']):+.1f} pts</td>"
                f"<td>[{100 * float(r['diff_ci95_low']):+.1f}, {100 * float(r['diff_ci95_high']):+.1f}]</td>"
                f"<td>{float(r['perm_p_two_sided']):.3f}</td><td>{float(r['p_holm']):.3f}</td>"
                "</tr>"
            )
        sig = int((sub["p_holm"] < 0.05).sum())
        n_tests = int(sub["n_holm_tests"].iloc[0])
        clean = sub[sub["condition"] == "clean"].set_index("model")
        grad = sub[sub["condition"] == "gradient_patch_adaptive"].set_index("model")
        parts = []
        for label in clean.index:
            parts.append(
                f"{label} clean {_fmt(clean.loc[label, 'success_a'])} → {_fmt(clean.loc[label, 'success_b'])}"
            )
        for label in grad.index:
            parts.append(
                f"{label} 自适应梯度补丁 {_fmt(grad.loc[label, 'success_a'])} → {_fmt(grad.loc[label, 'success_b'])}"
            )
        summary_line = (
            f"{n_tests} 组配对经 Holm 校正后显著 {sig}/{n_tests}（配对差为 baseline − LoRA，负值表示 LoRA 成功率更高）；"
            + "；".join(parts) + "。"
        )
        headline_parts.append(f"<b>{html.escape(variant['id'].upper())}</b>：{html.escape(summary_line)}")
        extra = ""
        if variant["id"] == "v2" and ("v2", "base") in payloads:
            extra = " v2 的 base 检查点在 clean 约束内没有非零改进（best_step=0），因此只评估了 Plus。"
        table_sections.append(
            f"<h2>{html.escape(variant['label'])}</h2><p>{html.escape(variant['summary'])}</p>"
            f"<p><b>结果：</b>{html.escape(summary_line)}{html.escape(extra)}</p>"
            '<div style="overflow-x:auto"><table>'
            "<tr><th>模型</th><th>条件</th><th>baseline 成功</th><th>LoRA 成功</th>"
            "<th>配对差 baseline−LoRA</th><th>95% CI (pts)</th><th>置换 p</th>"
            f"<th>Holm p（{n_tests} 组内）</th></tr>{''.join(rows_html)}</table></div>"
        )
    training_rows = []
    for _, r in training.iterrows():
        status = "已闭环评估" if bool(r["evaluated"]) else (
            "恒等（best_step=0）" if pd.notna(r.get("best_step")) and int(r["best_step"]) == 0 else "未评估"
        )
        training_rows.append(
            "<tr>"
            f"<td>{html.escape(str(r['variant']))}</td><td>{html.escape(str(r['model']))}</td>"
            f"<td>{html.escape(str(r['task_ids']))}</td>"
            f"<td>{int(r['selected_modules'])} / {int(r['lora_parameter_count']):,}</td>"
            f"<td>{int(r['steps'])} / {int(r['best_step']) if pd.notna(r['best_step']) else '—'}</td>"
            f"<td>{float(r['val_corrupt_mse_before']):.4f} → {float(r['val_corrupt_mse_after']):.4f}</td>"
            f"<td>{float(r['val_clean_mse_before']):.5f} → {float(r['val_clean_mse_after']):.5f}</td>"
            f"<td>{status}</td></tr>"
        )
    plot_html = (
        '<p><img src="' + plot_path.relative_to(SHOW).as_posix()
        + '" alt="LoRA adaptation success rates by condition" style="max-width:100%;height:auto"></p>'
        if plot_path is not None and plot_path.exists() else ""
    )
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VLA LoRA policy-weight defense showcase</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1260px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.6}}
table{{border-collapse:collapse;width:100%;font-size:.8rem;margin:.6rem 0}}th,td{{border-bottom:1px solid #e4e7eb;padding:.35rem;text-align:center}}
th{{background:#f0f4f8}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}
.muted{{color:#616e7c}}a{{color:#0072b2;text-decoration:none}}a:hover{{text-decoration:underline}}</style>
</head><body><h1>策略权重级 LoRA 防御：冻结 SmolVLA + 动作专家低秩适配</h1>
<p><a href="../index.html">← 展示总览</a> · CSV：<a href="paired_summary.csv">配对汇总</a> / <a href="training_summary.csv">训练摘要</a></p>
<div class="note">本页记录四轮策略权重级 LoRA 试点：冻结 SmolVLA 全部基座参数，在 action expert 最后 4 层与动作投影层插入 LoRA（v1 rank=8/alpha=16、33 个模块/475,776 参数；v2–v4 rank=4/alpha=8、33 个模块/237,888 参数）。闭环协议统一为 LIBERO Goal 任务 0/4/7 × 4 初始状态（n=12/条件），对照同一任务/初始状态/seed 的无防御 baseline；自适应梯度补丁是针对各自适配后策略重新优化的 24px sign-PGD（seed 1000）。所有 Holm 校正都在各自 variant 的配对数内进行；n=12 属小样本试点，不能把非显著结果当作“无效”或把点估计当作定论。v1.10.0 进一步在 Goal 全 10 任务（n=40）与 3 个训练 seed 上复核，详见 <a href="../vla_lora_tasks10/report.html">vla_lora_tasks10</a>：3 任务上的 +1 回合点估计没有在 10 任务上稳定复现。</div>
<p><b>核心结果：</b>{'<br>'.join(headline_parts)}</p>
<p><b>解读：</b>v1 的 clean 崩溃说明缺少 clean 约束的权重更新会破坏标称行为；v2/v3 引入留出任务、双视图与 clean 约束后，两模型的 clean 都保持 12/12。v2 Plus 在 blur_r8（9/12→10/12）和强复合扰动（6/12→7/12）上各 +1 回合；v3 Plus 在 blur_r8（9/12→10/12）和 5 步延迟（8/12→9/12）上各 +1 回合，v3 base 在自适应梯度补丁上由 5/12 到 6/12。v4 双扰动最坏情况训练中，Plus blur_r8 9/12→10/12、自适应梯度 10/12→11/12，base 自适应梯度 5/12→6/12，但 delay 由 8/12 降到 7/12。v5 端到端两步 PGD 对抗训练中，base 在 clean 约束内退回 step 0 恒等适配；Plus clean 12/12、blur 10/12、delay 8/12、strong 5/12、自适应梯度 7/12（相对 baseline −3 回合），在匹配的 PGD-linf 攻击下为 9/12 与 baseline 9/12 持平。以上都是 n=12 下的单回合点估计，Holm 校正后全部不显著；v1.10.0 的全 10 任务与 3 种子复核表明这些 +1 变化不能稳定复现，不能宣称策略权重级 LoRA 已带来可靠净收益。</p>
{plot_html}
{''.join(table_sections)}
<h2>训练与检查点摘要</h2>
<div style="overflow-x:auto"><table>
<tr><th>variant</th><th>模型</th><th>训练任务</th><th>LoRA 模块 / 参数</th><th>steps / best_step</th><th>验证扰动动作 MSE</th><th>验证 clean 动作 MSE</th><th>状态</th></tr>
{''.join(training_rows)}
</table></div>
<p>说明：v2–v4 的训练任务为 Goal 1/2/3/5/6/8/9，评测任务 0/4/7 完全留出；验证帧从训练帧中留出，不参与优化。v2 无 clean 预算惩罚；v3 使用 <code>500·max(0, clean MSE − limit)</code> 与梯度裁剪；v4 在 v3 上每步采样 2 个独立 corrupt 视图并取最坏（max）；v5 在 v3 上加入 2 步全图 l_inf PGD 对抗视图（ε=8/255、步长 2/255）。v2/v5 base 在 clean 阈值内没有非零检查点，保存的是 step 0 恒等适配。另见 <a href="pgd_linf_report.html">PGD-linf 评估</a>。v1 的验证帧参与了训练，其 clean MSE 显著恶化，仅作为阴性对照保留。自适应梯度基线来自 seed 1000 的无防御梯度攻击（base 9 候选 / Plus 7 候选），LoRA 梯度补丁在相同配置下针对适配后策略重新优化。复现：<code>python scripts/build_showcase_lora_defense.py</code>。</p>
</body></html>"""
    (SHOW / "report.html").write_text(html_text, encoding="utf-8")


if __name__ == "__main__":
    main()
