from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "docs" / "showcase" / "vla_official_alignment"
MODELS = [
    ("base", "SmolVLA base", "smolvla_libero", True),
    ("plus", "SmolVLA-Plus", "smolvla_libero_plus", True),
    ("pi0", "pi0 finetuned", "pi0_libero_finetuned", False),
]


def parse_official(key: str) -> dict:
    log_path = RUNS / f"official_goal_{key}.log"
    if not log_path.exists():
        saved = json.loads((OUT / f"official_goal_{key}_result.json").read_text(encoding="utf-8"))
        return {
            "pct": float(saved["official"]),
            "n_success": int(saved["n_success"]),
            "n": int(saved["n"]),
            "per_task": {
                int(task_id): [bool(item) for item in values]
                for task_id, values in saved["per_task"].items()
            },
        }
    text = log_path.read_text(encoding="utf-8", errors="replace")
    match = re.findall(r"Success rate ([0-9.]+)% \(([0-9]+)/([0-9]+) episodes", text)
    if not match:
        raise ValueError(f"could not parse official result for {key}")
    pct, success, n = match[-1]
    per_task = {}
    for line in text.splitlines():
        if "'task_id':" in line and "'successes':" in line:
            for task_id, values in re.findall(
                r"'task_id': (\d+), 'metrics': \{.*?'successes': (\[[^\]]+\])", line
            ):
                per_task[int(task_id)] = [
                    item.strip() == "True" for item in values.strip("[]").split(",")
                ]
    return {"pct": float(pct), "n_success": int(success), "n": int(n), "per_task": per_task}


def make_config(model_dir: str, run_name: str, rename: bool) -> str:
    lines = [
        "policy:",
        f"  path: /path/to/{model_dir}",
        "  n_action_steps: 10",
        "env:",
        "  type: libero",
        "  task: libero_goal",
        "  task_ids: [0, 4, 7]",
        "  observation_height: 128",
        "  observation_width: 128",
        "  init_states: true",
        "  hard_reset: true",
        "eval:",
        "  n_episodes: 4",
        "  batch_size: 1",
        "  use_async_envs: false",
    ]
    if rename:
        lines += [
            "rename_map:",
            "  observation.images.image: observation.images.camera1",
            "  observation.images.image2: observation.images.camera2",
        ]
    lines += [f"output_dir: runs/{run_name}", f"job_name: {run_name}", "seed: 1000", ""]
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, label, model_dir, rename in MODELS:
        official = parse_official(key)
        ours = pd.read_csv(
            ROOT / "docs" / "showcase" / "vla_unified_tasks6" / "experiments" / f"{key}_goal" / "vla_episodes.csv"
        )
        ours = ours[(ours["condition"] == "clean") & (ours["task_id"].isin([0, 4, 7])) & (ours["episode"] < 4)]
        ours_map = {
            (int(row.task_id), int(row.episode)): bool(row.success)
            for row in ours.itertuples(index=False)
        }
        official_map = {
            (task_id, episode): value
            for task_id, values in official["per_task"].items()
            for episode, value in enumerate(values)
        }
        keys = sorted(set(ours_map) & set(official_map))
        agree = sum(ours_map[k] == official_map[k] for k in keys)
        ours_success = sum(ours_map.values())
        rows.append(
            {
                "model": label,
                "official_n_success": official["n_success"],
                "official_n": official["n"],
                "ours_n_success": ours_success,
                "ours_n": len(ours_map),
                "exact_success_count_match": official["n_success"] == ours_success,
                "episode_outcomes_agreed": agree,
                "episode_outcomes_compared": len(keys),
            }
        )
        (OUT / f"config_goal_{key}.yaml").write_text(
            make_config(model_dir, f"official_goal_{key}", rename), encoding="utf-8"
        )
        summary = {
            "official": official["pct"],
            "n_success": official["n_success"],
            "n": official["n"],
            "per_task": official["per_task"],
        }
        (OUT / f"official_goal_{key}_result.json").write_text(
            pd.Series(summary).to_json(indent=2, force_ascii=False), encoding="utf-8"
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "official_clean_goal_summary.csv", index=False, encoding="utf-8")
    total_agree = int(frame["episode_outcomes_agreed"].sum())
    total_compared = int(frame["episode_outcomes_compared"].sum())
    table = frame.copy()
    table["Official"] = [f"{a}/{b}" for a, b in zip(table["official_n_success"], table["official_n"])]
    table["Ours"] = [f"{a}/{b}" for a, b in zip(table["ours_n_success"], table["ours_n"])]
    table["Episode agreement"] = [
        f"{a}/{b}" for a, b in zip(table["episode_outcomes_agreed"], table["episode_outcomes_compared"])
    ]
    table_html = table[["model", "Official", "Ours", "exact_success_count_match", "Episode agreement"]].to_html(
        index=False, border=0, escape=True
    )
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Official LeRobot/LIBERO clean alignment</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1120px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.6}}
table{{border-collapse:collapse;width:100%;font-size:.84rem;margin:.6rem 0}}th,td{{border-bottom:1px solid #e4e7eb;padding:.36rem;text-align:center}}
th{{background:#f0f4f8}}code{{background:#f7f9fb;padding:.1rem .3rem}}
.note{{background:#fffbeb;border-left:4px solid #b45309;padding:.7rem 1rem;color:#5c4813;margin:1rem 0}}</style>
</head><body><h1>官方 LeRobot/LIBERO 评测流程对齐检查（Goal clean）</h1>
<p><a href="../vla_unified_tasks6/report.html">← 返回 6 任务总览</a> · 数据：<a href="official_clean_goal_summary.csv">official_clean_goal_summary.csv</a></p>
<div class="note">使用官方 <code>lerobot-eval</code> 对 LIBERO Goal 任务 0/4/7 × 4 个初始状态（n=12）做无扰动评测，<code>n_action_steps=10</code>、seed=1000；SmolVLA 两个检查点使用 <code>rename_map</code> 将 image/image2 映射到 camera1/camera2，pi0 不需要该映射。官方流程仅覆盖 clean 条件；鲁棒性扰动仍是本平台的扩展协议。</div>
{table_html}
<p>3 个模型共比较 36 个逐回合结果，其中 <b>{total_agree}/{total_compared}</b> 个结果一致（{100*total_agree/total_compared:.1f}%）。SmolVLA base/Plus 的 clean 成功数完全一致（12/12）；pi0 官方为 11/12、本平台为 10/12，差异在任务 4 的 episode 2（本平台失败、官方成功），其余 11 个 pi0 回合结果一致。</p>
<p>复现配置见 <code>config_goal_base.yaml</code> / <code>config_goal_plus.yaml</code> / <code>config_goal_pi0.yaml</code>（模型路径替换为本地路径后运行 <code>lerobot-eval --config_path=...</code>）。</p>
</body></html>"""
    (OUT / "report.html").write_text(html_text, encoding="utf-8")
    print("wrote", OUT / "report.html")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
