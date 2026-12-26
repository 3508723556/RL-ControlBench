"""Bundle a built wheel with a local, no-install preview and paired CPU experiment."""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs" / "showcase" / "cem_randomized"
FILES = (
    "LICENSE", "examples/custom_policy.py", "examples/quickstart.py",
    "configs/cem_randomized_starts.yaml", "models/cem_double_integrator.npz",
    "docs/user_feedback_template.md", "docs/trial_invitation.md",
)


def read_table(name: str) -> list[dict[str, str]]:
    with (REFERENCE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def preview(wheel: str) -> str:
    episodes = read_table("episodes.csv")
    summaries = {(int(r["delay_steps"]), r["policy"]): r for r in read_table("summary.csv")}
    starts: dict[int, str] = {}
    if len(episodes) != 1200 or len(summaries) != 12:
        raise ValueError("expected 100 paired starts, four delays and three controllers")
    panels = []
    choices = []
    for step in range(4):
        checked = " checked" if step == 1 else ""
        choices.append(
            f'<input type="radio" name="delay" id="d{step}"{checked}>'
            f'<label for="d{step}">{step * 50} ms</label>'
        )
        cards = []
        for policy in ("pid", "lqr", "cem"):
            row = summaries[step, policy]
            trials = sorted(
                (r for r in episodes if r["policy"] == policy and int(r["delay_steps"]) == step),
                key=lambda x: int(x["seed"]),
            )
            if [int(r["seed"]) for r in trials] != list(range(100)):
                raise ValueError("missing or repeated starting state")
            dots = []
            for r in trials:
                seed = int(r["seed"])
                if starts.setdefault(seed, r["initial_state"]) != r["initial_state"]:
                    raise ValueError("mismatched initial state")
                x, v = map(float, json.loads(r["initial_state"]))
                outcome = {"True": "通过", "False": "失败"}[r["success"]]
                title = f"种子 {seed} · {outcome} · 初始位置 {x:.3f} m · 初速度 {v:.3f} m/s"
                cls = "pass" if outcome == "通过" else "fail"
                dots.append(f'<i class="{cls}" title="{title}"></i>')
            count = sum(r["success"] == "True" for r in trials)
            if count / 100 != float(row["success_mean"]):
                raise ValueError("episode counts disagree with summary")
            cards.append(f"""
                <article><h3>{policy.upper()}</h3>
                <strong>{count}<small> / 100 通过</small></strong>
                <div class="dots" aria-hidden="true">{''.join(dots)}</div>
                <dl><dt>95% 置信区间</dt><dd>{float(row['success_ci95_low']):.1%} – {float(row['success_ci95_high']):.1%}</dd>
                <dt>平均 RMSE</dt><dd>{float(row['rmse_mean']):.4f} m</dd>
                <dt>平均控制能耗</dt><dd>{float(row['control_energy_mean']):.2f} N²·s</dd></dl></article>""")
        panels.append(f'<div class="panels p{step}">{"".join(cards)}</div>')
    template = Path(__file__).with_name("trial.html").read_text(encoding="utf-8")
    return (template.replace("{{choices}}", "".join(choices))
            .replace("{{panels}}", "".join(panels)).replace("{{wheel}}", html.escape(wheel)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not args.wheel.match("rl_controlbench-*-py3-none-any.whl"):
        parser.error("expected an RL-ControlBench wheel")
    page = preview(args.wheel.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.out, "x", compression=ZIP_DEFLATED) as archive:
        archive.writestr("START_HERE.html", page)
        archive.write(args.wheel, args.wheel.name)
        for topic in ("sensitivity", "boundary"):
            archive.write(ROOT / f"src/rl_controlbench/templates/{topic}.yaml", f"configs/{topic}.yaml")
            for path in sorted((REFERENCE.parent / topic).rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(REFERENCE.parent).as_posix())
        for path in FILES:
            archive.write(ROOT / path, path)
        for source, dest in [(REFERENCE, "reference"), (REFERENCE.parent / "pd_holdout", "holdout")]:
            for name in ("report.html", "summary.csv", "episodes.csv", "config.resolved.json"):
                archive.write(source / name, f"{dest}/{name}")
    print(args.out)


if __name__ == "__main__":
    main()
