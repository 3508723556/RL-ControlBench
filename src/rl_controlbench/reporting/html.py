"""Self-contained HTML report with embedded figures and the summary table."""
from __future__ import annotations

import base64
import html
from pathlib import Path

import pandas as pd

from .tables import nominal_summary

_STYLE = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:2rem auto;max-width:1100px;
color:#1f2933;line-height:1.55;padding:0 1rem}
h1{font-size:2rem;margin-bottom:.2rem}h2{margin-top:2.2rem;border-bottom:1px solid #d9e2ec;padding-bottom:.3rem}
.meta{color:#52606d;font-size:.9rem}table{border-collapse:collapse;width:100%;margin:1rem 0;font-size:.9rem}
th,td{border-bottom:1px solid #e4e7eb;padding:.5rem .6rem;text-align:center}
th{background:#f0f4f8}figure{margin:1.5rem 0}figure img{max-width:100%;border:1px solid #e4e7eb}
figcaption{color:#52606d;font-size:.85rem;margin-top:.4rem}.note{background:#f7f9fb;padding:.8rem 1rem;
border-left:4px solid #0072b2}
.scroll{overflow-x:auto}summary{cursor:pointer;color:#075985;font-weight:600}
tbody tr:nth-child(even){background:#f8fafc}tbody tr:hover{background:#e0f2fe}
details .scroll{max-height:32rem}th{position:sticky;top:0}
"""


def _sampling_details(summary: pd.DataFrame) -> tuple[str, str]:
    if "sampling" not in summary:
        return ("Legacy summary. Intervals and metrics follow the original run. "
                "Rerun the experiment to apply the current statistical methods.", "")
    fixed = int(summary["sampling"].eq("fixed").sum())
    note = (
        f"Control metrics v2 · {len(summary) - fixed} randomized groups and {fixed} fixed groups. "
        "Randomized trials use Wilson 95% intervals for rates and Student-t intervals for "
        "continuous means with at least two valid observations. Fixed replays describe one scenario "
        "and have no confidence interval. RMSE excludes the initial state. "
        "Settling time averages only settled episodes."
    )
    table = summary[["env", "policy", "condition", "sampling", "n", "n_effective"]].copy()
    table.columns = ["Environment", "Policy", "Condition", "Sampling", "Runs", "Effective n"]
    table["Success"] = summary["success_mean"].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
    table["95% CI"] = [
        f"{low:.1%} – {high:.1%}" if pd.notna(low) and pd.notna(high) else "—"
        for low, high in zip(summary["success_ci95_low"], summary["success_ci95_high"])
    ]
    table["RMSE"] = summary["rmse_mean"]
    expanded = " open" if len(table) <= 12 else ""
    details = (
        f"<details{expanded}><summary>Success by condition ({len(table)} groups)</summary>"
        "<div class='scroll'>" + table.to_html(index=False, border=0, na_rep="—",
                                               float_format=lambda v: f"{v:.4g}")
        + "</div></details>"
    )
    return note, details


def write_html_report(run_dir: Path, config, summary: pd.DataFrame, manifest: dict,
                      plot_paths: dict[str, str]) -> str:
    run_path = Path(run_dir)
    nominal = nominal_summary(summary, config)
    note, details = _sampling_details(summary)
    display = nominal.copy()
    if "Success" in display:
        display["Success"] = display["Success"].map(
            lambda v: "-" if pd.isna(v) else f"{100.0 * float(v):.0f}%"
        )
    table_html = display.to_html(index=False, border=0, float_format=lambda v: f"{v:.4g}")
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{html.escape(config.name)} - RL-ControlBench Report</title>",
        f"<style>{_STYLE}</style></head><body>",
        f"<h1>RL-ControlBench Evaluation Report</h1>",
        f"<p class='meta'>Experiment: <strong>{html.escape(config.name)}</strong> | "
        f"version {html.escape(str(manifest.get('rl_controlbench_version', '')))} | "
        f"{html.escape(str(manifest.get('created_utc', '')))} | "
        f"{manifest.get('n_episodes', 0)} episodes</p>",
        f"<p>{html.escape(config.description or 'Reproducible robustness evaluation of control policies.')}</p>",
        f"<div class='note'>{note}</div>",
    ]
    if "boundary_html" in manifest.get("outputs", {}):
        parts.append("<p><a href='boundary.html'>Explore failure boundaries · 查看失效边界与整定结果</a></p>")
    if "sensitivity_html" in manifest.get("outputs", {}):
        parts.append("<p><a href='sensitivity.html'>Explore the sensitivity heatmap · 查看鲁棒性热力图</a></p>")
    heading = "First grid condition" if any(f.mode == "grid" for f in config.sweep_factors) else "Baseline comparison"
    parts.extend([f"<h2>{heading}</h2>", f"<div class='scroll'>{table_html}</div>", details])
    if plot_paths:
        parts.append("<h2>Figures</h2>")
    for name in sorted(plot_paths):
        rel = str(plot_paths[name])
        file_path = run_path / rel
        if not file_path.exists():
            continue
        if rel.endswith(".png"):
            encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
            parts.append(
                f"<figure><img src='data:image/png;base64,{encoded}' alt='{html.escape(name)}'>"
                f"<figcaption>{html.escape(name)}</figcaption></figure>"
            )
        elif rel.endswith(".html"):
            parts.append(
                f"<p><a href='{html.escape(rel)}'>Open interactive view: {html.escape(name)}</a></p>"
            )
    parts.append("</body></html>")
    (run_path / "report.html").write_text("\n".join(parts), encoding="utf-8")
    return "report.html"
