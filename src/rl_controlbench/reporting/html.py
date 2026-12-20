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
"""


def write_html_report(run_dir: Path, config, summary: pd.DataFrame, manifest: dict,
                      plot_paths: dict[str, str]) -> str:
    run_path = Path(run_dir)
    nominal = nominal_summary(summary, config)
    display = nominal.copy()
    if "Success" in display:
        display["Success"] = display["Success"].map(
            lambda v: "-" if pd.isna(v) else f"{100.0 * float(v):.0f}%"
        )
    table_html = display.to_html(index=False, border=0, float_format=lambda v: f"{v:.4g}")
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>{html.escape(config.name)} - RL-ControlBench Report</title>",
        f"<style>{_STYLE}</style></head><body>",
        f"<h1>RL-ControlBench Evaluation Report</h1>",
        f"<p class='meta'>Experiment: <strong>{html.escape(config.name)}</strong> | "
        f"version {html.escape(str(manifest.get('rl_controlbench_version', '')))} | "
        f"{html.escape(str(manifest.get('created_utc', '')))} | "
        f"{manifest.get('n_episodes', 0)} episodes</p>",
        f"<p>{html.escape(config.description or 'Reproducible robustness evaluation of control policies.')}</p>",
        "<div class='note'>Metrics are aggregated across seeds with Student-t 95% confidence intervals. "
        "RMSE excludes t=0; settling time is conditional on reaching the tolerance dwell condition. "
        "Full per-episode data are in report.xlsx and episodes.csv.</div>",
        "<h2>Baseline comparison</h2>", table_html, "<h2>Figures</h2>",
    ]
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
