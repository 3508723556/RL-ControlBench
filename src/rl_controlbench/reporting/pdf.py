"""PDF report assembled with Matplotlib PdfPages (no LaTeX toolchain required)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from .tables import format_cell, nominal_summary


def write_pdf_report(run_dir: Path, config, summary: pd.DataFrame, manifest: dict,
                     plot_paths: dict[str, str]) -> str:
    run_path = Path(run_dir)
    path = run_path / "report.pdf"
    nominal = nominal_summary(summary, config)
    columns = ["Environment", "Policy", "Condition", "Success", "RMSE", "Settling (s)", "Energy"]
    max_rows = 14
    display = nominal.head(max_rows)
    cell_text = []
    for _, row in display.iterrows():
        success = row["Success"]
        cell_text.append([
            str(row["Environment"]), str(row["Policy"]), str(row["Condition"]),
            "N/A" if pd.isna(success) else f"{100.0 * success:.0f}%",
            format_cell(row["RMSE"]), format_cell(row["Settling (s)"]),
            format_cell(row["Energy"]),
        ])
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.5, 0.95, "RL-ControlBench", ha="center", va="top", fontsize=24, weight="bold")
        fig.text(0.5, 0.92, "Evaluation Report", ha="center", va="top", fontsize=16)
        fig.text(0.08, 0.875, f"Experiment: {config.name}", fontsize=11, weight="bold")
        desc = config.description or "Robustness evaluation of control policies."
        fig.text(0.08, 0.85, desc, fontsize=9, va="top", wrap=True)
        meta_lines = [
            f"Version: {manifest.get('rl_controlbench_version', '')}",
            f"Created: {manifest.get('created_utc', '')}",
            f"Episodes: {manifest.get('n_episodes', 0)}",
            f"Seeds per condition: {len(config.seeds)}",
            f"Environments: {', '.join(e.name for e in config.environments)}",
            f"Policies: {', '.join(str(p['name']) for p in config.policies)}",
            f"Conditions: {len(config.conditions)}",
        ]
        fig.text(0.08, 0.82, "\n".join(meta_lines), fontsize=9, va="top", linespacing=1.5)
        fig.text(0.08, 0.69, "Baseline comparison (full results in report.xlsx and summary.csv)",
                 fontsize=10, weight="bold")
        if cell_text:
            ax = fig.add_axes([0.04, 0.30, 0.92, 0.36])
            ax.axis("off")
            table = ax.table(cellText=cell_text, colLabels=columns, loc="upper center",
                             cellLoc="center")
            table.auto_set_font_size(False)
            table.set_fontsize(7.2)
            table.scale(1.0, 1.45)
            widths = [0.22, 0.10, 0.17, 0.10, 0.11, 0.13, 0.11]
            for (r, c), cell in table.get_celld().items():
                cell.set_linewidth(0.4)
                cell.set_edgecolor("#cccccc")
                if r == 0:
                    cell.set_facecolor("#eeeeee")
                    cell.set_text_props(weight="bold")
                cell.set_width(widths[c])
            if len(nominal) > max_rows:
                fig.text(0.08, 0.28, f"Showing first {max_rows} of {len(nominal)} rows.",
                         fontsize=8, color="#555555")
        fig.text(
            0.08, 0.24,
            "Metrics: RMSE excludes t=0; settling time is blank when the tolerance dwell "
            "condition fails; control energy is the integral of squared physical control. "
            "See docs/metrics.md for exact definitions.",
            fontsize=8, color="#333333", wrap=True,
        )
        pdf.savefig(fig)
        plt.close(fig)
        for name in sorted(plot_paths):
            rel = str(plot_paths[name])
            image_path = run_path / rel
            if not rel.endswith(".png") or not image_path.exists():
                continue
            image = plt.imread(image_path)
            fig = plt.figure(figsize=(11.0, 8.5))
            ax = fig.add_axes([0.03, 0.03, 0.94, 0.94])
            ax.imshow(image)
            ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)
    return "report.pdf"
