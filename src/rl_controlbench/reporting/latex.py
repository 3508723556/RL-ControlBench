"""LaTeX report with a booktabs table and vector figure includes."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .tables import format_cell, nominal_summary

_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def latex_escape(value: object) -> str:
    return "".join(_ESCAPES.get(ch, ch) for ch in str(value))


def write_latex_report(run_dir: Path, config, summary: pd.DataFrame, manifest: dict,
                       plot_paths: dict[str, str]) -> str:
    run_path = Path(run_dir)
    nominal = nominal_summary(summary, config)
    lines = [
        r"\documentclass[10pt]{article}",
        r"\usepackage[margin=2cm]{geometry}",
        r"\usepackage{booktabs,graphicx,amsmath}",
        r"\usepackage[hidelinks]{hyperref}",
        r"\title{" + latex_escape(config.name) + r"\\ \large RL-ControlBench Evaluation Report}",
        r"\author{RL-ControlBench v" + latex_escape(manifest.get("rl_controlbench_version", "")) + "}",
        r"\date{" + latex_escape(manifest.get("created_utc", "")) + "}",
        r"\begin{document}",
        r"\maketitle",
        r"\section{Overview}",
        latex_escape(config.description or "Reproducible robustness evaluation of control policies."),
        r"\begin{itemize}",
        r"\item Environments: " + str(len(config.environments)),
        r"\item Policies: " + str(manifest.get("n_policies", 0)),
        r"\item Conditions: " + str(len(config.conditions)),
        r"\item Seeds per condition: " + str(len(config.seeds)),
        r"\item Episodes: " + str(manifest.get("n_episodes", 0)),
        r"\end{itemize}",
        r"\section{Baseline comparison}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Environment & Policy & Condition & Success & RMSE & Settling (s) & Energy \\",
        r"\midrule",
    ]
    for _, row in nominal.iterrows():
        success = row["Success"]
        success_text = "N/A" if pd.isna(success) else f"{100.0 * success:.0f}\\%"
        cells = [
            latex_escape(row["Environment"]), latex_escape(row["Policy"]),
            latex_escape(row["Condition"]), success_text, format_cell(row["RMSE"]),
            format_cell(row["Settling (s)"]), format_cell(row["Energy"]),
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\caption{Performance at the baseline condition.}",
              r"\end{table}", r"\section{Robustness figures}"]
    for name in sorted(plot_paths):
        rel = str(plot_paths[name])
        if not rel.endswith(".png"):
            continue
        pdf_rel = rel[:-4] + ".pdf"
        graphics_path = pdf_rel if (run_path / pdf_rel).exists() else rel
        lines += [
            r"\begin{figure}[htbp]", r"\centering",
            r"\includegraphics[width=0.95\linewidth]{" + graphics_path + "}",
            r"\caption{" + latex_escape(name) + "}", r"\end{figure}",
        ]
    lines += [r"\end{document}", ""]
    (run_path / "report.tex").write_text("\n".join(lines), encoding="utf-8")
    return "report.tex"
