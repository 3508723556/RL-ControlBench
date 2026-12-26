"""Artifact orchestration for saved benchmark runs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..plotting import generate_all_plots
from ..reporting import (
    write_excel_report,
    write_html_report,
    write_latex_report,
    write_pdf_report,
)
from ..utils import dumps_json, utc_now
from .config import ExperimentConfig, config_from_dict


def build_outputs(run_dir: str | Path, config: ExperimentConfig | None = None) -> dict:
    run_path = Path(run_dir)
    if config is None:
        config = config_from_dict(
            json.loads((run_path / "config.resolved.json").read_text(encoding="utf-8"))
        )
    # Do not round a saved window peak across its pass threshold on regeneration.
    csv_options = {}
    if "tolerances" in config.output:
        csv_options = dict(float_precision="round_trip", keep_default_na=False,
                           na_values=[""], dtype={"policy": str})
    summary = pd.read_csv(run_path / "summary.csv", **csv_options)
    episodes = pd.read_csv(run_path / "episodes.csv", **csv_options)
    manifest_path = run_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    outputs: dict[str, str] = {}
    if "tolerances" in config.output:
        from .sensitivity import summarize_sensitivity
        from ..reporting.sensitivity import write_sensitivity

        scores = summarize_sensitivity(config, episodes)
        outputs.update(write_sensitivity(run_path, config, scores))
        if "boundary" in config.output:
            from .boundary import summarize_boundaries
            from ..reporting.boundary import write_boundaries

            tables = summarize_boundaries(config, scores, episodes)
            outputs.update(write_boundaries(run_path, config, *tables))
    if config.output.get("plots", True):
        outputs.update(generate_all_plots(run_path, config, summary, episodes))
    plot_paths = {name: rel for name, rel in outputs.items()
                  if str(rel).startswith("plots/") and not rel.endswith(".pdf")}
    formats = set(config.output.get("formats") or [])
    manifest["outputs"] = outputs
    if "xlsx" in formats:
        outputs["report_xlsx"] = write_excel_report(run_path, config, episodes, summary, manifest)
    if "pdf" in formats:
        outputs["report_pdf"] = write_pdf_report(run_path, config, summary, manifest, plot_paths)
    if "tex" in formats:
        outputs["report_tex"] = write_latex_report(run_path, config, summary, manifest, plot_paths)
    if "html" in formats:
        outputs["report_html"] = write_html_report(run_path, config, summary, manifest, plot_paths)

    manifest["updated_utc"] = utc_now()
    manifest_path.write_text(dumps_json(manifest), encoding="utf-8")
    return manifest


def regenerate_outputs(run_dir: str | Path) -> dict:
    return build_outputs(run_dir, config=None)
