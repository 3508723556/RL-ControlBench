"""Excel workbook report with summary, episodes, conditions and metadata."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..utils import dumps_json
from .tables import nominal_summary


def write_excel_report(run_dir: Path, config, episodes: pd.DataFrame,
                       summary: pd.DataFrame, manifest: dict) -> str:
    run_path = Path(run_dir)
    path = run_path / "report.xlsx"
    nominal = nominal_summary(summary, config)
    conditions = pd.DataFrame(
        [
            {
                "name": c.name,
                "delay_steps": c.delay_steps,
                "obs_noise_std": c.obs_noise_std,
                "action_noise_std": c.action_noise_std,
                "disturbance_kind": c.disturbance.kind,
                "disturbance_amplitude": c.disturbance.amplitude,
                "perturbation": dumps_json(c.perturbation, indent=None),
            }
            for c in config.conditions
        ]
    )
    manifest_frame = pd.DataFrame(
        [{"key": key, "value": dumps_json(value, indent=None)} for key, value in manifest.items()]
    )
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        nominal.to_excel(writer, sheet_name="Nominal summary", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)
        episodes.to_excel(writer, sheet_name="Episodes", index=False)
        conditions.to_excel(writer, sheet_name="Conditions", index=False)
        manifest_frame.to_excel(writer, sheet_name="Manifest", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            for column_cells in sheet.columns:
                values = [len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells]
                width = min(max(12, max(values) + 2), 55)
                sheet.column_dimensions[column_cells[0].column_letter].width = width
    return "report.xlsx"
