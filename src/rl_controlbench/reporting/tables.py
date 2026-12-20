"""Helpers that turn the summary table into report-ready frames."""
from __future__ import annotations

import pandas as pd

from ..plotting.helpers import baseline_conditions


def nominal_summary(summary: pd.DataFrame, config) -> pd.DataFrame:
    baselines = baseline_conditions(summary, [c.name for c in config.conditions])
    rows = []
    for env, condition in baselines.items():
        sub = summary[
            (summary["env"].astype(str) == env)
            & (summary["condition"].astype(str) == condition)
        ]
        for _, row in sub.iterrows():
            rows.append(
                {
                    "Environment": env,
                    "Policy": str(row["policy"]),
                    "Condition": condition,
                    "Seeds": int(row["n"]),
                    "Success": float(row.get("success_mean", float("nan"))),
                    "RMSE": float(row.get("rmse_mean", float("nan"))),
                    "Settling (s)": float(row.get("settling_time_s_mean", float("nan"))),
                    "Energy": float(row.get("control_energy_mean", float("nan"))),
                    "Overshoot (%)": float(row.get("overshoot_pct_mean", float("nan"))),
                }
            )
    return pd.DataFrame(rows)


def format_cell(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if pd.isna(number):
        return "-"
    if abs(number) >= 1000:
        return f"{number:.2f}"
    if number == 0:
        return "0"
    if abs(number) < 1e-3 or abs(number) >= 100:
        return f"{number:.3g}"
    return f"{number:.{digits}f}"
