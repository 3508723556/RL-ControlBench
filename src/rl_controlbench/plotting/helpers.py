"""Plotting helpers shared by figures and reports."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd

FACTOR_LABELS = {
    "delay_steps": "Action delay (steps)",
    "delay_jitter": "Delay jitter (steps)",
    "obs_noise_std": "Observation noise std",
    "action_noise_std": "Action noise std",
    "disturbance.amplitude": "Disturbance amplitude",
    "disturbance.frequency_hz": "Disturbance frequency (Hz)",
    "perturbation.mass": "Mass perturbation factor",
    "perturbation.stiffness": "Stiffness perturbation factor",
    "perturbation.damping": "Damping perturbation factor",
    "perturbation.length": "Length perturbation factor",
    "perturbation.gravity": "Gravity perturbation factor",
}


def factor_label(key: str) -> str:
    if key in FACTOR_LABELS:
        return FACTOR_LABELS[key]
    if key.startswith("perturbation."):
        return f"Perturbation: {key.split('.', 1)[1]}"
    return key.replace("_", " ").capitalize()


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(text))


def baseline_conditions(summary: pd.DataFrame, configured_names: Iterable[str] | None = None) -> dict[str, str]:
    """Pick the nominal/baseline condition for each environment."""
    preferred = ["nominal"] + list(configured_names or [])
    result: dict[str, str] = {}
    for env, group in summary.groupby("env", sort=False):
        available = list(dict.fromkeys(group["condition"].astype(str)))
        chosen = next((name for name in preferred if name in available), available[0])
        result[str(env)] = chosen
    return result


def save_figure(fig: plt.Figure, run_dir: Path, name: str) -> str:
    plot_dir = Path(run_dir) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_dir / f"{name}.png", bbox_inches="tight")
    fig.savefig(plot_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    return f"plots/{name}.png"
