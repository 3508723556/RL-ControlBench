"""Figure generation entry points."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .curves import plot_comparison_bars, plot_pareto, plot_robustness_curves
from .interactive import plot_interactive_robustness
from .trajectories import load_trajectories, plot_nominal_trajectories

__all__ = ["generate_all_plots", "load_trajectories"]


def generate_all_plots(
    run_dir: str | Path,
    config,
    summary: pd.DataFrame | None = None,
    episodes: pd.DataFrame | None = None,
) -> dict[str, str]:
    run_path = Path(run_dir)
    if summary is None:
        summary = pd.read_csv(run_path / "summary.csv")
    if episodes is None:
        episodes_path = run_path / "episodes.csv"
        episodes = pd.read_csv(episodes_path) if episodes_path.exists() else pd.DataFrame()
    outputs: dict[str, str] = {}
    outputs.update(plot_robustness_curves(summary, config, run_path))
    outputs.update(plot_comparison_bars(summary, config, run_path))
    outputs.update(plot_pareto(summary, config, run_path))
    trajectories = load_trajectories(run_path)
    outputs.update(plot_nominal_trajectories(episodes, trajectories, config, run_path))
    outputs.update(plot_interactive_robustness(summary, config, run_path))
    return outputs
