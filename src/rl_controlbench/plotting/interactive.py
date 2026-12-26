"""Optional self-contained Plotly robustness view."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .helpers import factor_label


def plot_interactive_robustness(summary: pd.DataFrame, config, run_dir: Path) -> dict[str, str]:
    if not getattr(config, "sweep_factors", None):
        return {}
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        return {}
    factor = next((f for f in config.sweep_factors if f.mode == "ofat"), None)
    if factor is None:
        return {}
    data = summary[summary["sweep_factor"].astype(str) == factor.key].copy()
    data["_x"] = pd.to_numeric(data["sweep_value"], errors="coerce")
    if data.empty or data["_x"].isna().all():
        return {}
    envs = list(dict.fromkeys(data["env"].astype(str)))
    fig = make_subplots(
        rows=len(envs), cols=2, shared_xaxes=True,
        subplot_titles=[f"{env} - {m}" for env in envs for m in ("RMSE", "Success rate")],
        horizontal_spacing=0.10, vertical_spacing=0.12,
    )
    palette = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#222222")
    for row, env in enumerate(envs, start=1):
        env_data = data[data["env"].astype(str) == env]
        policies = list(dict.fromkeys(env_data["policy"].astype(str)))
        for idx, policy in enumerate(policies):
            part = env_data[env_data["policy"].astype(str) == policy].sort_values("_x")
            color = palette[idx % len(palette)]
            for col, base in ((1, "rmse"), (2, "success")):
                yerr = None
                mean = pd.to_numeric(part[f"{base}_mean"], errors="coerce")
                if f"{base}_ci95_low" in part and f"{base}_ci95_high" in part:
                    low = pd.to_numeric(part[f"{base}_ci95_low"], errors="coerce")
                    high = pd.to_numeric(part[f"{base}_ci95_high"], errors="coerce")
                    if (low.notna() & high.notna()).any():
                        yerr = {
                            "array": (high - mean).to_numpy(),
                            "arrayminus": (mean - low).to_numpy(),
                            "symmetric": False,
                            "type": "data",
                            "visible": True,
                        }
                fig.add_trace(
                    go.Scatter(
                        x=part["_x"], y=mean, mode="lines+markers", name=policy,
                        legendgroup=policy, showlegend=(row == 1 and col == 1),
                        line={"color": color, "width": 2}, marker={"size": 6},
                        error_y=yerr,
                    ),
                    row=row, col=col,
                )
        fig.update_yaxes(title_text="RMSE", row=row, col=1)
        fig.update_yaxes(title_text="Success rate", range=[-0.05, 1.08], row=row, col=2)
        fig.update_xaxes(title_text=factor_label(factor.key), row=row, col=1)
        fig.update_xaxes(title_text=factor_label(factor.key), row=row, col=2)
    fig.update_layout(
        title=f"Robustness sweep: {factor.key}", template="plotly_white",
        height=max(420, 290 * len(envs)), margin={"t": 70, "b": 50},
    )
    plot_dir = Path(run_dir) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    path = plot_dir / "robustness_interactive.html"
    fig.write_html(str(path), include_plotlyjs="inline", full_html=True)
    return {"robustness_interactive": "plots/robustness_interactive.html"}
