"""Publication-style Matplotlib defaults and a colorblind-friendly palette."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "pid": "#0072B2",
    "lqr": "#D55E00",
    "ppo": "#009E73",
    "sac": "#CC79A7",
    "td3": "#E69F00",
    "ddpg": "#56B4E9",
    "cem": "#222222",
}
CYCLE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#222222", "#7F7F7F")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def policy_color(policy: str, index: int = 0) -> str:
    return PALETTE.get(str(policy).lower(), CYCLE[index % len(CYCLE)])
