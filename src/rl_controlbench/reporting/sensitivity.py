"""Standalone, offline two-factor sensitivity explorer and printable heatmaps."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from ..plotting.helpers import factor_label, save_figure


def _panels(root: Path, scores: pd.DataFrame) -> dict[str, str]:
    default = scores[scores.is_base]
    panels = default.groupby(["env", "policy"], sort=False)
    columns = min(3, len(panels))
    rows = math.ceil(len(panels) / columns)
    fig, axes = plt.subplots(rows, columns, squeeze=False, layout="constrained",
                            figsize=(4.35 * columns, 3.3 * rows + 0.7), dpi=155)
    try:
        for ax in axes.flat:
            ax.set_visible(False)
        for ax, ((env, policy), group) in zip(axes.flat, panels):
            ax.set_visible(True)
            grid = group.pivot(index="y_value", columns="x_value", values="success_mean")
            image = ax.imshow(grid.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            for axis, key, values in ((ax.xaxis, group.x_factor.iloc[0], grid.columns),
                                      (ax.yaxis, group.y_factor.iloc[0], grid.index)):
                scale = 1000 * group.dt_s.iloc[0] if key == "delay_steps" else 1
                axis.set_ticks(range(len(values)), labels=[f"{v * scale:g}" for v in values])
                axis.set_label_text("Action delay (ms)" if key == "delay_steps" else factor_label(key))
            ax.set_title(f"{env} / {policy}\ntol={group.tolerance.iloc[0]:g}, effective n={group.n_effective.iloc[0]}",
                         fontsize=10, parse_math=False)
            if max(grid.shape) <= 10:
                for i, line in enumerate(grid.values):
                    for j, rate in enumerate(line):
                        ax.text(j, i, f"{rate:.1%}", ha="center", va="center", fontsize=9,
                                color="white" if rate < .52 else "#102526")
        if len(panels) % columns:
            note = axes.flat[len(panels)]
            note.set_visible(True)
            note.set_axis_off()
            note.text(.03, .78, "Reading the grid", fontsize=14, weight="bold")
            note.text(.03, .66, "Each cell shows the fraction of runs\n"
                      "within tolerance for the final dwell window,\n"
                      "without falls or numerical divergence.\n\n"
                      "Only sampled settings are evaluated.\n"
                      "See sensitivity.csv for intervals and\n"
                      "additional tolerances.", va="top", fontsize=10, linespacing=1.5)
        fig.colorbar(image, ax=list(axes.flat), shrink=.8, label="Success rate")
        fig.suptitle("Success across tested conditions · default tolerance", fontweight="bold")
        png = save_figure(fig, root, "sensitivity")
        return {"sensitivity_png": png, "sensitivity_pdf": "plots/sensitivity.pdf"}
    finally:
        plt.close(fig)


def write_sensitivity(root: Path, config, scores: pd.DataFrame) -> dict[str, str]:
    outputs = {"sensitivity_csv": "sensitivity.csv"}
    scores.to_csv(root / "sensitivity.csv", index=False)
    if config.output.get("heatmap", config.output.get("plots", True)):
        outputs.update(_panels(root, scores))
    if "html" in (config.output.get("formats") or []):
        template = Path(__file__).parents[1] / "templates" / "sensitivity.html"
        # Data stays inside inert JSON. Never interpolate experiment labels into markup.
        data = scores.astype(object).where(scores.notna(), None).to_dict("records")
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        head, body = template.read_text(encoding="utf-8").split("{{rows}}")
        page = head.replace("{{experiment}}", html.escape(config.name)) + payload.replace("<", "\\u003c") + body
        (root / "sensitivity.html").write_text(page, encoding="utf-8")
        outputs["sensitivity_html"] = "sensitivity.html"
    return outputs
