"""Offline delay-boundary report and figures."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from ..plotting.helpers import factor_label, save_figure
from ..utils import dumps_json


def _plot(root: Path, focus, settings):
    panels = focus.groupby("value", sort=True)
    cols = min(len(panels), 3)
    rows = math.ceil(len(panels) / cols)
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(5 * cols, 3.8 * rows + 1),
                             dpi=155, sharey=True)
    try:
        for ax in axes.flat:
            ax.set_visible(False)
        for ax, (value, frame) in zip(axes.flat, panels):
            ax.set_visible(True)
            ax.grid(axis="y", color="#e3eaef")
            ax.axhline(settings["target"] * 100, color="#465669", ls=":", lw=1.2, zorder=1)
            for i, (policy, sub) in enumerate(frame.groupby("policy", sort=False)):
                sub = sub.sort_values("delay_ms")
                ax.plot(sub.delay_ms, sub.success_mean * 100, label=policy,
                        marker=("o", "s", "D", "^", "X")[i % 5], ms=5, lw=1.7,
                        markerfacecolor="white", linestyle="--" if policy.endswith("_default") else "-")
            name = factor_label(frame.factor.iloc[0])
            ax.set_title(f"{name} = {value:g}", fontsize=11, parse_math=False)
            ax.set_ylim(-5, 105)
            if frame.delay_ms.nunique() <= 10:
                ax.set_xticks(sorted(frame.delay_ms.unique()))
            ax.set_xlabel("Action delay (ms)")
            ax.spines[["right", "top"]].set_visible(False)
        for ax in axes[:, 0]:
            ax.set_ylabel("Observed success (%)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        legend = fig.legend(handles, labels, loc="lower center", ncol=min(len(handles), 5),
                            frameon=False, fontsize=9)
        for text in legend.get_texts():
            text.set_parse_math(False)
        fig.suptitle(f"Delay scan  ·  observed rates  ·  dotted target {settings['target']:.1%}",
                     weight="bold", fontsize=13)
        fig.tight_layout(rect=(0, .12, 1, .96))
        save_figure(fig, root, "boundary")
    finally:
        plt.close(fig)


def _records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def write_boundaries(root, config, focus, limits, regions):
    settings = config.output["boundary"]
    outputs = {}
    for name, frame in [("boundary_points", focus), ("boundaries", limits), ("regions", regions)]:
        frame.to_csv(root / f"{name}.csv", index=False)
        outputs[name + "_csv"] = name + ".csv"
    if settings["trials"]:
        trials = pd.DataFrame(settings["trials"])
        trials["params"] = trials.params.map(json.dumps)
        trials.to_csv(root / "tuning.csv", index=False)
        outputs["tuning_csv"] = "tuning.csv"
    info = {"settings": settings, "policies": config.policies, "evaluation_seeds": config.seeds,
            "environment": config.environments[0].name, "boundaries": _records(limits),
            "regions": _records(regions), "points": _records(focus)}
    data = dumps_json(info, indent=None)
    (root / "boundary.json").write_text(data, encoding="utf8")
    outputs["boundary_json"] = "boundary.json"
    _plot(root, focus, settings)
    outputs.update(boundary_png="plots/boundary.png", boundary_pdf="plots/boundary.pdf")
    template = Path(__file__).parents[1] / "templates" / "boundary.html"
    head, rest = template.read_text(encoding="utf8").split("{{data}}")
    page = head.replace("{{name}}", html.escape(config.name)) + data.replace("<", "\\u003c") + rest
    (root / "boundary.html").write_text(page, encoding="utf8")
    outputs["boundary_html"] = "boundary.html"
    return outputs
