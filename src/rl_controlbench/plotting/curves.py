"""Robustness curves, baseline comparisons and RMSE-energy Pareto plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .helpers import baseline_conditions, factor_label, safe_name, save_figure
from .style import policy_color, setup_style


def _ci_columns(base: str) -> tuple[str, str, str]:
    return f"{base}_mean", f"{base}_ci95_low", f"{base}_ci95_high"


def plot_robustness_curves(summary: pd.DataFrame, config, run_dir: Path) -> dict[str, str]:
    setup_style()
    outputs: dict[str, str] = {}
    if not getattr(config, "sweep_factors", None):
        return outputs
    for factor in config.sweep_factors:
        if factor.mode != "ofat":
            continue
        data = summary[summary["sweep_factor"].astype(str) == factor.key].copy()
        if data.empty:
            continue
        numeric_x = pd.to_numeric(data["sweep_value"], errors="coerce")
        if numeric_x.notna().sum() < 2 or numeric_x.isna().any():
            continue
        data["_x"] = numeric_x
        envs = list(dict.fromkeys(data["env"].astype(str)))
        policies = list(dict.fromkeys(data["policy"].astype(str)))
        fig, axes = plt.subplots(
            len(envs), 2, figsize=(10.0, max(2.8, 3.0 * len(envs))),
            squeeze=False, layout="constrained",
        )
        for row, env in enumerate(envs):
            env_data = data[data["env"].astype(str) == env]
            for col, (base, ylabel, ylim) in enumerate(
                [("rmse", "RMSE", None), ("success", "Success rate", (-0.05, 1.15))]
            ):
                ax = axes[row, col]
                mean_col, low_col, high_col = _ci_columns(base)
                for idx, policy in enumerate(policies):
                    part = env_data[env_data["policy"].astype(str) == policy].sort_values("_x")
                    if part.empty:
                        continue
                    color = policy_color(policy, idx)
                    ax.plot(part["_x"], part[mean_col], marker="o", markersize=4,
                            linewidth=1.8, color=color, label=policy)
                    low = pd.to_numeric(part[low_col], errors="coerce")
                    high = pd.to_numeric(part[high_col], errors="coerce")
                    if low.notna().any() and high.notna().any():
                        ax.fill_between(part["_x"], low, high, color=color, alpha=0.16, linewidth=0)
                ax.set_title(f"{env} - {ylabel}")
                ax.set_xlabel(factor_label(factor.key))
                ax.set_ylabel(ylabel)
                if ylim is not None:
                    ax.set_ylim(*ylim)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="outside upper center", ncol=min(len(labels), 5))
        name = f"robustness_{safe_name(factor.key)}"
        outputs[name] = save_figure(fig, run_dir, name)
    return outputs


def plot_comparison_bars(summary: pd.DataFrame, config, run_dir: Path) -> dict[str, str]:
    setup_style()
    baselines = baseline_conditions(summary, [c.name for c in config.conditions])
    envs = list(baselines)
    if not envs:
        return {}
    fig, axes = plt.subplots(2, len(envs), figsize=(4.2 * len(envs), 6.0),
                             squeeze=False, layout="constrained")
    for col, env in enumerate(envs):
        sub = summary[
            (summary["env"].astype(str) == env)
            & (summary["condition"].astype(str) == baselines[env])
        ]
        policies = list(dict.fromkeys(sub["policy"].astype(str)))
        x = np.arange(len(policies))
        for row, (base, ylabel, ylim) in enumerate(
            [("success", "Success rate", (-0.05, 1.18)), ("rmse", "RMSE", None)]
        ):
            ax = axes[row, col]
            mean_col, low_col, high_col = _ci_columns(base)
            means = pd.to_numeric(sub[mean_col], errors="coerce").to_numpy(dtype=float)
            lows = pd.to_numeric(sub[low_col], errors="coerce").to_numpy(dtype=float)
            highs = pd.to_numeric(sub[high_col], errors="coerce").to_numpy(dtype=float)
            errors = np.vstack([
                np.nan_to_num(means - lows, nan=0.0),
                np.nan_to_num(highs - means, nan=0.0),
            ])
            colors = [policy_color(policy, i) for i, policy in enumerate(policies)]
            bars = ax.bar(x, np.nan_to_num(means, nan=0.0), width=0.62, color=colors)
            valid = np.isfinite(lows) & np.isfinite(highs) & np.isfinite(means)
            if valid.any():
                ax.errorbar(x[valid], means[valid], yerr=errors[:, valid],
                            fmt="none", ecolor="black", capsize=3)
            ax.set_xticks(x)
            ax.set_xticklabels(policies, rotation=15 if len(policies) > 3 else 0)
            ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(env)
            if ylim is not None:
                ax.set_ylim(*ylim)
            for rect, value, upper in zip(bars, means, errors[1]):
                if not np.isfinite(value):
                    continue
                text = f"{100.0 * value:.0f}%" if base == "success" else f"{value:.3g}"
                ax.annotate(text, (rect.get_x() + rect.get_width() / 2.0, value + upper),
                            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
            if ylim is None:
                tops = means + errors[1]
                finite_tops = tops[np.isfinite(tops)]
                if finite_tops.size and finite_tops.max() > 0:
                    ax.set_ylim(0.0, float(finite_tops.max()) * 1.22)
    name = "comparison_nominal"
    return {name: save_figure(fig, run_dir, name)}


def plot_pareto(summary: pd.DataFrame, config, run_dir: Path) -> dict[str, str]:
    setup_style()
    baselines = baseline_conditions(summary, [c.name for c in config.conditions])
    envs = list(baselines)
    if not envs:
        return {}
    fig, axes = plt.subplots(1, len(envs), figsize=(4.2 * len(envs), 4.0),
                             squeeze=False, layout="constrained")
    for col, env in enumerate(envs):
        ax = axes[0, col]
        sub = summary[
            (summary["env"].astype(str) == env)
            & (summary["condition"].astype(str) == baselines[env])
        ]
        for idx, (_, row) in enumerate(sub.iterrows()):
            x = float(pd.to_numeric(row["control_energy_mean"], errors="coerce"))
            y = float(pd.to_numeric(row["rmse_mean"], errors="coerce"))
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            policy = str(row["policy"])
            ax.scatter(x, y, s=55, color=policy_color(policy, idx), edgecolor="white", zorder=3)
            ax.annotate(policy, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.set_xlabel("Control energy")
        ax.set_ylabel("RMSE")
        ax.set_title(f"{env} ({baselines[env]})")
    name = "pareto_nominal"
    return {name: save_figure(fig, run_dir, name)}
