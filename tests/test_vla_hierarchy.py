import numpy as np
import pandas as pd
import pytest

from rl_controlbench.embodied.vla_hierarchy import (
    build_hierarchical_paired_summary,
    hierarchical_bootstrap_mean,
    summarize_single_run_hierarchical,
    task_signflip_pvalue,
)


def _frame(task_success, n_episodes=2, conditions=("clean", "blur")):
    rows = []
    for task_id, probs in enumerate(task_success):
        for episode in range(n_episodes):
            for cond_index, condition in enumerate(conditions):
                rows.append(
                    {
                        "task_suite": "suite",
                        "task_id": task_id,
                        "episode": episode,
                        "seed": episode,
                        "condition": condition,
                        "success": bool(probs[min(cond_index, len(probs) - 1)][episode]),
                    }
                )
    return pd.DataFrame(rows)


def test_hierarchical_bootstrap_and_exact_task_signflip():
    frame = _frame([[[1, 1], [1, 1]]] * 6)
    result = hierarchical_bootstrap_mean(frame, value_col="success", n_resamples=100, seed=0)
    assert result["estimate"] == pytest.approx(1.0)
    assert result["ci95_low"] == pytest.approx(1.0)
    assert result["ci95_high"] == pytest.approx(1.0)
    pvalue = task_signflip_pvalue(frame, value_col="success", seed=0)
    assert pvalue["exact"] is True
    assert pvalue["n_tasks"] == 6
    # 6 tasks are all positive: two of 2^6 sign patterns are at least as extreme.
    assert pvalue["p_two_sided"] == pytest.approx(2 / 64)


def test_exact_task_signflip_resolution_at_ten_tasks():
    frame = _frame([[[1, 1], [1, 1]]] * 10)
    pvalue = task_signflip_pvalue(frame, value_col="success", seed=0)
    assert pvalue["exact"] is True
    assert pvalue["n_tasks"] == 10
    assert pvalue["p_two_sided"] == pytest.approx(2 / 1024)
    assert pvalue["p_two_sided"] < 0.05 / 12


def test_hierarchical_summary_exposes_clean_and_perturbed_cis():
    task_success = [
        [[1, 1], [1, 0]],
        [[0, 0], [0, 1]],
        [[1, 1], [0, 0]],
        [[0, 1], [1, 0]],
        [[1, 0], [0, 0]],
        [[0, 0], [1, 1]],
    ]
    frame = _frame(task_success)
    summary = summarize_single_run_hierarchical(frame, n_resamples=200, seed=1)
    assert summary["n_tasks"] == 6
    assert summary["n_units"] == 12
    for prefix in ("overall", "clean", "perturbed"):
        assert f"{prefix}_hier_ci95_low" in summary
        assert summary[f"{prefix}_hier_ci95_low"] <= summary[f"{prefix}_success"]
        assert summary[f"{prefix}_success"] <= summary[f"{prefix}_hier_ci95_high"]


def test_hierarchical_paired_summary_and_matching():
    a = _frame([[[1, 1], [1, 1]]] * 6)
    b = _frame([[[0, 0], [0, 0]]] * 6)
    row = build_hierarchical_paired_summary(a, b, labels=("A", "B"), n_resamples=100, seed=0)
    assert row["mean_diff"] == pytest.approx(1.0)
    assert row["task_perm_p_two_sided"] == pytest.approx(2 / 64)
    assert row["n_tasks"] == 6 and row["n_units"] == 12
    with pytest.raises(ValueError, match="not fully matched"):
        build_hierarchical_paired_summary(a, b.iloc[:-1], labels=("A", "B"))
