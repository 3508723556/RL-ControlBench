"""Statistical guarantees for the control benchmark, independently of GPU extras."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from rl_controlbench.cli import main
from rl_controlbench.controllers import CallablePolicy
from rl_controlbench.envs import make_env
from rl_controlbench.evaluation.aggregation import RATE_COLUMNS, summarize_episodes
from rl_controlbench.evaluation.runner import run_experiment
from rl_controlbench.presets import build_quickstart_config
from rl_controlbench.robustness import ConditionSpec


@pytest.mark.parametrize("successes", [0, 1, 3, 5])
def test_rate_intervals_are_wilson_even_for_identical_outcomes(successes):
    data = pd.DataFrame({"env": "plant", "policy": "pid", "sampling": "randomized",
                         **{m: [True] * successes + [False] * (5 - successes) for m in RATE_COLUMNS}})
    result = summarize_episodes(data).iloc[0]
    expected = binomtest(successes, 5).proportion_ci(method="wilson")
    for metric in RATE_COLUMNS:
        assert result[f"{metric}_mean"] == successes / 5
        assert result[f"{metric}_ci95_low"] == pytest.approx(expected.low)
        assert result[f"{metric}_ci95_high"] == pytest.approx(expected.high)
    assert result.n_effective == 5


def test_small_samples_missing_values_and_non_binary_data():
    data = pd.DataFrame({"env": "plant", "policy": "pid", "success": [1, np.nan],
                         "settling_time_s": [np.nan, np.nan], "rmse": [0.25, np.nan]})
    result = summarize_episodes(data).iloc[0]
    assert result.success_n == 1 and 0 < result.success_ci95_low < 1
    assert result.settling_time_s_n == 0 and pd.isna(result.settling_time_s_mean)
    assert pd.isna(result.rmse_ci95_high) and pd.isna(result.rmse_std)
    with pytest.raises(ValueError, match="binary"):
        summarize_episodes(data.assign(success=[0.25, 0]))
    with pytest.raises(ValueError, match="episode_seed"):
        summarize_episodes(data.assign(episode_seed=[7, 7]))
    with pytest.raises(ValueError, match="sampling"):
        summarize_episodes(data.assign(sampling=["fixed", "randomized"]))


@pytest.mark.parametrize("bad", [[1], [-0.1, 0], [0, np.inf], [np.nan, 1]])
def test_initial_state_std_validation(bad):
    with pytest.raises(ValueError, match="initial_state_std"):
        make_env("double_integrator", initial_state_std=bad)


@pytest.mark.parametrize("plant", ["double_integrator", "spring_damper", "inverted_pendulum"])
def test_seeded_reset_changes_only_requested_coordinate(plant):
    env = make_env(plant, initial_state_std=[0.0, 0.1])
    first = env.reset(seed=10)[1]["state"]
    second = env.reset(seed=11)[1]["state"]
    assert first[0] == second[0] == env.initial_state[0]
    assert first[1] != second[1]
    np.testing.assert_array_equal(first, env.reset(seed=10)[1]["state"])
    fixed = make_env(plant)
    np.testing.assert_array_equal(fixed.reset(seed=10)[1]["state"], fixed.initial_state)


def test_design_distinguishes_fixed_parameters_from_random_draws(tiny_config, tmp_path):
    conditions = [
        ConditionSpec(name="fixed", delay_steps=1, perturbation={"mass": (0.9, 0.9)}),
        ConditionSpec(name="mass", perturbation={"mass": (0.9, 1.1)}),
        ConditionSpec(name="jitter", delay_jitter=1),
        ConditionSpec(name="action", action_noise_std=0.01),
        ConditionSpec(name="observation", obs_noise_std=0.01),
    ]
    config = replace(tiny_config, conditions=conditions, policies=[{"name": "pid"}])
    result = run_experiment(config, tmp_path, make_artifacts=False)
    assert result.manifest["sampling_groups"] == {"fixed": 1, "randomized": 4}
    fixed, others = result.summary.iloc[0], result.summary.iloc[1:]
    assert fixed.sampling == "fixed" and fixed.n_effective == 1 and fixed.n == 2
    assert fixed.filter(like="_ci95_").isna().all()
    assert others.success_ci95_low.notna().all() and others.rmse_ci95_high.notna().all()


def test_custom_policy_and_paired_initial_states_are_reproducible(tmp_path):
    config = build_quickstart_config()
    config.policies.append({"name": "my_control", "params": {"gain": 0.5}})
    config.output["save_trajectories"] = False
    factories = {"my_control": lambda env, gain: CallablePolicy(lambda obs: -gain * obs[0])}
    a, b = [run_experiment(config, tmp_path / name, policy_factories=factories, make_artifacts=False)
            for name in ("first", "second")]
    pd.testing.assert_frame_equal(a.episodes, b.episodes)
    assert len(a.episodes) == 60 and len(a.summary) == 12
    assert a.episodes.groupby("seed").initial_state.nunique().eq(1).all()
    assert a.episodes.initial_state.nunique() == len(config.seeds)
    assert a.episodes.groupby(["policy", "condition"]).rmse.nunique().eq(5).all()
    assert a.summary.n_effective.eq(5).all()
    row = a.episodes.iloc[0]
    expected = make_env("double_integrator", **config.environments[0].kwargs)
    np.testing.assert_array_equal(json.loads(row.initial_state),
                                  expected.reset(seed=int(row.initial_state_seed))[1]["state"])
    assert a.manifest["control_metrics_version"] == 2
    assert a.manifest["custom_policies"] == ["my_control"]
    with pytest.raises(ValueError, match="built-in"):
        run_experiment(config, tmp_path / "bad", policy_factories={"pid": factories["my_control"]})


def test_quickstart_cli_creates_readable_report_and_protects_output(tmp_path):
    args = ["quickstart", "--out", str(tmp_path)]
    assert main(args) == 0
    report = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Wilson" in report and "Success by condition (8 groups)" in report
    assert len(pd.read_csv(tmp_path / "episodes.csv")) == 40
    assert main(args) == 1


def test_interactive_error_bars_match_asymmetric_limits(monkeypatch, tmp_path):
    go = pytest.importorskip("plotly.graph_objects")
    from rl_controlbench.plotting.interactive import plot_interactive_robustness

    frame = pd.DataFrame({
        "env": "plant", "policy": "test", "sweep_factor": "delay_steps", "sweep_value": [0, 1],
        "success_mean": [0.6, 1], "success_ci95_low": [0.23, 0.56], "success_ci95_high": [0.88, 1],
        "rmse_mean": [0, 1], "rmse_ci95_low": [np.nan, np.nan], "rmse_ci95_high": [np.nan, np.nan],
    })
    figures = []
    monkeypatch.setattr(go.Figure, "write_html", lambda fig, *args, **kwargs: figures.append(fig))
    plot_interactive_robustness(frame, build_quickstart_config(), tmp_path)
    rmse, success = figures[0].data
    assert not rmse.error_y.visible
    assert success.error_y.symmetric is False
    np.testing.assert_allclose(success.error_y.array, [0.28, 0])
    np.testing.assert_allclose(success.error_y.arrayminus, [0.37, 0.44])
