from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rl_controlbench.evaluation.config import load_config
from rl_controlbench.evaluation.runner import run_experiment

ROOT = Path(__file__).resolve().parents[1]


def test_demo_config_expands_ofat_sweeps():
    config = load_config(ROOT / "configs" / "demo.yaml")
    assert config.name == "rl-controlbench-demo"
    assert config.seeds == [0, 1, 2, 3, 4]
    assert len(config.environments) == 3
    assert len(config.policies) == 2
    assert len(config.conditions) == 28
    assert [factor.key for factor in config.sweep_factors] == [
        "delay_steps", "obs_noise_std", "action_noise_std",
        "disturbance.amplitude", "perturbation.mass",
    ]
    assert config.sweep_meta["delay_steps=3"] == ("delay_steps", 3)
    assert config.conditions[0].name == "nominal"
    assert config.conditions[-1].perturbation == {"mass": (1.3, 1.3)}


def test_grid_sweep_and_invalid_config(tmp_path):
    path = tmp_path / "grid.yaml"
    path.write_text(
        "name: grid-test\nseeds: [0]\n"
        "environments:\n  - name: double_integrator\n"
        "policies:\n  - name: pid\n"
        "sweep:\n  mode: grid\n  factors:\n    delay_steps: [0, 1]\n    obs_noise_std: [0.0, 0.1]\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert len(config.conditions) == 4
    assert config.sweep_meta["delay_steps=1__obs_noise_std=0.1"] == ("grid", None)
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: bad\nenvironments: []\npolicies: [pid]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad)


def test_runner_is_reproducible_and_uses_common_random_numbers(tiny_config, tmp_path):
    first = run_experiment(tiny_config, tmp_path / "a", make_artifacts=False)
    second = run_experiment(tiny_config, tmp_path / "b", make_artifacts=False)
    for column in ("episode_seed", "rmse", "control_energy", "success"):
        assert np.allclose(first.episodes[column].astype(float), second.episodes[column].astype(float))
    nominal = first.episodes[first.episodes["condition"] == "nominal"]
    for _, group in nominal.groupby("seed"):
        assert group["episode_seed"].nunique() == 1
    summary = first.summary
    assert {"rmse_mean", "rmse_ci95_low", "rmse_ci95_high", "success_mean"}.issubset(summary.columns)
    assert (summary["n"] == 2).all()
    assert ((summary["success_mean"] >= 0) & (summary["success_mean"] <= 1)).all()
    with pytest.raises(FileExistsError):
        run_experiment(tiny_config, tmp_path / "a", make_artifacts=False)
    assert (tmp_path / "a" / "episodes.csv").exists()
    assert (tmp_path / "a" / "config.resolved.json").exists()
    assert (tmp_path / "a" / "trajectories.npz").exists()


def test_saved_episode_table_parses(tiny_run_dir):
    episodes = pd.read_csv(tiny_run_dir / "episodes.csv")
    summary = pd.read_csv(tiny_run_dir / "summary.csv")
    assert len(episodes) == 8
    assert len(summary) == 4
    assert set(episodes["policy"]) == {"pid", "lqr"}
    assert episodes["trajectory_key"].is_unique
    settled = episodes[episodes["settled"]]
    assert settled["settling_time_s"].notna().all()
