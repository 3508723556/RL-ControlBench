"""Exercise live rollouts, rescoring edge cases and saved-run regeneration."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from rl_controlbench.cli import main
from rl_controlbench.controllers.mlp import cem_path
from rl_controlbench.envs import make_env
from rl_controlbench.evaluation.config import load_config
from rl_controlbench.evaluation.runner import run_experiment
from rl_controlbench.evaluation.sensitivity import (
    summarize_sensitivity, terminal_window, validate_grid,
)

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "src/rl_controlbench/templates/sensitivity.yaml"


def test_installed_grid_and_regeneration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["sensitivity", "--seeds", "2", "--out", "grid"]) == 0
    path = tmp_path / "grid"
    episodes = pd.read_csv(path / "episodes.csv")
    scores = pd.read_csv(path / "sensitivity.csv")
    assert len(episodes) == 120 and len(scores) == 240
    assert set(episodes.seed) == {200, 201}
    assert episodes.groupby("seed").initial_state.nunique().eq(1).all()
    assert scores.groupby(["condition", "policy"]).success_mean.apply(
        lambda v: v.is_monotonic_increasing).all()
    assert scores.n_effective.eq(2).all()
    assert scores.success_ci95_low.ge(0).all() and scores.success_ci95_high.le(1).all()
    assert scores[scores.is_base].success_mean.tolist() == pd.read_csv(path / "summary.csv").success_mean.tolist()
    assert not (path / "trajectories.npz").exists()
    assert (path / "plots/sensitivity.png").read_bytes().startswith(b"\x89PNG")
    assert (path / "plots/sensitivity.pdf").read_bytes().startswith(b"%PDF")
    assert "sensitivity.html" in (path / "report.html").read_text(encoding="utf8")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf8"))
    digest = hashlib.sha256((ROOT / "models/cem_double_integrator.npz").read_bytes()).hexdigest()
    assert manifest["cem_weights_sha256"]["double_integrator/cem"] == digest
    assert cem_path("builtin:double_integrator").is_file()
    assert main(["sensitivity", "--out", "grid"]) == 1
    original = (path / "sensitivity.csv").read_bytes()
    (path / "sensitivity.csv").unlink()
    assert main(["report", "--run", "grid"]) == 0
    assert (path / "sensitivity.csv").read_bytes() == original


@pytest.mark.parametrize("values", [[], [0], [-0.01], [True], [np.inf], [np.nan], [0.1, 0.1]])
def test_invalid_thresholds(values):
    config = load_config(TEMPLATE)
    config.output["tolerances"] = values
    with pytest.raises(ValueError, match="tolerances"):
        validate_grid(config)


def test_grid_coordinates_ignore_condition_names():
    from dataclasses import replace

    config = load_config(TEMPLATE)
    config.conditions = [replace(c, name=f"case {i}") for i, c in enumerate(config.conditions)]
    assert validate_grid(config)["case 6"] == (1.0, 2.0)
    config.conditions.pop()
    with pytest.raises(ValueError, match="complete grid"):
        validate_grid(config)
    config.sweep_factors.pop()
    with pytest.raises(ValueError, match="two numeric"):
        validate_grid(config)


def test_rescore_includes_boundary_and_all_failure_cases():
    env = make_env("double_integrator", dt=.05, settle_dwell_s=.5)
    assert np.isnan(terminal_window(env, np.zeros(10))["dwell_peak_abs_error"])
    assert terminal_window(env, np.r_[9., .02, np.zeros(10)])["dwell_peak_abs_error"] == .02
    env.settle_dwell_s = 0
    assert terminal_window(env, np.array([1., -.01]))["dwell_peak_abs_error"] == .01
    env.close()


def test_second_grid_fixed_design_and_html_safety(tmp_path):
    cfg = yaml.safe_load(TEMPLATE.read_text(encoding="utf8"))
    cfg["environments"] = [{"name": "spring_damper"}]
    cfg["n_seeds"] = 2
    cfg["sweep"]["factors"] = {"perturbation.stiffness": [.8, 1], "delay_steps": [0, 2]}
    cfg["policies"] = [{"name": "pid", "label": "</script><i>bad</i>"}]
    cfg["output"].update(heatmap=False, tolerances=[.01, .04])
    spec = tmp_path / "grid.yaml"
    spec.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
    config = load_config(spec)
    result = run_experiment(config, tmp_path / "trial")
    page = (result.run_dir / "sensitivity.html").read_text(encoding="utf8")
    assert "</script><i>bad" not in page
    scores = pd.read_csv(result.run_dir / "sensitivity.csv")
    assert set(scores.tolerance) == {.01, .02, .04}
    assert scores.success_ci95_high.isna().all() and scores.n_effective.eq(1).all()
    assert set(scores.y_factor) == {"perturbation.stiffness"}
    data = result.episodes.copy()
    data["success"] = False
    data["dwell_peak_abs_error"] = .01
    data.loc[data.seed == 200, "fell"] = True
    data.loc[data.seed == 201, "diverged"] = True
    assert summarize_sensitivity(config, data).n_success.eq(0).all()
    with pytest.raises(ValueError, match="duplicated"):
        summarize_sensitivity(config, data.iloc[1:])
    data.loc[0, "success"] = True
    with pytest.raises(ValueError, match="disagrees"):
        summarize_sensitivity(config, data)


def test_cli_rejects_bad_seed_count_and_ofat_config(tmp_path):
    assert main(["sensitivity", "--seeds", "0", "--out", str(tmp_path)]) == 1
    assert main(["sensitivity", "--config", str(ROOT / "configs/demo.yaml"),
                 "--out", str(tmp_path)]) == 1
    assert not list(tmp_path.iterdir())
