"""Checks for discrete limits, held-out calibration, and the offline report."""
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from rl_controlbench.cli import main
from rl_controlbench.evaluation.boundary import (
    candidates, classify_cell, delay_limits, diagnose_rollout,
    passing_bands, run_boundary, select_controllers,
)

TEMPLATE = Path(__file__).resolve().parents[1] / "src/rl_controlbench/templates/boundary.yaml"


def test_reentry_does_not_bridge_uncertainty_or_failure():
    states = ["pass", "pass", "uncertain", "pass", "fail", "pass"]
    b = delay_limits([0, 50, 100, 150, 200, 250], states)
    assert b["prefix_limit_ms"] == 50 and b["largest_pass_ms"] == 250
    assert b["first_break_ms"] == 100 and b["break_status"] == "uncertain"
    assert b["first_fail_ms"] == 200 and b["reentry"]
    assert json.loads(b["passing_bands_ms"]) == [[0, 50], [150, 150], [250, 250]]
    assert passing_bands([.8, 1, 1.2], ["pass", "fail", "pass"]) == [[.8, .8], [1.2, 1.2]]


def test_censored_limits_and_invalid_scans():
    b = delay_limits([0, 50], ["pass", "pass"])
    assert b["break_status"] == "scan_end" and b["prefix_limit_ms"] == 50
    assert b["first_break_ms"] is None and b["first_fail_ms"] is None
    b = delay_limits([0, 50], ["fail", "fail"])
    assert b["first_fail_ms"] == 0 and b["prefix_limit_ms"] is b["largest_pass_ms"] is None
    for invalid in ([], [1, 2], [0, 0], [0, 2, 1], [0]):
        with pytest.raises(ValueError):
            delay_limits(invalid, ["pass", "fail"])


def test_wilson_requires_evidence_on_either_side():
    assert classify_cell(.90, .77, .95, .90, "observed") == "pass"
    assert classify_cell(.90, .77, .95, .90, "wilson") == "uncertain"
    assert classify_cell(.98, .9, 1., .9, "wilson") == "pass"
    assert classify_cell(.8, .7, .9, .9, "wilson") == "uncertain"
    assert classify_cell(.8, .7, .89, .9, "wilson") == "fail"
    assert classify_cell(1., None, None, .9, "wilson") == "uncertain"


@pytest.mark.parametrize("trace,flag,expected", [
    ([1, -1, 1, -1, 0], None, "oscillation"),
    ([1, .01, -.01, .01, 0], None, "late_entry"),
    ([1, -1, 1] + [1] * 12, None, "tracking"),
    ([0, 0], None, "short_window"),
    ([0] * 8, "success", "success"),
    ([1], "fell", "fell"),
    ([float("nan")], "fell", "diverged"),
])
def test_rollout_diagnoses(trace, flag, expected):
    flags = {k: k == flag for k in ("success", "fell", "diverged")}
    result = diagnose_rollout(trace, flags, .1, .02, .3)
    assert result["failure_mode"] == expected
    if expected == "oscillation":
        assert result["tail_reversals"] == 3


def test_selection_orders_by_passes_then_error_effort_and_preset():
    specs = candidates(4)
    rows = pd.DataFrame({"policy": [s["label"] for s in specs],
                         "success": [False, True, True, True] * 2,
                         "rmse": [0, .5, .4, .4, 0, .5, .5, .5],
                         "control_energy": [0, 0, 1, .5, 0, 1, 1, 1]})
    winners, trials = select_controllers(specs, rows)
    assert [r["candidate"] for r in trials if r["selected"]] == ["pid_3", "lqr_1"]
    assert winners[0]["params"] == specs[3]["params"]


def test_paired_calibration_and_regeneration(tmp_path):
    run = tmp_path / "scan"
    assert main(["boundary", "--seeds", "2", "--tune-seeds", "1", "--max-delay-steps",
                 "2", "--tune-budget", "2", "--out", str(run)]) == 0
    primary = pd.read_csv(run / "episodes.csv")
    calibration = pd.read_csv(run / "calibration/episodes.csv")
    assert len(primary) == 90 and len(calibration) == 36
    assert set(primary.seed) == {400, 401} and set(calibration.seed) == {300}
    assert primary.groupby("seed").initial_state.nunique().eq(1).all()
    assert not set(primary.initial_state).intersection(calibration.initial_state)
    assert pd.read_csv(run / "tuning.csv").groupby("family").selected.sum().eq(1).all()
    cells = pd.read_csv(run / "boundary_points.csv")
    assert len(cells) == 45 and cells.filter(like="mode_").sum(axis=1).eq(2).all()
    assert cells.mode_success.equals(cells.n_success)
    original = (run / "boundaries.csv").read_bytes()
    assert len(pd.read_csv(run / "regions.csv")) == 15
    assert (run / "plots/boundary.pdf").read_bytes().startswith(b"%PDF")
    assert "boundary.html" in (run / "report.html").read_text(encoding="utf8")
    assert main(["boundary", "--out", str(run)]) == 1
    (run / "boundary.html").unlink()
    assert main(["report", "--run", str(run)]) == 0
    assert (run / "boundary.html").is_file()
    assert (run / "boundaries.csv").read_bytes() == original


def test_custom_swapped_axes_fixed_replays_and_grid_validation(tmp_path):
    cfg = yaml.safe_load(TEMPLATE.read_text(encoding="utf8"))
    cfg["name"] = "A < B"
    del cfg["environments"][0]["initial_state_std"]
    cfg["policies"] = [{"name": "pid"}]
    cfg["sweep"]["factors"] = {"delay_steps": [1, 0], "perturbation.mass": [1.2, .8]}
    custom = tmp_path / "demo.yaml"
    custom.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
    run = tmp_path / "fixed"
    run_boundary(run, config_path=custom, criterion="wilson", seeds=2, tolerance=.01)
    assert not (run / "tuning.csv").exists()
    assert "A &lt; B" in (run / "boundary.html").read_text(encoding="utf8")
    data = json.loads((run / "boundary.json").read_text(encoding="utf8"))
    assert len(data["boundaries"]) == 2 and len(data["regions"]) == 2
    assert all(b["first_break_ms"] == 0 and b["first_fail_ms"] is None for b in data["boundaries"])
    assert all(p["status"] == "uncertain" and p["n_effective"] == 1 and p["tolerance"] == .01
               for p in data["points"])
    with pytest.raises(ValueError, match="randomized"):
        run_boundary(tmp_path / "bad", config_path=custom, budget=1)
    cfg["sweep"]["factors"]["delay_steps"] = [0, 2]
    custom.write_text(yaml.safe_dump(cfg), encoding="utf8")
    with pytest.raises(ValueError, match="consecutive"):
        run_boundary(tmp_path / "bad", config_path=custom)


def test_reject_invalid_options_before_calibration(tmp_path):
    for options in (dict(target=0), dict(target=1.1), dict(seeds=0), dict(budget=9),
                    dict(tune_seeds=0), dict(tolerance=float("nan")), dict(mass_factors=[1, 1]),
                    dict(max_delay_steps=0), dict(max_delay_steps=81)):
        with pytest.raises(ValueError):
            run_boundary(tmp_path / "invalid", **options)
    assert not (tmp_path / "invalid").exists()
