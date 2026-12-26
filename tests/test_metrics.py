import numpy as np
import pytest

from rl_controlbench.evaluation.metrics import compute_episode_metrics


def _metrics(error, control, **kwargs):
    return compute_episode_metrics(
        np.asarray(error, float), np.asarray(control, float),
        dt=kwargs.pop("dt", 0.1), tolerance=kwargs.pop("tolerance", 0.05),
        settle_dwell_s=kwargs.pop("settle_dwell_s", 0.2), **kwargs,
    )


def test_constant_error_metrics():
    error = np.ones(11) * 0.1
    control = np.zeros(10)
    m = _metrics(error, control)
    assert m["rmse"] == pytest.approx(0.1)
    assert m["iae"] == pytest.approx(0.1)
    assert m["overshoot_pct"] == pytest.approx(0.0)
    assert m["settled"] is False
    assert np.isnan(m["settling_time_s"])
    assert m["control_energy"] == pytest.approx(0.0)


def test_overshoot_and_settling():
    # Error starts at -1, overshoots to +0.25, then settles at 0.
    error = np.array([-1.0, 0.0, 0.25, 0.02, 0.0, 0.0, 0.0, 0.0])
    control = np.zeros(len(error) - 1)
    m = _metrics(error, control, tolerance=0.05, settle_dwell_s=0.2)
    assert m["overshoot_pct"] == pytest.approx(25.0)
    assert m["settled"] is True
    assert m["success"] is True
    assert m["settling_time_s"] == pytest.approx(0.3)


def test_fell_or_diverged_is_not_success():
    error = np.linspace(-1.0, 0.0, 21)
    error[18:] = 0.0
    control = np.ones(20) * 2.0
    m = _metrics(error, control, tolerance=0.05, settle_dwell_s=0.2, fell=True)
    assert m["settled"] is True
    assert m["success"] is False
    assert m["fell"] is True
    bad = _metrics([0.0, np.nan, 0.0], [0.0, 0.0])
    assert bad["diverged"] is True
    assert bad["success"] is False
    assert np.isnan(bad["rmse"])


def test_control_energy_variation_and_peak():
    error = np.zeros(5)
    control = np.array([1.0, -1.0, 0.5, 0.5])
    m = _metrics(error, control, dt=0.5)
    assert m["control_energy"] == pytest.approx((1 + 1 + 0.25 + 0.25) * 0.5)
    assert m["control_variation"] == pytest.approx(1.0 + 2.0 + 1.5 + 0.0)
    assert m["max_abs_control"] == pytest.approx(1.0)


@pytest.mark.parametrize("control, expected", [([1, 1], 1), ([-2], 2), ([0, -2, 1], 5)])
def test_variation_includes_initial_step(control, expected):
    assert _metrics(np.zeros(len(control) + 1), control)["control_variation"] == expected


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        compute_episode_metrics(np.zeros(3), np.zeros(3), dt=0.1, tolerance=0.1, settle_dwell_s=0.0)
