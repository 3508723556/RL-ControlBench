import numpy as np
import pytest

pytest.importorskip("torch")

from rl_controlbench.embodied.world_model import fit_dynamics_ensemble, load_world_model, save_world_model
from rl_controlbench.embodied.world_model_eval import (
    WorldModelCondition,
    evaluate_rollouts,
    summarize_world_model_rows,
)

TRANSITION = np.array(
    [
        [1.0, 0.05, 0.0, 0.0],
        [0.0, 0.98, -0.03, 0.02],
        [0.0, 0.0, 1.0, 0.05],
        [0.0, 0.02, 0.12, 0.98],
    ],
    dtype=np.float32,
)
CONTROL = np.array([[0.0], [0.06], [0.0], [-0.1]], dtype=np.float32)


def _fit(tmp_path):
    rng = np.random.default_rng(0)
    states = rng.normal(size=(300, 4)).astype(np.float32) * 0.15
    actions = rng.uniform(-0.5, 0.5, size=(300, 1)).astype(np.float32)
    next_states = states @ TRANSITION.T + actions @ CONTROL.T
    checkpoint = fit_dynamics_ensemble(
        states, actions, next_states, epochs=25, hidden=32, ensemble_size=2,
        batch_size=64, seed=0, device="cpu",
    )
    path = save_world_model(checkpoint, tmp_path / "wm.pt")
    model, loaded = load_world_model(path, device="cpu")
    return model, loaded


def test_rollout_evaluation_detects_input_shift(tmp_path):
    model, checkpoint = _fit(tmp_path)
    rng = np.random.default_rng(2)
    states = [rng.normal(size=4).astype(np.float32) * 0.05]
    actions = []
    for _ in range(30):
        action = rng.uniform(-0.3, 0.3, size=(1,)).astype(np.float32)
        actions.append(action.reshape(1, 1))
        states.append(states[-1] @ TRANSITION.T + action @ CONTROL.T)
    states = np.asarray(states)
    actions = np.asarray(actions)
    starts = [0, 4, 8]
    nominal = evaluate_rollouts(
        model, checkpoint, states, actions, starts, horizons=(1, 5),
        condition=WorldModelCondition("nominal"), seed=0, device="cpu",
    )
    noisy = evaluate_rollouts(
        model, checkpoint, states, actions, starts, horizons=(1, 5),
        condition=WorldModelCondition("obs_noise", obs_noise_std=0.4), seed=0, device="cpu",
    )
    assert len(nominal) == len(noisy) == 3 * 2
    assert {"ensemble_std_norm", "ensemble_std_raw", "n_models"}.issubset(nominal[0].keys())
    assert nominal[0]["n_models"] == 2
    assert np.isfinite(nominal[0]["ensemble_std_norm"]) and nominal[0]["ensemble_std_norm"] >= 0
    nominal_h5 = np.mean([r["nmse"] for r in nominal if r["horizon"] == 5])
    noisy_h5 = np.mean([r["nmse"] for r in noisy if r["horizon"] == 5])
    assert nominal_h5 < noisy_h5
    assert noisy_h5 > 0
    summary = summarize_world_model_rows(nominal + noisy)
    assert {"condition", "horizon", "nmse_mean", "nmse_ci95_low", "nmse_ci95_high"}.issubset(summary.columns)
    assert {"ensemble_std_norm_mean", "ensemble_std_raw_mean"}.issubset(summary.columns)
    assert len(summary) == 4


def test_conditions_and_bad_inputs(tmp_path):
    model, checkpoint = _fit(tmp_path)
    with pytest.raises(ValueError):
        WorldModelCondition("bad", obs_noise_std=-1)
    with pytest.raises(ValueError):
        WorldModelCondition("bad", action_delay_steps=-1)
    with pytest.raises(ValueError):
        WorldModelCondition("bad", mass_scale=0)
    with pytest.raises(ValueError):
        evaluate_rollouts(
            model, checkpoint, np.zeros((3, 4)), np.zeros((3, 1)), [0],
            horizons=(5,), condition=WorldModelCondition("nominal"), device="cpu",
        )
