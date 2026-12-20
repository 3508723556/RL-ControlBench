import numpy as np
import pytest

pytest.importorskip("torch")

from rl_controlbench.controllers import make_policy
from rl_controlbench.embodied.world_model import (
    WorldModelMPCPolicy,
    WorldModelTrainingConfig,
    fit_dynamics_ensemble,
    load_world_model,
    save_world_model,
)


def _synthetic_transitions(n=256, seed=0):
    rng = np.random.default_rng(seed)
    states = rng.normal(size=(n, 4)).astype(np.float32) * 0.2
    actions = rng.uniform(-1, 1, size=(n, 1)).astype(np.float32)
    transition = np.array(
        [
            [1.0, 0.08, 0.0, 0.0],
            [0.0, 0.99, -0.02, 0.01],
            [0.0, 0.0, 1.0, 0.08],
            [0.0, 0.01, 0.15, 0.99],
        ],
        dtype=np.float32,
    )
    control = np.array([[0.0], [0.08], [0.0], [-0.15]], dtype=np.float32)
    next_states = states @ transition.T + actions @ control.T
    return states, actions, next_states


def test_fit_save_load_and_mpc_policy(tmp_path):
    states, actions, next_states = _synthetic_transitions()
    checkpoint = fit_dynamics_ensemble(
        states, actions, next_states, epochs=12, hidden=32, ensemble_size=2,
        batch_size=64, seed=0, device="cpu",
    )
    assert np.isfinite(checkpoint["val_loss"])
    assert checkpoint["obs_dim"] == 4 and checkpoint["action_dim"] == 1
    path = save_world_model(checkpoint, tmp_path / "wm.pt")
    model, loaded = load_world_model(path, device="cpu")
    assert model.ensemble_size == 2
    assert loaded["n_transitions"] == len(states)

    policy = WorldModelMPCPolicy(
        path, horizon=4, samples=16, iterations=1, elites=4, ensemble_subset=2, device="cpu"
    )
    policy.reset(seed=7)
    first = policy.act(np.zeros(4, dtype=np.float32))
    policy.reset(seed=7)
    second = policy.act(np.zeros(4, dtype=np.float32))
    assert first.shape == (1,)
    assert np.all(np.isfinite(first))
    assert -1.0 <= first[0] <= 1.0
    assert np.allclose(first, second)
    with pytest.raises(ValueError):
        policy.act(np.zeros(3, dtype=np.float32))


def test_fit_rejects_bad_data():
    with pytest.raises(ValueError):
        fit_dynamics_ensemble(np.zeros((3, 4)), np.zeros((3, 1)), np.zeros((3, 4)))
    with pytest.raises(ValueError):
        fit_dynamics_ensemble(np.zeros((20, 4)), np.zeros((19, 1)), np.zeros((20, 4)))


def test_world_model_policy_requires_checkpoint():
    import gymnasium as gym

    env = gym.make("CartPole-v1")
    with pytest.raises(ValueError):
        make_policy({"name": "world_model"}, env)
    with pytest.raises(FileNotFoundError):
        make_policy({"name": "world_model", "model_path": "missing.pt"}, env)


def test_mujoco_data_collection_shapes():
    pytest.importorskip("mujoco")
    try:
        from gymnasium.envs.mujoco.inverted_pendulum_v5 import InvertedPendulumEnv  # noqa: F401
    except Exception:
        pytest.skip("gymnasium MuJoCo env not available")
    from rl_controlbench.embodied.world_model import collect_world_model_data

    config = WorldModelTrainingConfig(
        episodes=1, episode_steps=4, reset_noise_scale=0.05, action_noise_std=0.0,
        random_action_prob=0.0, seed=0,
    )
    states, actions, next_states = collect_world_model_data(config)
    assert states.shape == (4, 4)
    assert actions.shape == (4, 1)
    assert next_states.shape == (4, 4)
    assert np.all(np.isfinite(states)) and np.all(np.isfinite(next_states))
