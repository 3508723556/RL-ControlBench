import numpy as np
import pytest
import gymnasium as gym

pytest.importorskip("torch")

from rl_controlbench.controllers import make_policy
from rl_controlbench.embodied.world_model import fit_dynamics_ensemble, save_world_model
from rl_controlbench.embodied.world_model_policy import (
    WorldModelPolicy,
    WorldModelPolicyTrainingConfig,
    train_world_model_policy,
)


def _synthetic_world_model(tmp_path):
    rng = np.random.default_rng(0)
    states = rng.normal(size=(256, 4)).astype(np.float32) * 0.1
    actions = rng.uniform(-0.5, 0.5, size=(256, 1)).astype(np.float32)
    transition = np.eye(4, dtype=np.float32)
    transition[0, 1] = 0.05
    transition[2, 3] = 0.05
    transition[3, 2] = 0.05
    control = np.array([[0.0], [0.05], [0.0], [-0.08]], dtype=np.float32)
    next_states = states @ transition.T + actions @ control.T
    checkpoint = fit_dynamics_ensemble(
        states, actions, next_states, epochs=8, hidden=24, ensemble_size=2,
        batch_size=64, seed=0, device="cpu",
    )
    return save_world_model(checkpoint, tmp_path / "wm.pt")


def test_world_model_policy_training_and_registry(tmp_path):
    wm_path = _synthetic_world_model(tmp_path)
    config = WorldModelPolicyTrainingConfig(
        world_model_path=str(wm_path), iterations=12, batch_size=32, horizon=4,
        hidden=16, seed=0, device="cpu",
    )
    meta = train_world_model_policy(config, out_path=tmp_path / "policy.pt")
    assert meta["iterations"] == 12
    assert np.isfinite(meta["final_loss"])
    policy = WorldModelPolicy(tmp_path / "policy.pt", device="cpu", name="wm-test")
    obs = np.array([0.1, -0.2, 0.05, 0.0], dtype=np.float32)
    first = policy.act(obs)
    second = policy.act(obs)
    assert first.shape == (1,)
    assert np.all(np.isfinite(first))
    assert -1.0 <= first[0] <= 1.0
    assert np.allclose(first, second)
    with pytest.raises(ValueError):
        policy.act(np.zeros(3, dtype=np.float32))

    env = gym.make("CartPole-v1")
    built = make_policy({"name": "world_model", "model_path": str(tmp_path / "policy.pt"), "device": "cpu"}, env)
    assert isinstance(built, WorldModelPolicy)
    assert built.name == "world_model"


def test_world_model_policy_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        train_world_model_policy(
            WorldModelPolicyTrainingConfig(world_model_path="missing.pt", iterations=0),
            out_path=tmp_path / "x.pt",
        )
    with pytest.raises(FileNotFoundError):
        train_world_model_policy(
            WorldModelPolicyTrainingConfig(
                world_model_path="missing.pt", iterations=2, batch_size=8, horizon=2,
                hidden=8, device="cpu",
            ),
            out_path=tmp_path / "x.pt",
        )
