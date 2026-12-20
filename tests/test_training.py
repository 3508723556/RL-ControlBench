import importlib.util

import numpy as np
import pytest

from rl_controlbench.controllers import MLPPolicy, load_sb3_policy
from rl_controlbench.envs import make_env
from rl_controlbench.evaluation.evaluator import run_episode
from rl_controlbench.robustness import ConditionSpec, RobustControlEnv
from rl_controlbench.training import save_cem_weights, train_cem_double_integrator, train_sb3
from rl_controlbench.training.cem import _rollout


def test_cem_rollout_matches_environment_cost(tmp_path):
    result = train_cem_double_integrator(seed=0, generations=2, population=12, elites=4)
    weights, hidden = result["weights"], result["hidden"]
    cost = _rollout(
        weights[None, :], np.array([0.6]), np.array([2]), hidden=hidden,
        dt=0.05, u_max=6.0, n_steps=80, weights=(1.0, 0.018, 0.001),
    )[0]
    env = RobustControlEnv(make_env("double_integrator", target=0.6), ConditionSpec(delay_steps=2))
    record = run_episode(env, MLPPolicy(weights, hidden=hidden), seed=0)
    assert -record.trajectory["reward"].sum() == pytest.approx(float(cost), rel=1e-6, abs=1e-6)
    saved = save_cem_weights(result, tmp_path / "cem.npz")
    loaded = MLPPolicy.from_file(saved)
    assert loaded.act(np.array([0.1, 0.2])).shape == (1,)


SB3_AVAILABLE = importlib.util.find_spec("stable_baselines3") is not None


@pytest.mark.skipif(not SB3_AVAILABLE, reason="Stable-Baselines3 optional dependency not installed")
@pytest.mark.parametrize("algo", ["ppo", "sac", "td3", "ddpg"])
def test_sb3_train_and_load_roundtrip(algo, tmp_path):
    kwargs = {
        "ppo": {"n_steps": 64, "batch_size": 32, "n_epochs": 1},
        "sac": {"learning_starts": 32, "batch_size": 32, "buffer_size": 1000},
        "td3": {"learning_starts": 32, "batch_size": 32, "buffer_size": 1000},
        "ddpg": {"learning_starts": 32, "batch_size": 32, "buffer_size": 1000},
    }[algo]
    out = tmp_path / f"{algo}.zip"
    saved = train_sb3(
        algo, env_id="double_integrator", timesteps=64, seed=0, out_path=out,
        algo_kwargs=kwargs, device="cpu",
    )
    assert saved.exists()
    policy = load_sb3_policy(algo, saved, device="cpu")
    env = RobustControlEnv(make_env("double_integrator"), ConditionSpec())
    record = run_episode(env, policy, seed=0)
    assert np.isfinite(record.metrics["rmse"])
    assert record.trajectory["action"].shape[0] == env.env.n_steps
