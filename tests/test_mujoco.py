import numpy as np
import pytest

pytest.importorskip("mujoco")

from rl_controlbench.controllers import make_policy  # noqa: E402
from rl_controlbench.envs import make_env  # noqa: E402
from rl_controlbench.evaluation.config import EnvironmentSpec, ExperimentConfig  # noqa: E402
from rl_controlbench.evaluation.evaluator import run_episode  # noqa: E402
from rl_controlbench.evaluation.runner import run_experiment  # noqa: E402
from rl_controlbench.robustness import ConditionSpec, RobustControlEnv  # noqa: E402

try:
    from gymnasium.envs.mujoco.inverted_pendulum_v5 import InvertedPendulumEnv  # noqa: F401
    MUJOCO_AVAILABLE = True
except Exception:
    MUJOCO_AVAILABLE = False

pytestmark = pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="gymnasium MuJoCo env not available")


def test_mujoco_adapter_contract_and_lqr_nominal():
    env = make_env("mujoco_inverted_pendulum")
    assert env.dt == pytest.approx(0.04)
    assert env.n_steps == 125
    assert env.observation_space.shape == (4,)
    assert env.action_space.shape == (1,)
    obs, info = env.reset(seed=0)
    assert obs.shape == (4,)
    assert obs.dtype == np.float32
    assert info["error"] == pytest.approx(obs[0])
    policy = make_policy("lqr", env)
    assert policy.gain.shape == (4,)
    record = run_episode(RobustControlEnv(make_env("mujoco_inverted_pendulum"), ConditionSpec()), policy, 0)
    metrics = record.metrics
    assert metrics["success"] is True
    assert metrics["fell"] is False
    assert len(record.trajectory["time"]) == env.n_steps + 1
    assert np.isfinite(metrics["rmse"])
    assert metrics["control_energy"] > 0


def test_mujoco_keeps_fixed_horizon_after_fall_and_records_fell():
    env = make_env("mujoco_inverted_pendulum")
    wrapper = RobustControlEnv(env, ConditionSpec())
    policy = make_policy("pid", env)
    record = run_episode(wrapper, policy, 0)
    assert record.metrics["fell"] is True
    assert record.metrics["success"] is False
    assert len(record.trajectory["time"]) == env.n_steps + 1


def test_mujoco_perturbation_and_deterministic_replay():
    def rollout(seed):
        env = RobustControlEnv(
            make_env("mujoco_inverted_pendulum"),
            ConditionSpec(obs_noise_std=0.01, perturbation={"mass": 1.1}),
        )
        policy = make_policy("lqr", env.env)
        record = run_episode(env, policy, seed)
        return record, env

    first, wrapper = rollout(3)
    second, _ = rollout(3)
    assert wrapper.perturbation_factors["mass"] == pytest.approx(1.1)
    assert np.allclose(first.trajectory["error"], second.trajectory["error"])
    assert np.allclose(first.trajectory["control"], second.trajectory["control"])


def test_mujoco_runner_end_to_end(tmp_path):
    config = ExperimentConfig(
        name="mujoco-tiny",
        seeds=[0],
        environments=[EnvironmentSpec("mujoco_inverted_pendulum")],
        policies=[{"name": "lqr"}],
        conditions=[ConditionSpec(name="nominal"), ConditionSpec(name="delay1", delay_steps=1)],
        output={"save_trajectories": True, "plots": False, "formats": []},
    )
    result = run_experiment(config, tmp_path / "run", make_artifacts=False)
    assert len(result.episodes) == 2
    assert {"nominal", "delay1"} == set(result.episodes["condition"])
    assert (tmp_path / "run" / "episodes.csv").exists()
