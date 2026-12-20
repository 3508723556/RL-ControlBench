import numpy as np
import pytest

from rl_controlbench.controllers import LQRController, MLPPolicy, PIDController, make_policy
from rl_controlbench.envs import ENV_REGISTRY, make_env  # noqa: F401
from rl_controlbench.evaluation.evaluator import run_episode
from rl_controlbench.robustness import ConditionSpec, RobustControlEnv

CORE_ENVS = ("double_integrator", "spring_damper", "inverted_pendulum")


@pytest.mark.parametrize("env_id", CORE_ENVS)
@pytest.mark.parametrize("policy_name", ["pid", "lqr"])
def test_classical_controllers_settle_nominally(env_id, policy_name):
    env = make_env(env_id)
    policy = make_policy(policy_name, env)
    record = run_episode(RobustControlEnv(env, ConditionSpec(name="nominal")), policy, 0)
    metrics = record.metrics
    assert metrics["success"] is True
    assert metrics["settled"] is True
    assert metrics["fell"] is False
    assert np.isfinite(metrics["rmse"])
    assert metrics["control_energy"] >= 0.0


def test_pid_output_limit_and_anti_windup():
    controller = PIDController(kp=1.0, ki=1.0, kd=0.0, dt=0.1, output_limit=1.0, integral_limit=0.5)
    for _ in range(50):
        action = controller.act(np.array([-10.0, 0.0]))[0]
        assert action == pytest.approx(1.0)
    assert abs(controller._integral) <= 0.5
    controller.reset()
    assert controller._integral == 0.0


def test_lqr_rejects_bad_shapes():
    with pytest.raises(ValueError):
        LQRController(a_matrix=np.eye(3), b_matrix=np.ones((3, 1)), q=[1, 1], r=1)


def test_mlp_policy_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    weights = rng.normal(size=16)
    policy = MLPPolicy(weights, hidden=4)
    action = policy.act(np.array([0.1, -0.2]))
    assert action.shape == (1,)
    assert -1.0 <= action[0] <= 1.0
    path = tmp_path / "policy.npz"
    np.savez(path, weights=weights, hidden=4)
    loaded = MLPPolicy.from_file(path)
    assert loaded.act(np.array([0.1, -0.2])) == pytest.approx(action)
    with pytest.raises(ValueError):
        MLPPolicy(np.zeros(5), hidden=4)


def test_unknown_policy_rejected():
    env = make_env("double_integrator")
    with pytest.raises(ValueError):
        make_policy("unknown", env)
    with pytest.raises(ValueError):
        make_policy({"name": "ppo"}, env)
