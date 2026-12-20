import numpy as np
import pytest

from rl_controlbench.controllers.base import CallablePolicy
from rl_controlbench.envs import make_env
from rl_controlbench.evaluation.evaluator import run_episode
from rl_controlbench.robustness import ConditionSpec, DisturbanceSpec, RobustControlEnv, condition_from_dict


def test_disturbance_shapes():
    assert DisturbanceSpec().value_at(0.2) == 0.0
    const = DisturbanceSpec(kind="constant", amplitude=0.2, start_s=0.1, duration_s=0.2)
    assert const.value_at(0.05) == 0.0
    assert const.value_at(0.15) == pytest.approx(0.2)
    assert const.value_at(0.35) == 0.0
    sine = DisturbanceSpec(kind="sine", amplitude=0.3, frequency_hz=1.0, start_s=0.0)
    assert sine.value_at(0.0) == pytest.approx(0.0)
    assert sine.value_at(0.25) == pytest.approx(0.3)
    impulse = DisturbanceSpec(kind="impulse", amplitude=0.4, start_s=0.5, duration_s=0.1)
    assert impulse.value_at(0.55) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        DisturbanceSpec(kind="impulse", amplitude=0.4)


def test_condition_parsing_and_validation():
    cond = condition_from_dict(
        {"name": "x", "delay_steps": 2, "obs_noise_std": 0.1,
         "disturbance": {"kind": "constant", "amplitude": 0.05},
         "perturbation": {"mass": [0.8, 1.2]}}
    )
    assert cond.delay_steps == 2
    assert cond.perturbation["mass"] == (0.8, 1.2)
    assert cond.to_dict()["perturbation"]["mass"] == [0.8, 1.2]
    with pytest.raises(ValueError):
        ConditionSpec(delay_steps=-1)
    with pytest.raises(ValueError):
        ConditionSpec(obs_noise_std=-0.1)
    with pytest.raises(ValueError):
        condition_from_dict({"unknown": 1})


def test_delay_queue_is_zero_initialized_and_fifo():
    env = make_env("double_integrator", u_max=6.0, mass=1.0)
    cond = ConditionSpec(name="delay2", delay_steps=2)
    wrapper = RobustControlEnv(env, cond)
    wrapper.reset(seed=0)
    values = [0.1, 0.2, 0.3, 0.4]
    delayed = []
    for value in values:
        _, _, _, _, info = wrapper.step(np.array([value]))
        delayed.append(info["delayed_action"])
    assert delayed == pytest.approx([0.0, 0.0, 0.1, 0.2])


def test_noise_seed_is_deterministic_and_policy_common():
    def rollout(seed):
        env = RobustControlEnv(make_env("double_integrator"), ConditionSpec(obs_noise_std=0.05, action_noise_std=0.02))
        policy = CallablePolicy(lambda obs: np.array([-2.0 * obs[0]]))
        return run_episode(env, policy, seed).trajectory

    first = rollout(123)
    second = rollout(123)
    other = rollout(124)
    assert np.allclose(first["control"], second["control"])
    assert np.allclose(first["error"], second["error"])
    assert not np.allclose(first["error"], other["error"])


def test_perturbation_applied_and_recorded():
    env = RobustControlEnv(
        make_env("double_integrator"),
        ConditionSpec(perturbation={"mass": 1.5}),
    )
    env.reset(seed=0)
    assert env.perturbation_factors["mass"] == pytest.approx(1.5)
    assert env.applied_parameters["mass"] == pytest.approx(1.5)
    with pytest.raises(ValueError):
        RobustControlEnv(make_env("double_integrator"), ConditionSpec(perturbation={"length": 1.1})).reset(seed=0)


def test_delay_beyond_horizon_is_rejected():
    wrapper = RobustControlEnv(make_env("double_integrator"), ConditionSpec(delay_steps=999))
    with pytest.raises(ValueError):
        wrapper.reset(seed=0)
    wrapper = RobustControlEnv(
        make_env("double_integrator"), ConditionSpec(delay_steps=79, delay_jitter=2)
    )
    with pytest.raises(ValueError):
        wrapper.reset(seed=0)


def test_delay_jitter_range_and_determinism():
    condition = ConditionSpec(name="jitter", delay_steps=1, delay_jitter=1)
    applied: list[int] = []
    wrapper = RobustControlEnv(make_env("double_integrator"), condition)
    wrapper.reset(seed=42)
    for _ in range(30):
        _, _, _, _, info = wrapper.step(np.array([0.05]))
        applied.append(info["delay_steps_applied"])
    assert set(applied) <= {0, 1, 2}
    assert len(set(applied)) > 1
    replay: list[int] = []
    wrapper = RobustControlEnv(make_env("double_integrator"), condition)
    wrapper.reset(seed=42)
    for _ in range(30):
        _, _, _, _, info = wrapper.step(np.array([0.05]))
        replay.append(info["delay_steps_applied"])
    assert applied == replay
    with pytest.raises(ValueError):
        ConditionSpec(delay_jitter=-1)
