import numpy as np
import pytest

from rl_controlbench.envs import ENV_REGISTRY, make_env

CORE_ENVS = {"double_integrator", "spring_damper", "inverted_pendulum"}


def test_registry_has_core_plants_and_mujoco_adapter():
    assert CORE_ENVS <= set(ENV_REGISTRY)
    assert "mujoco_inverted_pendulum" in ENV_REGISTRY
    with pytest.raises(KeyError):
        make_env("not_a_plant")


@pytest.mark.parametrize("env_id", sorted(CORE_ENVS))
def test_reset_and_step_contract(env_id):
    env = make_env(env_id)
    obs, info = env.reset(seed=7)
    assert obs.shape == (2,)
    assert env.action_space.shape == (1,)
    assert obs.dtype == np.float32
    obs2, reward, terminated, truncated, info2 = env.step(np.array([0.0]))
    assert obs2.shape == (2,)
    assert np.isfinite(reward)
    assert terminated is False
    assert info2["time"] == pytest.approx(env.dt)
    assert truncated is (env.n_steps == 1)


def test_double_integrator_exact_zoh():
    env = make_env("double_integrator", mass=2.0, u_max=6.0)
    env.reset(seed=0)
    env.step(np.array([0.5]))  # force = 3 N, acceleration = 1.5 m/s^2
    # state = [x, v]; observation = [x - target, v]
    assert env._state[0] == pytest.approx(0.5 * 1.5 * env.dt**2)
    assert env._state[1] == pytest.approx(1.5 * env.dt)


def test_spring_damper_decays_and_rejects_bad_params():
    env = make_env("spring_damper")
    env.reset(seed=0)
    for _ in range(env.n_steps):
        env.step(np.array([0.0]))
    assert abs(env._state[0]) < 0.1
    with pytest.raises(ValueError):
        make_env("spring_damper", stiffness=-1.0)


def test_inverted_pendulum_falls_open_loop():
    env = make_env("inverted_pendulum", initial_state=(0.5, 0.0))
    env.reset(seed=0)
    fell = False
    for _ in range(20):
        _, _, _, _, info = env.step(np.array([0.0]))
        fell = fell or info["fell"]
    assert fell is True
    with pytest.raises(ValueError):
        make_env("inverted_pendulum", target=1.0)


def test_linearization_shapes_and_equilibrium():
    for env_id in sorted(CORE_ENVS):
        env = make_env(env_id)
        a_matrix, b_matrix = env.linearize()
        assert a_matrix.shape == (2, 2)
        assert b_matrix.shape == (2, 1)
        assert np.all(np.isfinite(a_matrix))
        assert np.all(np.isfinite(b_matrix))
    env = make_env("spring_damper", target=1.0)
    assert env.equilibrium_control() == pytest.approx(4.0 / 20.0)


def test_set_parameters_validates_keys():
    env = make_env("double_integrator")
    env.set_parameters({"mass": 1.5})
    assert env.parameters()["mass"] == 1.5
    with pytest.raises(ValueError):
        env.set_parameters({"bogus": 1.0})
