"""Tests for MuJoCo Hopper locomotion world-model and policy evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _hopper_available() -> bool:
    pytest.importorskip("mujoco")
    try:
        import gymnasium as gym

        env = gym.make("Hopper-v5")
        env.close()
        return True
    except Exception:
        return False


def test_hopper_env_wrapper_shapes_and_mass_perturbation():
    if not _hopper_available():
        pytest.skip("gymnasium Hopper-v5 is not available")
    from rl_controlbench.embodied.locomotion_world_model import make_hopper_env

    env = make_hopper_env(mass_scale=0.9, max_episode_steps=20, terminate_when_unhealthy=False)
    try:
        obs, _ = env.reset(seed=0)
        assert np.asarray(obs).shape == (11,)
        assert env.action_space.shape == (3,)
        model = env.unwrapped.model
        nominal = env._base_mass
        assert np.allclose(model.body_mass, nominal * 0.9)
        next_obs, reward, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
        assert np.asarray(next_obs).shape == (11,)
        assert isinstance(float(reward), float)
        assert "x_velocity" in info
    finally:
        env.close()


def test_fit_dynamics_ensemble_input_noise_augmentation():
    pytest.importorskip("torch")
    from rl_controlbench.embodied.world_model import fit_dynamics_ensemble

    rng = np.random.default_rng(0)
    states = rng.normal(size=(64, 4)).astype("float32")
    actions = rng.normal(size=(64, 1)).astype("float32")
    next_states = states + 0.1 * np.pad(actions, ((0, 0), (0, 3))) + 0.01 * rng.normal(size=(64, 4)).astype("float32")
    clean = fit_dynamics_ensemble(states, actions, next_states, epochs=2, hidden=8, ensemble_size=2, batch_size=16, seed=0, device="cpu")
    noisy = fit_dynamics_ensemble(states, actions, next_states, epochs=2, hidden=8, ensemble_size=2, batch_size=16, seed=0, device="cpu", input_noise_std=0.1)
    assert clean["input_noise_std"] == 0.0 and noisy["input_noise_std"] == 0.1
    assert np.isfinite(noisy["val_loss"]) and noisy["val_loss"] >= 0
    with pytest.raises(ValueError):
        fit_dynamics_ensemble(states, actions, next_states, epochs=1, input_noise_std=-0.1)
    raw_noisy = fit_dynamics_ensemble(states, actions, next_states, epochs=2, hidden=8, ensemble_size=2, batch_size=16, seed=0, device="cpu", state_noise_std=0.02)
    assert raw_noisy["state_noise_std"] == 0.02 and np.isfinite(raw_noisy["val_loss"])
    with pytest.raises(ValueError):
        fit_dynamics_ensemble(states, actions, next_states, epochs=1, state_noise_std=-0.1)


def test_fit_dynamics_ensemble_state_std_floor_protects_constant_features():
    pytest.importorskip("torch")
    from rl_controlbench.embodied.world_model import fit_dynamics_ensemble

    rng = np.random.default_rng(0)
    states = rng.normal(size=(48, 4)).astype("float32")
    states[:, 3] = 0.5  # near-constant contact-force-like feature
    actions = rng.normal(size=(48, 1)).astype("float32")
    next_states = states + 0.01 * rng.normal(size=(48, 4)).astype("float32")
    legacy = fit_dynamics_ensemble(
        states, actions, next_states, epochs=1, hidden=8, ensemble_size=1,
        batch_size=16, seed=0, device="cpu",
    )
    robust = fit_dynamics_ensemble(
        states, actions, next_states, epochs=1, hidden=8, ensemble_size=1,
        batch_size=16, seed=0, device="cpu", state_std_floor=0.1,
    )
    assert float(legacy["state_std"][3]) == pytest.approx(1e-3)
    assert float(robust["state_std"][3]) == pytest.approx(0.1)
    assert robust["state_std_floor"] == 0.1
    with pytest.raises(ValueError):
        fit_dynamics_ensemble(states, actions, next_states, epochs=1, state_std_floor=0.0)


@pytest.mark.parametrize(
    ("env_name", "obs_dim", "action_dim"),
    [("hopper", 11, 3), ("walker2d", 17, 6), ("ant", 105, 8), ("humanoid", 348, 17)],
)
def test_locomotion_env_specs(env_name, obs_dim, action_dim):
    if not _hopper_available():
        pytest.skip("MuJoCo locomotion environments are not available")
    from rl_controlbench.embodied.locomotion_world_model import make_locomotion_env

    try:
        env = make_locomotion_env(env_name, mass_scale=0.95, max_episode_steps=5, terminate_when_unhealthy=False)
    except Exception as exc:
        pytest.skip(f"{env_name} unavailable: {exc}")
    try:
        obs, _ = env.reset(seed=0)
        assert np.asarray(obs).shape == (obs_dim,)
        assert env.action_space.shape == (action_dim,)
        next_obs, reward, terminated, truncated, info = env.step(np.zeros(action_dim, dtype=np.float32))
        assert np.asarray(next_obs).shape == (obs_dim,)
        assert isinstance(float(reward), float)
    finally:
        env.close()


def test_hopper_world_model_pipeline_small(tmp_path):
    if not _hopper_available():
        pytest.skip("gymnasium Hopper-v5 is not available")
    try:
        import gymnasium as gym
        import stable_baselines3 as sb3
    except ImportError:
        pytest.skip("Stable-Baselines3 is not installed")
    from rl_controlbench.embodied.locomotion_world_model import (
        HopperCondition,
        run_hopper_benchmark,
        train_hopper_world_model,
    )

    env = gym.make("Hopper-v5")
    model = sb3.SAC("MlpPolicy", env, buffer_size=200, learning_starts=10, batch_size=8,
                    policy_kwargs={"net_arch": [16, 16]}, device="cpu")
    env.close()
    policy_path = tmp_path / "sac_hopper.zip"
    model.save(str(policy_path))

    wm_path = tmp_path / "world_model_hopper.pt"
    meta = train_hopper_world_model(
        policy_path=policy_path, episodes=2, max_steps=12, epochs=2, hidden=16,
        ensemble_size=2, batch_size=16, seed=0, device="cpu", out_path=wm_path,
    )
    assert wm_path.exists()
    assert meta["n_transitions"] >= 8
    result = run_hopper_benchmark(
        policy_path=policy_path, world_model_path=wm_path, out_dir=tmp_path / "hopper_report",
        conditions=[HopperCondition("nominal")], episodes=1, episode_steps=12, starts=2,
        horizons=(1, 5), policy_episodes=1, policy_steps=20, seed=0, device="cpu",
        overwrite=True,
    )
    assert (tmp_path / "hopper_report" / "report.html").exists()
    assert (tmp_path / "hopper_report" / "world_model_summary.csv").exists()
    assert (tmp_path / "hopper_report" / "policy_summary.csv").exists()
    rollout = pd.read_csv(tmp_path / "hopper_report" / "world_model_summary.csv")
    assert set(rollout["horizon"]) == {1, 5}
    policy = pd.read_csv(tmp_path / "hopper_report" / "policy_summary.csv")
    assert policy.iloc[0]["n"] == 1
    assert result["manifest"]["env_id"] == "mujoco_hopper"
