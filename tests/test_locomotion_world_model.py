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
