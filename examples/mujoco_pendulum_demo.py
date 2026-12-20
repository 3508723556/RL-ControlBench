"""Python API example for the optional MuJoCo cart-pole adapter.

Requires: pip install -e ".[mujoco]"
"""
from pathlib import Path

from rl_controlbench.evaluation.config import EnvironmentSpec, ExperimentConfig, SweepFactor
from rl_controlbench.evaluation.runner import run_experiment
from rl_controlbench.robustness.config import ConditionSpec


def main() -> None:
    delays = [0, 1, 2]
    conditions = [ConditionSpec(name=f"delay={d}", delay_steps=d) for d in delays]
    config = ExperimentConfig(
        name="mujoco-pendulum-example",
        description="LQR tuning comparison on MuJoCo InvertedPendulum-v5 under action delay.",
        seeds=[0, 1, 2, 3, 4],
        environments=[EnvironmentSpec("mujoco_inverted_pendulum", {"reset_noise_scale": 0.1})],
        policies=[
            {"name": "lqr", "label": "lqr-default", "params": {"q": [5.0, 0.5, 20.0, 2.0], "r": 10.0}},
            {"name": "lqr", "label": "lqr-conservative", "params": {"q": [2.0, 0.2, 10.0, 1.0], "r": 20.0}},
        ],
        conditions=conditions,
        sweep_factors=[SweepFactor("delay_steps", tuple(delays), mode="ofat")],
        sweep_meta={f"delay={d}": ("delay_steps", d) for d in delays},
        output={"formats": ["html"], "plots": True, "save_trajectories": True},
    )
    result = run_experiment(config, Path("runs/mujoco-example"), overwrite=True)
    print(f"Episodes: {len(result.episodes)}")
    print(f"Open: {(result.run_dir / 'report.html').resolve()}")
    columns = ["policy", "condition", "success_mean", "rmse_mean", "control_energy_mean"]
    print(result.summary[columns].to_string(index=False))


if __name__ == "__main__":
    main()
