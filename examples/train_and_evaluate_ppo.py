"""Train a small PPO policy and evaluate it against PID/LQR under delay."""
import argparse
from pathlib import Path

from rl_controlbench.evaluation.config import EnvironmentSpec, ExperimentConfig, SweepFactor
from rl_controlbench.evaluation.runner import run_experiment
from rl_controlbench.robustness.config import ConditionSpec
from rl_controlbench.training import train_sb3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/ppo-compare"))
    args = parser.parse_args()

    model_path = Path("models/ppo_double_integrator.zip")
    train_sb3("ppo", env_id="double_integrator", timesteps=args.timesteps,
              seed=args.seed, out_path=model_path)

    delays = [0, 1, 2, 3, 4, 5]
    conditions = [ConditionSpec(name=f"delay={d}", delay_steps=d) for d in delays]
    config = ExperimentConfig(
        name="ppo-vs-classical",
        description="PPO trained with Stable-Baselines3 compared with PID and LQR under delay.",
        seeds=[0, 1, 2, 3, 4],
        environments=[EnvironmentSpec("double_integrator")],
        policies=[
            {"name": "pid"},
            {"name": "lqr"},
            {"name": "ppo", "model_path": str(model_path), "envs": ["double_integrator"]},
        ],
        conditions=conditions,
        sweep_factors=[SweepFactor("delay_steps", tuple(delays), mode="ofat")],
        sweep_meta={f"delay={d}": ("delay_steps", d) for d in delays},
        output={"formats": ["html", "pdf", "xlsx"], "plots": True, "save_trajectories": True},
    )
    result = run_experiment(config, args.out, overwrite=True)
    print(f"Open: {(result.run_dir / 'report.html').resolve()}")
    print(result.summary[
        ["policy", "condition", "success_mean", "rmse_mean", "control_energy_mean"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
