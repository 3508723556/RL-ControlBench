"""Minimal Python API example: evaluate PID and LQR under increasing delay."""
from pathlib import Path

from rl_controlbench.evaluation.config import EnvironmentSpec, ExperimentConfig, SweepFactor
from rl_controlbench.evaluation.runner import run_experiment
from rl_controlbench.robustness.config import ConditionSpec


def main() -> None:
    delays = [0, 1, 2, 3]
    conditions = [ConditionSpec(name=f"delay={d}", delay_steps=d) for d in delays]
    sweep_meta = {f"delay={d}": ("delay_steps", d) for d in delays}
    config = ExperimentConfig(
        name="quickstart-delay",
        description="Delay sweep on the double integrator with PID and LQR.",
        seeds=[0, 1, 2],
        environments=[EnvironmentSpec("double_integrator")],
        policies=[{"name": "pid"}, {"name": "lqr"}],
        conditions=conditions,
        sweep_factors=[SweepFactor("delay_steps", tuple(delays), mode="ofat")],
        sweep_meta=sweep_meta,
        output={"formats": ["html"], "plots": True, "save_trajectories": True},
    )
    result = run_experiment(config, Path("runs/quickstart"), overwrite=True)
    print(f"Episodes: {len(result.episodes)}")
    print(f"Open: {(result.run_dir / 'report.html').resolve()}")
    columns = ["policy", "condition", "rmse_mean", "success_mean", "control_energy_mean"]
    print(result.summary[columns].to_string(index=False))


if __name__ == "__main__":
    main()
