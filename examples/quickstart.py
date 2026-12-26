"""Run the same matched delay experiment as the quickstart CLI command."""
from pathlib import Path

from rl_controlbench.evaluation.runner import run_experiment
from rl_controlbench.presets import build_quickstart_config


def main() -> None:
    config = build_quickstart_config()
    result = run_experiment(config, Path("runs/quickstart-python"))
    print(f"Episodes: {len(result.episodes)}")
    print(f"Open: {(result.run_dir / 'report.html').resolve()}")
    columns = ["policy", "condition", "rmse_mean", "success_mean", "control_energy_mean"]
    print(result.summary[columns].to_string(index=False))


if __name__ == "__main__":
    main()
