"""Compare your own normalized controller against PID and LQR on the same starts."""
import argparse
from pathlib import Path

import numpy as np

from rl_controlbench.controllers import CallablePolicy
from rl_controlbench.evaluation.config import load_config
from rl_controlbench.evaluation.runner import run_experiment
from rl_controlbench.presets import build_quickstart_config


def my_action(observation, kp, kd):
    # Replace this feedback law with your own function or trained model.
    error, velocity = observation  # position minus target (m), velocity (m/s)
    return np.clip(-kp * error - kd * velocity, -1.0, 1.0)


def make_controller(env, *, kp, kd):
    return CallablePolicy(lambda obs: my_action(obs, kp, kd), name="my_pd")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/my_policy"))
    parser.add_argument("--kp", type=float, default=2.0)
    parser.add_argument("--kd", type=float, default=1.0)
    parser.add_argument("--holdout", action="store_true",
                        help="Include CEM and use 100 additional starts (seeds 100-199)")
    args = parser.parse_args()
    if args.holdout:
        config = load_config("configs/cem_randomized_starts.yaml")
        config.name = "custom-policy-holdout"
        config.description = (
            "Same double integrator and four delays, with new paired starts (seeds 100-199). "
            f"Added PD gains kp={args.kp:g}, kd={args.kd:g}. Each delay step is 50 ms."
        )
        config.seeds = list(range(100, 200))
    else:
        config = build_quickstart_config()
    config.policies.append({"name": "my_pd", "params": {"kp": args.kp, "kd": args.kd}})
    result = run_experiment(config, args.out, policy_factories={"my_pd": make_controller})
    print(result.summary[["policy", "condition", "success_mean", "rmse_mean",
                          "control_energy_mean"]].to_string(index=False))
    print(f"Open report: {(result.run_dir / 'report.html').resolve()}")


if __name__ == "__main__":
    main()
