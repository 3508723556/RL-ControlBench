"""Demonstrate a custom callable policy with the evaluation pipeline."""
import numpy as np

from rl_controlbench.controllers.base import CallablePolicy
from rl_controlbench.envs import make_env
from rl_controlbench.evaluation.evaluator import run_episode
from rl_controlbench.robustness import ConditionSpec, RobustControlEnv


def main() -> None:
    # A simple PD law on [error, rate] in normalized actuator units.
    policy = CallablePolicy(lambda obs: np.array([-10.0 * obs[0] - 5.0 * obs[1]]), name="pd-custom")
    for delay in (0, 1, 2):
        env = RobustControlEnv(
            make_env("double_integrator"),
            ConditionSpec(name=f"delay-{delay}", delay_steps=delay),
        )
        record = run_episode(env, policy, seed=0)
        metrics = record.metrics
        print(
            f"delay={delay}: success={metrics['success']} rmse={metrics['rmse']:.4f} "
            f"settling={metrics['settling_time_s']} energy={metrics['control_energy']:.2f}"
        )


if __name__ == "__main__":
    main()
