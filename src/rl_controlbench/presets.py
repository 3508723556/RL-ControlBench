"""Built-in experiment presets shared by CLI and Web API."""
from __future__ import annotations

from .evaluation.config import (
    EnvironmentSpec,
    ExperimentConfig,
    SweepFactor,
)
from .robustness.config import ConditionSpec, condition_from_dict


def _sweep(
    key: str, values: list, baseline: dict | None = None,
) -> tuple[list[ConditionSpec], SweepFactor, dict]:
    base = {"disturbance": {"kind": "constant", "amplitude": 0.0}}
    if baseline:
        base.update(baseline)
    conditions = []
    meta = {}
    for value in values:
        # Dotted keys are common; avoid mutating the shared baseline.
        data = {
            "delay_steps": base.get("delay_steps", 0),
            "obs_noise_std": base.get("obs_noise_std", 0.0),
            "action_noise_std": base.get("action_noise_std", 0.0),
            "disturbance": dict(base.get("disturbance", {})),
        }
        if key.startswith("disturbance."):
            data["disturbance"][key.split(".", 1)[1]] = value
        elif key.startswith("perturbation."):
            data["perturbation"] = {key.split(".", 1)[1]: value}
        else:
            data[key] = value
        name = f"{key}={value}"
        conditions.append(condition_from_dict(data, name=name))
        meta[name] = (key, value)
    return conditions, SweepFactor(key=key, values=tuple(values), mode="ofat"), meta


def build_quickstart_config() -> ExperimentConfig:
    """Small paired CPU experiment requiring no model files or optional extras."""
    conditions, sweep, meta = _sweep("delay_steps", [0, 1, 2, 3])
    return ExperimentConfig(
        name="quickstart-delay",
        description=(
            "Double integrator with PID and LQR baselines. Each delay step adds 50 ms. "
            "The same five starting states are used for every policy and delay."
        ),
        seeds=list(range(5)),
        environments=[EnvironmentSpec("double_integrator", {"initial_state_std": [0.2, 0.1]})],
        policies=[{"name": "pid"}, {"name": "lqr"}],
        conditions=conditions,
        sweep_factors=[sweep],
        sweep_meta=meta,
        output={"formats": ["html"], "plots": True, "save_trajectories": True},
    )


def build_demo_config(seeds: int = 5, include_sb3: bool = False) -> ExperimentConfig:
    """Return the default multi-environment robustness demonstration."""
    seed_list = list(range(int(seeds)))
    environments = [
        EnvironmentSpec("double_integrator"),
        EnvironmentSpec("spring_damper"),
        EnvironmentSpec("inverted_pendulum"),
    ]
    policies = [{"name": "pid"}, {"name": "lqr"}]
    conditions: list[ConditionSpec] = [ConditionSpec(name="nominal")]
    sweep_factors: list[SweepFactor] = []
    meta: dict[str, tuple[str, object]] = {"nominal": ("", None)}
    definitions = [
        ("delay_steps", [0, 1, 2, 3, 4, 5]),
        ("obs_noise_std", [0.0, 0.02, 0.05, 0.1, 0.2]),
        ("action_noise_std", [0.0, 0.02, 0.05, 0.1, 0.2]),
        ("disturbance.amplitude", [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]),
        ("perturbation.mass", [0.7, 0.85, 1.0, 1.15, 1.3]),
    ]
    for key, values in definitions:
        baseline = {"disturbance": {"kind": "constant", "amplitude": 0.0}} if key.startswith("disturbance.") else None
        extra, factor, extra_meta = _sweep(key, values, baseline=baseline)
        conditions.extend(extra)
        sweep_factors.append(factor)
        meta.update(extra_meta)
    return ExperimentConfig(
        name="rl-controlbench-demo",
        description="Nominal and robustness sweep across three control plants with PID and LQR baselines.",
        seeds=seed_list,
        environments=environments,
        policies=policies,
        conditions=conditions,
        sweep_factors=sweep_factors,
        sweep_meta=meta,
        output={
            "save_trajectories": True,
            "plots": True,
            "formats": ["pdf", "xlsx", "tex", "html"],
            "title": "RL-ControlBench demo",
        },
    )
