import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_controlbench.evaluation.config import EnvironmentSpec, ExperimentConfig  # noqa: E402
from rl_controlbench.evaluation.runner import run_experiment  # noqa: E402
from rl_controlbench.robustness.config import ConditionSpec  # noqa: E402


@pytest.fixture(scope="session")
def tiny_config():
    return ExperimentConfig(
        name="tiny-test",
        description="Small multi-policy, multi-seed test experiment.",
        seeds=[0, 1],
        environments=[EnvironmentSpec("double_integrator")],
        policies=[{"name": "pid"}, {"name": "lqr"}],
        conditions=[
            ConditionSpec(name="nominal"),
            ConditionSpec(name="delay2", delay_steps=2),
        ],
        output={
            "save_trajectories": True,
            "plots": True,
            "formats": ["pdf", "xlsx", "tex", "html"],
        },
    )


@pytest.fixture(scope="session")
def tiny_run_dir(tmp_path_factory, tiny_config):
    out = tmp_path_factory.mktemp("runs") / "tiny"
    run_experiment(tiny_config, out, make_artifacts=True)
    return out
