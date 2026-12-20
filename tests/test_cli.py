from pathlib import Path

import pandas as pd

from rl_controlbench.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _write_tiny_config(tmp_path):
    config = tmp_path / "tiny.yaml"
    config.write_text(
        "name: cli-tiny\n"
        "description: Tiny CLI experiment\n"
        "seeds: [0]\n"
        "environments:\n  - name: double_integrator\n"
        "policies:\n  - name: pid\n"
        "conditions:\n  - name: nominal\n"
        "output:\n  formats: []\n",
        encoding="utf-8",
    )
    return config


def test_list_and_validate(capsys):
    assert main(["list"]) == 0
    output = capsys.readouterr().out
    assert "double_integrator" in output
    assert "inverted_pendulum" in output
    assert "ppo" in output
    assert main(["validate", "--config", str(ROOT / "configs" / "demo.yaml")]) == 0
    output = capsys.readouterr().out
    assert "planned episodes: 840" in output


def test_run_cli_creates_episode_table(tmp_path, capsys):
    config = _write_tiny_config(tmp_path)
    out_dir = tmp_path / "out"
    assert main(["run", "--config", str(config), "--out", str(out_dir), "--no-report"]) == 0
    episodes = pd.read_csv(out_dir / "episodes.csv")
    assert len(episodes) == 1
    assert episodes.iloc[0]["policy"] == "pid"
    assert main(["run", "--config", str(config), "--out", str(out_dir), "--no-report"]) == 1
    assert main(["run", "--config", str(config), "--out", str(out_dir), "--no-report", "--overwrite"]) == 0
    captured = capsys.readouterr()
    assert "not empty" in captured.err
