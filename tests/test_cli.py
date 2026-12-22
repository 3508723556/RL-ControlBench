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


def test_vla_eval_seed_override(tmp_path, monkeypatch, capsys):
    import rl_controlbench.embodied as embodied
    import yaml

    config_path = tmp_path / "vla.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": "unit-vla",
                "model_path": "/tmp/dummy-policy",
                "task_suite": "libero_goal",
                "task_ids": [0],
                "n_episodes": 1,
                "conditions": [{"name": "clean"}],
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    def fake_run(config, out_dir, overwrite=False):
        captured["seed"] = config.seed
        captured["lora_path"] = config.lora_path
        captured["out"] = str(out_dir)
        return {"run_dir": str(out_dir), "summary": pd.DataFrame([{"condition": "clean", "n": 1, "n_success": 1}])}

    monkeypatch.setattr(embodied, "run_vla_benchmark", fake_run)
    out_dir = tmp_path / "out"
    assert main([
        "vla-eval", "--config", str(config_path), "--seed", "4242",
        "--lora-path", str(tmp_path / "adapter.pt"), "--out", str(out_dir),
    ]) == 0
    assert captured["seed"] == 4242
    assert captured["lora_path"].endswith("adapter.pt")
    assert captured["out"] == str(out_dir)
    assert "Run directory:" in capsys.readouterr().out


def test_train_vla_lora_cli_passes_clean_constraints(tmp_path, monkeypatch):
    import rl_controlbench.embodied.vla_lora_defense as lora

    captured = {}

    def fake_train(model_path, out_path, **kwargs):
        captured.update(kwargs)
        captured["out"] = str(out_path)
        return {
            "out_path": str(out_path), "selected_modules": 33, "lora_parameter_count": 237888,
            "best_step": 40, "steps": 100, "val_action_mse_corrupt_before": 0.1,
            "val_action_mse_corrupt_after": 0.09, "val_action_mse_clean_before": 0.0001,
            "val_action_mse_clean_after": 0.0002, "seconds": 1.0,
        }

    monkeypatch.setattr(lora, "train_lora_defense", fake_train)
    out = tmp_path / "adapter.pt"
    assert main([
        "train-vla-lora", "--model-path", "/tmp/model", "--task-ids", "1,2,5",
        "--clean-penalty-weight", "500", "--grad-clip-norm", "1.0",
        "--val-every", "10", "--clean-weight", "0.1", "--corrupt-views", "2",
        "--corruption-aggregation", "max", "--adversarial-steps", "2",
        "--adversarial-epsilon", "0.03", "--adversarial-lr", "0.008",
        "--adversarial-weight", "0.5", "--out", str(out),
    ]) == 0
    assert captured["task_ids"] == (1, 2, 5)
    assert captured["clean_penalty_weight"] == 500.0
    assert captured["grad_clip_norm"] == 1.0
    assert captured["val_eval_every"] == 10
    assert captured["clean_weight"] == 0.1
    assert captured["corrupt_views"] == 2
    assert captured["corruption_aggregation"] == "max"
    assert captured["adversarial_steps"] == 2
    assert captured["adversarial_epsilon"] == 0.03
    assert captured["adversarial_lr"] == 0.008
    assert captured["adversarial_weight"] == 0.5
    assert captured["out"] == str(out)


def test_init_config_writes_bundled_examples(tmp_path, capsys):
    target = tmp_path / "configs"
    assert main(["init-config", "--out", str(target)]) == 0
    assert (target / "demo.yaml").exists()
    assert (target / "vla_libero_plus.yaml").exists()
    assert (target / "vla_compound_adaptive.yaml").exists()
    assert (target / "vla_adaptive_iterative.yaml").exists()
    assert (target / "vla_defense.yaml").exists()
    assert (target / "vla_defense_v2.yaml").exists()
    assert (target / "vla_attack_scaling.yaml").exists()
    assert (target / "vla_defense_v3.yaml").exists()
    assert (target / "vla_gradient_attack.yaml").exists()
    assert (target / "vla_gradient_attack_plus.yaml").exists()
    assert (target / "vla_gradient_attack_v3_defended.yaml").exists()
    assert (target / "vla_gradient_attack_v3_defended_plus.yaml").exists()
    assert (target / "vla_compound_strength.yaml").exists()
    assert (target / "vla_operational_audit.yaml").exists()
    assert (target / "vla_lora_eval.yaml").exists()
    output = capsys.readouterr().out
    assert "Example configs written:" in output
    before = (target / "demo.yaml").read_text(encoding="utf-8")
    (target / "demo.yaml").write_text("custom", encoding="utf-8")
    assert main(["init-config", "--out", str(target)]) == 0
    assert (target / "demo.yaml").read_text(encoding="utf-8") == "custom"
    assert main(["init-config", "--out", str(target), "--overwrite"]) == 0
    assert (target / "demo.yaml").read_text(encoding="utf-8") == before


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
