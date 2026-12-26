"""Command-line entry point for RL-ControlBench."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .controllers import ALL_ALGORITHMS
from .envs import ENV_REGISTRY
from .evaluation.config import load_config
from .evaluation.outputs import regenerate_outputs
from .evaluation.runner import run_experiment


def _print_run_summary(result) -> None:
    outputs = result.manifest.get("outputs") or {}
    print(f"Run directory: {result.run_dir}")
    print(f"Episodes: {len(result.episodes)} | Summary rows: {len(result.summary)}")
    for name, rel in outputs.items():
        print(f"  {name}: {rel}")
    print("First evaluation groups:")
    columns = ["env", "policy", "condition", "sampling", "n_effective", "rmse_mean", "success_mean"]
    available = [c for c in columns if c in result.summary.columns]
    print(result.summary[available].head(8).to_string(index=False))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rlcb",
        description="RL-ControlBench: reproducible robustness evaluation for control policies.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List environments, algorithms and metrics")
    p_list.set_defaults(func=_cmd_list)

    p_validate = sub.add_parser("validate", help="Validate a YAML experiment configuration")
    p_validate.add_argument("--config", required=True, type=Path)
    p_validate.set_defaults(func=_cmd_validate)

    p_init = sub.add_parser("init-config", help="Copy bundled example YAML configs to a directory")
    p_init.add_argument("--out", type=Path, default=Path("configs"))
    p_init.add_argument("--overwrite", action="store_true")
    p_init.set_defaults(func=_cmd_init_config)

    p_run = sub.add_parser("run", help="Run an experiment from a YAML configuration")
    p_run.add_argument("--config", required=True, type=Path)
    p_run.add_argument("--out", type=Path, default=None)
    p_run.add_argument("--overwrite", action="store_true")
    p_run.add_argument("--no-report", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_quick = sub.add_parser("quickstart", help="Compare PID and LQR in 40 paired CPU episodes")
    p_quick.add_argument("--out", type=Path, default=Path("runs/quickstart"))
    p_quick.add_argument("--overwrite", action="store_true")
    p_quick.set_defaults(func=_cmd_quickstart)

    p_sens = sub.add_parser("sensitivity", help="Compare controller success across a two-factor grid")
    p_sens.add_argument("--config", type=Path, help="Two-factor grid YAML (default: mass vs delay)")
    p_sens.add_argument("--seeds", type=int, help="Number of starts from the first configured seed")
    p_sens.add_argument("--tolerances", type=float, nargs="+", help="Positive absolute tracking errors in plant units")
    p_sens.add_argument("--out", type=Path, default=Path("runs/sensitivity"))
    p_sens.add_argument("--overwrite", action="store_true")
    p_sens.set_defaults(func=_cmd_sensitivity)

    p_bound = sub.add_parser("boundary", help="Scan all delay steps and locate empirical failure boundaries")
    p_bound.add_argument("--out", type=Path, default=Path("runs/boundary"))
    p_bound.add_argument("--config", type=Path, help="Single-plant delay × parameter grid YAML")
    p_bound.add_argument("--seeds", type=int, help="Held-out starts, consecutive from first configured seed")
    p_bound.add_argument("--min-success", type=float, default=0.90, help="Target fraction in (0, 1]")
    p_bound.add_argument("--criterion", choices=["observed", "wilson"], default="observed")
    p_bound.add_argument("--max-delay-steps", type=int, help="Built-in grid only, inclusive (default 6)")
    p_bound.add_argument("--mass-factors", type=float, nargs="+", help="Built-in mass multipliers")
    p_bound.add_argument("--tolerance", type=float, help="Tracking tolerance in plant units")
    p_bound.add_argument("--tune-budget", type=int, help="Candidates per PID/LQR family (0–8, built-in 4, custom 0)")
    p_bound.add_argument("--tune-seeds", type=int, default=5, help="Disjoint calibration starts per cell")
    p_bound.set_defaults(func=_cmd_boundary)

    p_demo = sub.add_parser("demo", help="Run the built-in robustness demonstration")
    p_demo.add_argument("--out", type=Path, default=Path("runs/demo"))
    p_demo.add_argument("--seeds", type=int, default=5)
    p_demo.add_argument("--overwrite", action="store_true")
    p_demo.add_argument("--no-report", action="store_true")
    p_demo.set_defaults(func=_cmd_demo)

    p_report = sub.add_parser("report", help="Regenerate plots and reports from a saved run")
    p_report.add_argument("--run", required=True, type=Path)
    p_report.set_defaults(func=_cmd_report)

    p_sb3 = sub.add_parser("train-sb3", help="Train PPO/SAC/TD3/DDPG with Stable-Baselines3")
    p_sb3.add_argument("--algo", required=True, choices=["ppo", "sac", "td3", "ddpg"])
    p_sb3.add_argument("--env", default="double_integrator", choices=sorted(ENV_REGISTRY))
    p_sb3.add_argument("--timesteps", type=int, default=20000)
    p_sb3.add_argument("--seed", type=int, default=0)
    p_sb3.add_argument("--device", default="auto", help="PyTorch device: auto, cpu, cuda, cuda:0, ...")
    p_sb3.add_argument("--out", type=Path, default=None)
    p_sb3.add_argument("--env-kwargs", default="{}", help="JSON overrides for environment constructor")
    p_sb3.add_argument("--algo-kwargs", default="{}", help="JSON overrides for SB3 algorithm kwargs")
    p_sb3.set_defaults(func=_cmd_train_sb3)

    p_cem = sub.add_parser("train-cem", help="Train the lightweight tanh policy with CEM")
    p_cem.add_argument("--out", type=Path, default=Path("models/cem_double_integrator.npz"))
    p_cem.add_argument("--seeds", default="0,1,2")
    p_cem.add_argument("--generations", type=int, default=14)
    p_cem.add_argument("--population", type=int, default=48)
    p_cem.add_argument("--hidden", type=int, default=4)
    p_cem.add_argument("--targets", default="0.6,1.4")
    p_cem.add_argument("--delays", default="0,2,4")
    p_cem.set_defaults(func=_cmd_train_cem)

    p_serve = sub.add_parser("serve", help="Serve the FastAPI dashboard for saved runs")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--results", type=Path, default=Path("runs"))
    p_serve.set_defaults(func=_cmd_serve)

    p_vla = sub.add_parser("vla-eval", help="Evaluate a LeRobot VLA policy on LIBERO under perturbations")
    p_vla.add_argument("--config", required=True, type=Path)
    p_vla.add_argument("--out", type=Path, default=None)
    p_vla.add_argument("--task-ids", default=None, help="Comma-separated task ids overriding config.task_ids")
    p_vla.add_argument("--episodes", type=int, default=None, help="Override n_episodes for this shard")
    p_vla.add_argument("--episode-start", type=int, default=None, help="Override first episode/initial-state index")
    p_vla.add_argument("--task-suite", default=None, help="Override config.task_suite (e.g. libero_goal)")
    p_vla.add_argument("--max-steps", type=int, default=None, help="Override max_episode_steps")
    p_vla.add_argument("--action-steps", type=int, default=None, help="Override n_action_steps for fair chunking comparison")
    p_vla.add_argument("--seed", type=int, default=None, help="Override base evaluation seed in config")
    p_vla.add_argument("--name", default=None, help="Override experiment name in config/manifest")
    p_vla.add_argument("--model-path", default=None, help="Override model_path in config")
    p_vla.add_argument("--lora-path", default=None, help="Attach a trained LoRA policy adapter checkpoint")
    p_vla.add_argument("--overwrite", action="store_true")
    p_vla.set_defaults(func=_cmd_vla_eval)

    p_purifier = sub.add_parser(
        "train-vla-purifier",
        help="Train the lightweight CNN image purifier used by image_defense=cnn_purify",
    )
    p_purifier.add_argument("--task-suite", default="libero_goal")
    p_purifier.add_argument("--task-ids", default="0,4,7")
    p_purifier.add_argument("--episodes-per-task", type=int, default=6)
    p_purifier.add_argument("--steps-per-episode", type=int, default=12)
    p_purifier.add_argument("--height", type=int, default=128)
    p_purifier.add_argument("--width", type=int, default=128)
    p_purifier.add_argument("--steps", type=int, default=1200)
    p_purifier.add_argument("--batch-size", type=int, default=48)
    p_purifier.add_argument("--crop", type=int, default=64)
    p_purifier.add_argument("--hidden", type=int, default=24)
    p_purifier.add_argument(
        "--architecture", default="residual_conv3_v1", choices=["residual_conv3_v1", "resunet_v2"]
    )
    p_purifier.add_argument(
        "--profile", default="generic", choices=["generic", "eval_matched"]
    )
    p_purifier.add_argument("--cameras", default="agent", choices=["agent", "both"])
    p_purifier.add_argument("--lr", type=float, default=1e-3)
    p_purifier.add_argument("--seed", type=int, default=0)
    p_purifier.add_argument("--device", default="auto")
    p_purifier.add_argument("--out", type=Path, default=Path("models/vla_purifier.pt"))
    p_purifier.set_defaults(func=_cmd_train_vla_purifier)

    p_pdef = sub.add_parser(
        "train-vla-defense",
        help="Train a VLA image purifier against the frozen policy's action loss (policy-in-the-loop)",
    )
    p_pdef.add_argument("--model-path", required=True, type=Path)
    p_pdef.add_argument("--task-suite", default="libero_goal")
    p_pdef.add_argument("--task-ids", default="0,4,7")
    p_pdef.add_argument("--frames-per-task", type=int, default=40)
    p_pdef.add_argument("--steps-per-episode", type=int, default=8)
    p_pdef.add_argument("--steps", type=int, default=300)
    p_pdef.add_argument("--batch-size", type=int, default=4)
    p_pdef.add_argument("--hidden", type=int, default=24)
    p_pdef.add_argument(
        "--architecture", default="resunet_v2", choices=["residual_conv3_v1", "resunet_v2"]
    )
    p_pdef.add_argument("--lr", type=float, default=1e-3)
    p_pdef.add_argument("--seed", type=int, default=0)
    p_pdef.add_argument("--device", default="cuda")
    p_pdef.add_argument("--out", type=Path, default=Path("models/vla_purifier_policy.pt"))
    p_pdef.set_defaults(func=_cmd_train_vla_defense)

    p_plora = sub.add_parser(
        "train-vla-lora",
        help="Train a policy-weight LoRA adapter for a frozen VLA against perturbed observations",
    )
    p_plora.add_argument("--model-path", required=True, type=Path)
    p_plora.add_argument("--task-suite", default="libero_goal")
    p_plora.add_argument("--task-ids", default="0,4,7")
    p_plora.add_argument("--frames-per-task", type=int, default=40)
    p_plora.add_argument("--steps-per-episode", type=int, default=8)
    p_plora.add_argument("--steps", type=int, default=200)
    p_plora.add_argument("--batch-size", type=int, default=2)
    p_plora.add_argument("--rank", type=int, default=8)
    p_plora.add_argument("--alpha", type=float, default=16.0)
    p_plora.add_argument("--lr", type=float, default=2e-4)
    p_plora.add_argument("--corrupt-fraction", type=float, default=0.85)
    p_plora.add_argument("--random-patch-prob", type=float, default=0.5)
    p_plora.add_argument("--clean-weight", type=float, default=2.0)
    p_plora.add_argument("--corrupt-weight", type=float, default=1.0)
    p_plora.add_argument("--val-every", type=int, default=20)
    p_plora.add_argument("--max-clean-ratio", type=float, default=4.0)
    p_plora.add_argument("--clean-tol", type=float, default=5e-5)
    p_plora.add_argument("--grad-clip-norm", type=float, default=1.0)
    p_plora.add_argument("--clean-penalty-weight", type=float, default=0.0)
    p_plora.add_argument("--corrupt-views", type=int, default=1)
    p_plora.add_argument("--corruption-aggregation", choices=["mean", "max"], default="mean")
    p_plora.add_argument("--adversarial-steps", type=int, default=0)
    p_plora.add_argument("--adversarial-epsilon", type=float, default=8.0 / 255.0)
    p_plora.add_argument("--adversarial-lr", type=float, default=2.0 / 255.0)
    p_plora.add_argument("--adversarial-weight", type=float, default=1.0)
    p_plora.add_argument("--seed", type=int, default=0)
    p_plora.add_argument("--device", default="cuda")
    p_plora.add_argument("--out", type=Path, default=Path("models/vla_lora_adapter.pt"))
    p_plora.set_defaults(func=_cmd_train_vla_lora)

    p_vmerge = sub.add_parser("vla-merge", help="Merge sharded vla-eval outputs into one report")
    p_vmerge.add_argument("--inputs", nargs="+", required=True, type=Path)
    p_vmerge.add_argument("--out", required=True, type=Path)
    p_vmerge.add_argument("--config", type=Path, default=None)
    p_vmerge.add_argument("--overwrite", action="store_true")
    p_vmerge.set_defaults(func=_cmd_vla_merge)

    p_vcompare = sub.add_parser("vla-compare", help="Compare VLA results across multiple models")
    p_vcompare.add_argument("--inputs", nargs="+", required=True, type=Path)
    p_vcompare.add_argument("--labels", nargs="+", default=None)
    p_vcompare.add_argument("--out", required=True, type=Path)
    p_vcompare.add_argument("--overwrite", action="store_true")
    p_vcompare.set_defaults(func=_cmd_vla_compare)

    p_vscore = sub.add_parser("vla-scorecard", help="Build robustness scorecard for VLA runs")
    p_vscore.add_argument("--inputs", nargs="+", required=True, type=Path)
    p_vscore.add_argument("--labels", nargs="+", default=None)
    p_vscore.add_argument("--out", required=True, type=Path)
    p_vscore.add_argument("--clean-condition", default="clean", help="Name of the nominal condition")
    p_vscore.add_argument("--overwrite", action="store_true")
    p_vscore.set_defaults(func=_cmd_vla_scorecard)

    p_vpaired = sub.add_parser("vla-paired", help="Paired cluster-bootstrap comparison of two matched VLA runs")
    p_vpaired.add_argument("--inputs", nargs=2, required=True, type=Path, metavar=("RUN_A", "RUN_B"))
    p_vpaired.add_argument("--labels", nargs=2, default=None, metavar=("MODEL_A", "MODEL_B"))
    p_vpaired.add_argument("--out", required=True, type=Path)
    p_vpaired.add_argument("--resamples", type=int, default=2000)
    p_vpaired.add_argument("--seed", type=int, default=0)
    p_vpaired.add_argument("--overwrite", action="store_true")
    p_vpaired.set_defaults(func=_cmd_vla_paired)

    p_wm = sub.add_parser("train-world-model", help="Train learned-dynamics world-model baseline")
    p_wm.add_argument("--env", default="mujoco_inverted_pendulum")
    p_wm.add_argument("--episodes", type=int, default=80)
    p_wm.add_argument("--episode-steps", type=int, default=96)
    p_wm.add_argument("--epochs", type=int, default=30)
    p_wm.add_argument("--hidden", type=int, default=256)
    p_wm.add_argument("--ensemble-size", type=int, default=5)
    p_wm.add_argument("--seed", type=int, default=0)
    p_wm.add_argument("--device", default="auto")
    p_wm.add_argument("--out", type=Path, default=Path("models/world_model_mujoco_pendulum.pt"))
    p_wm.set_defaults(func=_cmd_train_world_model)

    p_wme = sub.add_parser("eval-world-model", help="Evaluate world-model rollout error under shifts")
    p_wme.add_argument("--model", type=Path, default=Path("models/world_model_mujoco_pendulum.pt"))
    p_wme.add_argument("--env", default="mujoco_inverted_pendulum")
    p_wme.add_argument("--out", type=Path, default=Path("runs/world-model-eval"))
    p_wme.add_argument("--episodes", type=int, default=8)
    p_wme.add_argument("--steps", type=int, default=80)
    p_wme.add_argument("--starts", type=int, default=10)
    p_wme.add_argument("--horizons", default="1,5,10,20")
    p_wme.add_argument("--seed", type=int, default=0)
    p_wme.add_argument("--device", default="auto")
    p_wme.add_argument("--overwrite", action="store_true")
    p_wme.set_defaults(func=_cmd_eval_world_model)

    p_wmp = sub.add_parser("train-world-model-policy", help="Train a policy inside the learned world model")
    p_wmp.add_argument("--world-model", type=Path, default=Path("models/world_model_mujoco_pendulum.pt"))
    p_wmp.add_argument("--out", type=Path, default=Path("models/world_model_policy_mujoco_pendulum.pt"))
    p_wmp.add_argument("--iterations", type=int, default=800)
    p_wmp.add_argument("--batch-size", type=int, default=256)
    p_wmp.add_argument("--horizon", type=int, default=32)
    p_wmp.add_argument("--hidden", type=int, default=64)
    p_wmp.add_argument("--lr", type=float, default=1e-3)
    p_wmp.add_argument("--seed", type=int, default=0)
    p_wmp.add_argument("--device", default="auto")
    p_wmp.set_defaults(func=_cmd_train_world_model_policy)

    p_hopper_policy = sub.add_parser("train-hopper-policy", help="Train a SAC policy on MuJoCo Hopper-v5")
    p_hopper_policy.add_argument("--timesteps", type=int, default=120000)
    p_hopper_policy.add_argument("--seed", type=int, default=0)
    p_hopper_policy.add_argument("--device", default="auto")
    p_hopper_policy.add_argument("--out", type=Path, default=Path("models/sac_hopper.zip"))
    p_hopper_policy.set_defaults(func=_cmd_train_hopper_policy)

    p_hopper_wm = sub.add_parser("train-hopper-world-model", help="Train a dynamics world model on Hopper trajectories")
    p_hopper_wm.add_argument("--policy", type=Path, default=Path("models/sac_hopper.zip"))
    p_hopper_wm.add_argument("--out", type=Path, default=Path("models/world_model_mujoco_hopper.pt"))
    p_hopper_wm.add_argument("--episodes", type=int, default=60)
    p_hopper_wm.add_argument("--steps", type=int, default=200)
    p_hopper_wm.add_argument("--epochs", type=int, default=30)
    p_hopper_wm.add_argument("--hidden", type=int, default=256)
    p_hopper_wm.add_argument("--ensemble-size", type=int, default=5)
    p_hopper_wm.add_argument("--batch-size", type=int, default=256)
    p_hopper_wm.add_argument("--lr", type=float, default=1e-3)
    p_hopper_wm.add_argument("--seed", type=int, default=0)
    p_hopper_wm.add_argument("--explore-std", type=float, default=0.1)
    p_hopper_wm.add_argument("--input-noise-std", type=float, default=0.0, help="Gaussian noise on normalized state inputs during world-model training")
    p_hopper_wm.add_argument("--state-noise-std", type=float, default=0.0, help="Raw-state Gaussian noise std for noise-augmented world-model training")
    p_hopper_wm.add_argument("--state-std-floor", type=float, default=1e-3, help="Minimum per-dimension state std for normalization")
    p_hopper_wm.add_argument("--device", default="auto")
    p_hopper_wm.set_defaults(func=_cmd_train_hopper_world_model)

    p_hopper_eval = sub.add_parser("eval-hopper", help="Evaluate Hopper world-model rollouts and policy robustness")
    p_hopper_eval.add_argument("--policy", type=Path, default=Path("models/sac_hopper.zip"))
    p_hopper_eval.add_argument("--world-model", type=Path, default=Path("models/world_model_mujoco_hopper.pt"))
    p_hopper_eval.add_argument("--out", type=Path, default=Path("runs/hopper-world-model"))
    p_hopper_eval.add_argument("--episodes", type=int, default=8)
    p_hopper_eval.add_argument("--steps", type=int, default=200)
    p_hopper_eval.add_argument("--starts", type=int, default=10)
    p_hopper_eval.add_argument("--horizons", default="1,5,10,20")
    p_hopper_eval.add_argument("--policy-episodes", type=int, default=5)
    p_hopper_eval.add_argument("--policy-steps", type=int, default=1000)
    p_hopper_eval.add_argument("--seed", type=int, default=0)
    p_hopper_eval.add_argument("--device", default="auto")
    p_hopper_eval.add_argument("--overwrite", action="store_true")
    p_hopper_eval.set_defaults(func=_cmd_eval_hopper)

    p_loco_policy = sub.add_parser("train-locomotion-policy", help="Train SAC on Hopper / Walker2d / Ant / Humanoid")
    p_loco_policy.add_argument("--env", default="hopper", choices=["hopper", "walker2d", "ant", "humanoid"])
    p_loco_policy.add_argument("--timesteps", type=int, default=80000)
    p_loco_policy.add_argument("--seed", type=int, default=0)
    p_loco_policy.add_argument("--device", default="auto")
    p_loco_policy.add_argument("--out", type=Path, default=None)
    p_loco_policy.set_defaults(func=_cmd_train_locomotion_policy)

    p_loco_wm = sub.add_parser("train-locomotion-world-model", help="Train a world model on Hopper / Walker2d / Ant / Humanoid")
    p_loco_wm.add_argument("--env", default="hopper", choices=["hopper", "walker2d", "ant", "humanoid"])
    p_loco_wm.add_argument("--policy", type=Path, required=True)
    p_loco_wm.add_argument("--out", type=Path, default=None)
    p_loco_wm.add_argument("--episodes", type=int, default=60)
    p_loco_wm.add_argument("--steps", type=int, default=200)
    p_loco_wm.add_argument("--epochs", type=int, default=30)
    p_loco_wm.add_argument("--hidden", type=int, default=256)
    p_loco_wm.add_argument("--ensemble-size", type=int, default=5)
    p_loco_wm.add_argument("--batch-size", type=int, default=256)
    p_loco_wm.add_argument("--lr", type=float, default=1e-3)
    p_loco_wm.add_argument("--seed", type=int, default=0)
    p_loco_wm.add_argument("--explore-std", type=float, default=0.1)
    p_loco_wm.add_argument("--input-noise-std", type=float, default=0.0, help="Gaussian noise on normalized state inputs during world-model training")
    p_loco_wm.add_argument("--state-noise-std", type=float, default=0.0, help="Raw-state Gaussian noise std for noise-augmented world-model training")
    p_loco_wm.add_argument("--state-std-floor", type=float, default=1e-3, help="Minimum per-dimension state std for normalization (raise to protect near-constant features)")
    p_loco_wm.add_argument("--device", default="auto")
    p_loco_wm.set_defaults(func=_cmd_train_locomotion_world_model)

    p_loco_eval = sub.add_parser("eval-locomotion", help="Evaluate a locomotion world model and policy under shifts")
    p_loco_eval.add_argument("--env", default="hopper", choices=["hopper", "walker2d", "ant", "humanoid"])
    p_loco_eval.add_argument("--policy", type=Path, required=True)
    p_loco_eval.add_argument("--world-model", type=Path, required=True)
    p_loco_eval.add_argument("--out", type=Path, default=None)
    p_loco_eval.add_argument("--episodes", type=int, default=8)
    p_loco_eval.add_argument("--steps", type=int, default=200)
    p_loco_eval.add_argument("--starts", type=int, default=10)
    p_loco_eval.add_argument("--horizons", default="1,5,10,20")
    p_loco_eval.add_argument("--policy-episodes", type=int, default=5)
    p_loco_eval.add_argument("--policy-steps", type=int, default=1000)
    p_loco_eval.add_argument("--seed", type=int, default=0)
    p_loco_eval.add_argument("--device", default="auto")
    p_loco_eval.add_argument("--overwrite", action="store_true")
    p_loco_eval.set_defaults(func=_cmd_eval_locomotion)
    return parser


def _cmd_list(args) -> int:
    from .evaluation.metrics import METRIC_SPECS

    print("Environments:")
    for env_id in sorted(ENV_REGISTRY):
        print(f"  - {env_id}")
    print("Algorithms: " + ", ".join(ALL_ALGORITHMS))
    print("Metrics: " + ", ".join(spec.name for spec in METRIC_SPECS))
    return 0


def _cmd_validate(args) -> int:
    config = load_config(args.config)
    applicable = 0
    for env in config.environments:
        for policy in config.policies:
            allowed = policy.get("envs")
            if allowed is None or env.name in allowed:
                applicable += 1
    print(
        f"Valid: {config.name} | {len(config.environments)} envs | "
        f"{len(config.conditions)} conditions | {len(config.seeds)} seeds | "
        f"{len(config.policies)} policies | planned episodes: "
        f"{applicable * len(config.conditions) * len(config.seeds)}"
    )
    return 0


def _cmd_init_config(args) -> int:
    from importlib import resources

    destination = Path(args.out)
    destination.mkdir(parents=True, exist_ok=True)
    templates = resources.files("rl_controlbench").joinpath("templates")
    written = 0
    for entry in sorted(templates.iterdir(), key=lambda item: item.name):
        if not entry.name.endswith((".yaml", ".yml")):
            continue
        target = destination / entry.name
        if target.exists() and not args.overwrite:
            print(f"Skip existing: {target}")
            continue
        target.write_text(entry.read_text(encoding="utf-8"), encoding="utf-8")
        written += 1
        print(f"Wrote: {target}")
    print(f"Example configs written: {written} -> {destination}")
    return 0


def _cmd_run(args) -> int:
    config = load_config(args.config)
    out_dir = args.out or (Path("runs") / config.name)
    result = run_experiment(
        config, out_dir, make_artifacts=not args.no_report, overwrite=args.overwrite
    )
    _print_run_summary(result)
    return 0


def _cmd_quickstart(args) -> int:
    from .presets import build_quickstart_config

    result = run_experiment(build_quickstart_config(), args.out, overwrite=args.overwrite)
    _print_run_summary(result)
    print(f"Open report: {(result.run_dir / 'report.html').resolve()}")
    return 0


def _cmd_sensitivity(args) -> int:
    path = args.config or Path(__file__).parent / "templates" / "sensitivity.yaml"
    config = load_config(path)
    if args.seeds is not None:
        if args.seeds < 1:
            raise ValueError("--seeds must be positive")
        start = config.seeds[0]
        config.seeds = list(range(start, start + args.seeds))
    if args.tolerances is not None:
        config.output["tolerances"] = args.tolerances
    config.output.setdefault("tolerances", [0.01, 0.02, 0.03, 0.05])
    config.output.setdefault("heatmap", True)
    if "html" not in config.output["formats"]:
        config.output["formats"].append("html")
    result = run_experiment(config, args.out, overwrite=args.overwrite)
    _print_run_summary(result)
    print(f"Open heatmap: {(result.run_dir / 'sensitivity.html').resolve()}")
    return 0


def _cmd_boundary(args) -> int:
    from .evaluation.boundary import run_boundary

    result = run_boundary(
        args.out, config_path=args.config, seeds=args.seeds, target=args.min_success,
        criterion=args.criterion, max_delay_steps=args.max_delay_steps, mass_factors=args.mass_factors,
        tolerance=args.tolerance, budget=args.tune_budget, tune_seeds=args.tune_seeds,
    )
    _print_run_summary(result)
    print(f"Open boundary report: {(result.run_dir / 'boundary.html').resolve()}")
    return 0


def _cmd_demo(args) -> int:
    from .presets import build_demo_config

    config = build_demo_config(seeds=args.seeds)
    result = run_experiment(
        config, args.out, make_artifacts=not args.no_report, overwrite=args.overwrite
    )
    _print_run_summary(result)
    return 0


def _cmd_report(args) -> int:
    manifest = regenerate_outputs(args.run)
    print(f"Regenerated outputs in {args.run}")
    for name, rel in (manifest.get("outputs") or {}).items():
        print(f"  {name}: {rel}")
    return 0


def _cmd_train_sb3(args) -> int:
    from .training import train_sb3

    out = train_sb3(
        args.algo,
        env_id=args.env,
        timesteps=args.timesteps,
        seed=args.seed,
        device=args.device,
        out_path=args.out,
        env_kwargs=json.loads(args.env_kwargs),
        algo_kwargs=json.loads(args.algo_kwargs),
    )
    print(f"Saved SB3 model: {out}")
    return 0


def _cmd_train_cem(args) -> int:
    from .training import save_cem_weights, train_cem_double_integrator

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    targets = tuple(float(v) for v in args.targets.split(",") if v.strip())
    delays = tuple(int(v) for v in args.delays.split(",") if v.strip())
    results = [
        train_cem_double_integrator(
            seed=seed, generations=args.generations, population=args.population,
            hidden=args.hidden, targets=targets, delays=delays,
        )
        for seed in seeds
    ]
    best = min(results, key=lambda item: item["training_cost"])
    out = save_cem_weights(best, args.out)
    print(
        f"Saved CEM weights: {out} | best seed {best['seed']} | "
        f"training cost {best['training_cost']:.5f}"
    )
    return 0


def _cmd_serve(args) -> int:
    import uvicorn

    from .web import create_app

    app = create_app(args.results)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_vla_eval(args) -> int:
    from .embodied import load_vla_config, run_vla_benchmark

    config = load_vla_config(args.config)
    if args.task_ids:
        config.task_ids = [int(x) for x in args.task_ids.split(",") if x.strip()]
    if args.episodes is not None:
        config.n_episodes = int(args.episodes)
    if args.episode_start is not None:
        config.episode_start = int(args.episode_start)
    if args.task_suite:
        config.task_suite = args.task_suite
    if args.max_steps is not None:
        config.max_episode_steps = int(args.max_steps)
    if args.action_steps is not None:
        config.action_steps = int(args.action_steps)
    if args.seed is not None:
        config.seed = int(args.seed)
    if args.name:
        config.name = args.name
    if args.model_path:
        config.model_path = os.path.expanduser(os.path.expandvars(args.model_path))
    if args.lora_path:
        config.lora_path = os.path.expanduser(os.path.expandvars(args.lora_path))
    out_dir = args.out or (Path("runs") / config.name)
    result = run_vla_benchmark(config, out_dir, overwrite=args.overwrite)
    print(f"Run directory: {result['run_dir']}")
    print(result["summary"].to_string(index=False))
    print(f"Report: {Path(result['run_dir']) / 'report.html'}")
    return 0


def _cmd_train_vla_purifier(args) -> int:
    from .embodied.vla_defense import collect_libero_frames, train_purifier_from_frames

    task_ids = tuple(int(x) for x in args.task_ids.split(",") if x.strip())
    frames = collect_libero_frames(
        args.task_suite, task_ids, episodes_per_task=args.episodes_per_task,
        steps_per_episode=args.steps_per_episode, height=args.height, width=args.width,
        seed=args.seed + 4321, cameras=args.cameras,
    )
    meta = train_purifier_from_frames(
        frames, args.out, steps=args.steps, batch_size=args.batch_size, crop=args.crop,
        hidden=args.hidden, architecture=args.architecture, profile=args.profile,
        learning_rate=args.lr, seed=args.seed, device=args.device,
    )
    print(
        f"Saved VLA purifier: {meta['out_path']} | frames {meta['frames']} | steps {meta['steps']} | "
        f"arch {meta['architecture']} | profile {meta['profile']} | "
        f"val MSE corrupt {meta['val_mse_corrupt']:.6g} -> purified {meta['val_mse_purified']:.6g} | "
        f"device {meta['device']} | {meta['seconds']}s"
    )
    return 0


def _cmd_train_vla_defense(args) -> int:
    from .embodied.vla_policy_defense import train_policy_loss_purifier

    task_ids = tuple(int(x) for x in args.task_ids.split(",") if x.strip())
    meta = train_policy_loss_purifier(
        args.model_path, args.out, task_suite=args.task_suite, task_ids=task_ids,
        frames_per_task=args.frames_per_task, steps_per_episode=args.steps_per_episode,
        steps=args.steps, batch_size=args.batch_size, hidden=args.hidden,
        architecture=args.architecture, learning_rate=args.lr, seed=args.seed,
        device=args.device,
    )
    print(
        f"Saved policy-loss VLA purifier: {meta['out_path']} | frames {meta['frames']} | steps {meta['steps']} | "
        f"arch {meta['architecture']} | val action MSE corrupt {meta['val_action_mse_corrupt']:.6g} -> "
        f"purified {meta['val_action_mse_purified']:.6g} | {meta['seconds']}s"
    )
    return 0


def _cmd_train_vla_lora(args) -> int:
    from .embodied.vla_lora_defense import train_lora_defense

    task_ids = tuple(int(x) for x in args.task_ids.split(",") if x.strip())
    meta = train_lora_defense(
        args.model_path, args.out, task_suite=args.task_suite, task_ids=task_ids,
        frames_per_task=args.frames_per_task, steps_per_episode=args.steps_per_episode,
        steps=args.steps, batch_size=args.batch_size, lora_rank=args.rank,
        lora_alpha=args.alpha, learning_rate=args.lr, seed=args.seed,
        device=args.device, corrupt_fraction=args.corrupt_fraction,
        random_patch_prob=args.random_patch_prob, clean_weight=args.clean_weight,
        corrupt_weight=args.corrupt_weight, val_eval_every=args.val_every,
        max_clean_ratio=args.max_clean_ratio, clean_tol=args.clean_tol,
        grad_clip_norm=args.grad_clip_norm, clean_penalty_weight=args.clean_penalty_weight,
        corrupt_views=args.corrupt_views, corruption_aggregation=args.corruption_aggregation,
        adversarial_steps=args.adversarial_steps, adversarial_epsilon=args.adversarial_epsilon,
        adversarial_lr=args.adversarial_lr, adversarial_weight=args.adversarial_weight,
    )
    print(
        f"Saved VLA LoRA adapter: {meta['out_path']} | modules {meta['selected_modules']} | "
        f"params {meta['lora_parameter_count']} | best step {meta['best_step']}/{meta['steps']} | "
        f"val corrupt MSE {meta['val_action_mse_corrupt_before']:.6g} -> "
        f"{meta['val_action_mse_corrupt_after']:.6g} | clean "
        f"{meta['val_action_mse_clean_before']:.6g} -> {meta['val_action_mse_clean_after']:.6g} | "
        f"{meta['seconds']}s"
    )
    return 0


def _cmd_vla_merge(args) -> int:
    from .embodied import load_vla_config, merge_vla_runs

    config = load_vla_config(args.config) if args.config else None
    result = merge_vla_runs(args.inputs, args.out, config=config, overwrite=args.overwrite)
    print(f"Merged run directory: {result['run_dir']}")
    print(result["summary"].to_string(index=False))
    print(f"Report: {Path(result['run_dir']) / 'report.html'}")
    return 0


def _cmd_vla_compare(args) -> int:
    from .embodied import compare_vla_runs

    if args.labels is not None and len(args.labels) != len(args.inputs):
        raise ValueError("--labels must be one-to-one with --inputs")
    result = compare_vla_runs(
        args.inputs, args.out, labels=args.labels, overwrite=args.overwrite
    )
    print(f"Comparison directory: {result['run_dir']}")
    print(result["comparison"].to_string(index=False))
    print(f"Report: {Path(result['run_dir']) / 'report.html'}")
    return 0


def _cmd_vla_scorecard(args) -> int:
    from .embodied import run_vla_scorecard

    if args.labels is not None and len(args.labels) != len(args.inputs):
        raise ValueError("--labels must be one-to-one with --inputs")
    result = run_vla_scorecard(
        args.inputs, args.out, labels=args.labels,
        clean_condition=args.clean_condition, overwrite=args.overwrite,
    )
    print(f"Scorecard directory: {result['run_dir']}")
    print(result["scorecard"].drop(columns=["run_dir"]).to_string(index=False))
    print(f"Report: {Path(result['run_dir']) / 'report.html'}")
    return 0


def _cmd_vla_paired(args) -> int:
    from .embodied import run_paired_vla_comparison

    if args.labels is not None and len(args.labels) != 2:
        raise ValueError("--labels requires exactly two names")
    result = run_paired_vla_comparison(
        args.inputs[0], args.inputs[1], args.out, labels=args.labels,
        n_resamples=args.resamples, seed=args.seed, overwrite=args.overwrite,
    )
    print(f"Paired comparison directory: {result['run_dir']}")
    print(result["summary"].drop(columns=["seed"]).to_string(index=False))
    print(result["by_condition"][["condition", "success_a", "success_b", "mean_diff", "diff_ci95_low", "diff_ci95_high", "perm_p_two_sided"]].to_string(index=False))
    print(f"Report: {Path(result['run_dir']) / 'report.html'}")
    return 0


def _cmd_train_world_model(args) -> int:
    from .embodied.world_model import WorldModelTrainingConfig, train_world_model

    config = WorldModelTrainingConfig(
        env_id=args.env, episodes=args.episodes, episode_steps=args.episode_steps,
        epochs=args.epochs, hidden=args.hidden, ensemble_size=args.ensemble_size,
        seed=args.seed, device=args.device,
    )
    meta = train_world_model(config, out_path=args.out)
    print(
        f"Saved world model: {meta['out_path']} | transitions {meta['n_transitions']} | "
        f"val_loss {meta['val_loss']:.6g} | collect {meta['collect_s']}s | total {meta['total_s']}s | "
        f"device {meta['device']}"
    )
    return 0


def _cmd_eval_world_model(args) -> int:
    from .embodied.world_model_eval import (
        WorldModelEvalConfig,
        default_conditions,
        run_world_model_evaluation,
    )

    horizons = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    config = WorldModelEvalConfig(
        model_path=str(args.model), env_id=args.env, n_episodes=args.episodes,
        episode_steps=args.steps, n_starts=args.starts, horizons=horizons,
        seed=args.seed, device=args.device, conditions=default_conditions(),
    )
    result = run_world_model_evaluation(config, args.out, overwrite=args.overwrite)
    print(f"Run directory: {result['run_dir']}")
    print(result["summary"].to_string(index=False))
    print(f"Report: {Path(result['run_dir']) / 'report.html'}")
    return 0


def _cmd_train_world_model_policy(args) -> int:
    from .embodied.world_model_policy import (
        WorldModelPolicyTrainingConfig,
        train_world_model_policy,
    )

    config = WorldModelPolicyTrainingConfig(
        world_model_path=str(args.world_model), iterations=args.iterations,
        batch_size=args.batch_size, horizon=args.horizon, hidden=args.hidden,
        learning_rate=args.lr, seed=args.seed, device=args.device,
    )
    meta = train_world_model_policy(config, out_path=args.out)
    print(
        f"Saved world-model policy: {meta['out_path']} | iterations {meta['iterations']} | "
        f"final_loss {meta['final_loss']:.4g} | seconds {meta['seconds']} | device {meta['device']}"
    )
    return 0


def _cmd_train_locomotion_policy(args) -> int:
    from .embodied.locomotion_world_model import train_locomotion_policy

    out = train_locomotion_policy(
        args.env, timesteps=args.timesteps, seed=args.seed, out_path=args.out, device=args.device
    )
    print(f"Saved {args.env} SAC policy: {out}")
    return 0


def _cmd_train_locomotion_world_model(args) -> int:
    from .embodied.locomotion_world_model import train_locomotion_world_model

    meta = train_locomotion_world_model(
        args.env, policy_path=args.policy, episodes=args.episodes, max_steps=args.steps,
        epochs=args.epochs, hidden=args.hidden, ensemble_size=args.ensemble_size,
        batch_size=args.batch_size, learning_rate=args.lr, seed=args.seed,
        device=args.device, out_path=args.out, action_explore_std=args.explore_std,
        input_noise_std=args.input_noise_std, state_noise_std=args.state_noise_std,
        state_std_floor=args.state_std_floor,
    )
    print(
        f"Saved {args.env} world model: {meta['out_path']} | transitions {meta['n_transitions']} | "
        f"val_loss {meta['val_loss']:.6g} | collect {meta['collect_s']}s | total {meta['total_s']}s | "
        f"device {meta['device']}"
    )
    return 0


def _cmd_eval_locomotion(args) -> int:
    from .embodied.locomotion_world_model import run_locomotion_benchmark

    horizons = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    result = run_locomotion_benchmark(
        args.env, policy_path=args.policy, world_model_path=args.world_model, out_dir=args.out,
        episodes=args.episodes, episode_steps=args.steps, starts=args.starts,
        horizons=horizons, policy_episodes=args.policy_episodes,
        policy_steps=args.policy_steps, seed=args.seed, device=args.device,
        overwrite=args.overwrite,
    )
    print(f"Run directory: {result['run_dir']}")
    print("Policy summary:")
    print(result["policy_summary"].to_string(index=False))
    print(f"Report: {Path(result['run_dir']) / 'report.html'}")
    return 0


def _cmd_train_hopper_policy(args) -> int:
    from .embodied.locomotion_world_model import train_sac_hopper

    out = train_sac_hopper(
        timesteps=args.timesteps, seed=args.seed, out_path=args.out, device=args.device
    )
    print(f"Saved Hopper SAC policy: {out}")
    return 0


def _cmd_train_hopper_world_model(args) -> int:
    from .embodied.locomotion_world_model import train_hopper_world_model

    meta = train_hopper_world_model(
        policy_path=args.policy, episodes=args.episodes, max_steps=args.steps,
        epochs=args.epochs, hidden=args.hidden, ensemble_size=args.ensemble_size,
        batch_size=args.batch_size, learning_rate=args.lr, seed=args.seed,
        device=args.device, out_path=args.out, action_explore_std=args.explore_std,
        input_noise_std=args.input_noise_std, state_noise_std=args.state_noise_std,
        state_std_floor=args.state_std_floor,
    )
    print(
        f"Saved Hopper world model: {meta['out_path']} | transitions {meta['n_transitions']} | "
        f"val_loss {meta['val_loss']:.6g} | collect {meta['collect_s']}s | total {meta['total_s']}s | "
        f"device {meta['device']}"
    )
    return 0


def _cmd_eval_hopper(args) -> int:
    from .embodied.locomotion_world_model import run_hopper_benchmark

    horizons = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    result = run_hopper_benchmark(
        policy_path=args.policy, world_model_path=args.world_model, out_dir=args.out,
        episodes=args.episodes, episode_steps=args.steps, starts=args.starts,
        horizons=horizons, policy_episodes=args.policy_episodes,
        policy_steps=args.policy_steps, seed=args.seed, device=args.device,
        overwrite=args.overwrite,
    )
    print(f"Run directory: {result['run_dir']}")
    print("Policy summary:")
    print(result["policy_summary"].to_string(index=False))
    print(f"Report: {Path(result['run_dir']) / 'report.html'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"rlcb: error: {exc}", file=sys.stderr)
        return 1
