"""VLA closed-loop robustness evaluation for SmolVLA on LIBERO (optional [vla] extra)."""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .. import __version__
from ..evaluation.aggregation import mean_ci95
from ..utils import dumps_json, ensure_dir, utc_now
from .perturbations import (
    LANGUAGE_MODES,
    ActionDelayBuffer,
    ImagePerturbation,
    parse_image_perturbation,
    perturb_action_noise,
    perturb_instruction,
    perturb_observation_images,
)


@dataclass(frozen=True)
class VLACondition:
    name: str
    language_mode: str = "none"
    image: ImagePerturbation = field(default_factory=ImagePerturbation)
    action_delay_steps: int = 0
    action_noise_std: float = 0.0

    def __post_init__(self) -> None:
        if self.language_mode not in LANGUAGE_MODES:
            raise ValueError(f"language_mode must be one of {LANGUAGE_MODES}")
        if self.action_delay_steps < 0:
            raise ValueError("action_delay_steps must be non-negative")
        if self.action_noise_std < 0 or not np.isfinite(self.action_noise_std):
            raise ValueError("action_noise_std must be finite and non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "language_mode": self.language_mode,
            "image": asdict(self.image),
            "action_delay_steps": int(self.action_delay_steps),
            "action_noise_std": float(self.action_noise_std),
        }


@dataclass
class VLARunConfig:
    name: str
    model_path: str
    task_suite: str = "libero_spatial"
    task_ids: list[int] = field(default_factory=lambda: [0])
    n_episodes: int = 1
    max_episode_steps: int = 280
    observation_height: int = 128
    observation_width: int = 128
    seed: int = 1000
    device: str = "cuda"
    conditions: list[VLACondition] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "model_path": self.model_path,
            "task_suite": self.task_suite,
            "task_ids": list(self.task_ids),
            "n_episodes": self.n_episodes,
            "max_episode_steps": self.max_episode_steps,
            "observation_height": self.observation_height,
            "observation_width": self.observation_width,
            "seed": self.seed,
            "device": self.device,
            "conditions": [c.to_dict() for c in self.conditions],
        }


def _condition_from_dict(data: dict[str, Any]) -> VLACondition:
    allowed = {"name", "language_mode", "image", "action_delay_steps", "action_noise_std"}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown condition fields: {sorted(unknown)}")
    return VLACondition(
        name=str(data.get("name", "clean")),
        language_mode=str(data.get("language_mode", "none")),
        image=parse_image_perturbation(data.get("image")),
        action_delay_steps=int(data.get("action_delay_steps", 0)),
        action_noise_std=float(data.get("action_noise_std", 0.0)),
    )


def load_vla_config(path: str | Path) -> VLARunConfig:
    source = Path(path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("VLA config must be a YAML mapping")
    allowed = {
        "name", "description", "model_path", "task_suite", "task_ids", "n_episodes",
        "max_episode_steps", "observation_height", "observation_width", "seed", "device",
        "conditions",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown VLA config fields: {sorted(unknown)}")
    if "model_path" not in raw:
        raise ValueError("VLA config requires 'model_path'")
    model_path = os.path.expanduser(os.path.expandvars(str(raw["model_path"])))
    task_ids = [int(t) for t in (raw.get("task_ids") or [0])]
    if not task_ids:
        raise ValueError("task_ids must not be empty")
    n_episodes = int(raw.get("n_episodes", 1))
    max_steps = int(raw.get("max_episode_steps", 280))
    height = int(raw.get("observation_height", 128))
    width = int(raw.get("observation_width", 128))
    if n_episodes < 1 or max_steps < 1 or height < 16 or width < 16:
        raise ValueError("n_episodes, max_episode_steps and observation sizes must be positive enough")
    raw_conditions = raw.get("conditions") or [{"name": "clean"}]
    conditions = [_condition_from_dict(dict(item)) for item in raw_conditions]
    if len({c.name for c in conditions}) != len(conditions):
        raise ValueError("condition names must be unique")
    return VLARunConfig(
        name=str(raw.get("name") or source.stem),
        description=str(raw.get("description") or ""),
        model_path=model_path,
        task_suite=str(raw.get("task_suite", "libero_spatial")),
        task_ids=task_ids,
        n_episodes=n_episodes,
        max_episode_steps=max_steps,
        observation_height=height,
        observation_width=width,
        seed=int(raw.get("seed", 1000)),
        device=str(raw.get("device", "cuda")),
        conditions=conditions,
    )


def _as_bool_series(series: pd.Series) -> np.ndarray:
    def convert(value: Any) -> float:
        if isinstance(value, (bool, np.bool_)):
            return float(value)
        if isinstance(value, (int, float, np.integer, np.floating)):
            return 1.0 if float(value) != 0.0 else 0.0
        return 1.0 if str(value).strip().lower() in {"true", "1", "yes"} else 0.0
    return series.map(convert).to_numpy(dtype=float)


def _wilson_interval(successes: float, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n < 1:
        return float("nan"), float("nan"), float("nan")
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


def summarize_vla_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        raise ValueError("no VLA evaluation rows to summarize")
    frame = pd.DataFrame(rows)
    output = []
    for condition, group in frame.groupby("condition", sort=False):
        successes = _as_bool_series(group["success"])
        n = int(len(group))
        n_success = float(successes.sum())
        rate, low, high = _wilson_interval(n_success, n)
        output.append(
            {
                "condition": condition,
                "n": n,
                "n_success": int(n_success),
                "success_rate": rate,
                "success_ci95_low": low,
                "success_ci95_high": high,
                "mean_steps": float(group["steps"].mean()),
                "mean_wall_time_s": float(group["wall_time_s"].mean()),
            }
        )
    return pd.DataFrame(output)


def regenerate_vla_outputs(run_dir: str | Path, config: VLARunConfig) -> pd.DataFrame:
    """Recompute summary, plot and HTML from ``vla_episodes.csv``."""
    run_path = Path(run_dir)
    episodes = pd.read_csv(run_path / "vla_episodes.csv")
    summary = summarize_vla_rows(episodes.to_dict("records"))
    summary.to_csv(run_path / "vla_summary.csv", index=False, encoding="utf-8")
    plot_path = _write_vla_plot(summary, run_path)
    manifest_path = run_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.setdefault("experiment", config.name)
    manifest.setdefault("description", config.description)
    manifest.setdefault("n_episodes", int(len(episodes)))
    manifest["rl_controlbench_version"] = __version__
    manifest["model_path"] = config.model_path
    manifest["device"] = config.device
    manifest.setdefault("model_load_s", 0.0)
    manifest["updated_utc"] = utc_now()
    manifest["outputs"] = {
        "episodes": "vla_episodes.csv",
        "summary": "vla_summary.csv",
        "plot": plot_path,
        "report": "report.html",
    }
    manifest_path.write_text(dumps_json(manifest), encoding="utf-8")
    _write_vla_html(run_path, config, summary, manifest, plot_path)
    return summary


def _to_policy_frame(canonical_obs: dict[str, np.ndarray], instruction: str, torch_module):
    frame: dict[str, Any] = {"task": instruction}
    for key, value in canonical_obs.items():
        array = np.asarray(value)
        if key.startswith("observation.images."):
            if array.ndim != 3 or array.shape[-1] != 3:
                raise ValueError(f"image {key!r} must be HWC RGB, got {array.shape}")
            frame[key] = torch_module.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)
        else:
            frame[key] = torch_module.from_numpy(np.asarray(array, dtype=np.float32))
    return frame


def _extract_action(action: Any, torch_module) -> np.ndarray:
    if torch_module.is_tensor(action):
        array = action.detach().cpu().numpy()
    elif isinstance(action, dict):
        value = action.get("action", next(iter(action.values())))
        array = value.detach().cpu().numpy() if torch_module.is_tensor(value) else np.asarray(value)
    else:
        array = np.asarray(action)
    result = np.asarray(array, dtype=float).reshape(-1)
    if not np.all(np.isfinite(result)):
        raise ValueError("VLA policy returned non-finite action")
    return result


def run_vla_benchmark(
    config: VLARunConfig, out_dir: str | Path, *, overwrite: bool = False
) -> dict[str, Any]:
    """Evaluate SmolVLA on LIBERO under configured conditions and write CSV/JSON/HTML."""
    run_dir = Path(out_dir)
    if run_dir.exists() and any(run_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory {run_dir} is not empty; pass --overwrite")
    run_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("ROBOSUITE_LOG_FILE", str(Path.home() / ".cache" / "robosuite.log"))
    try:
        import torch
        from libero.libero import benchmark
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.sim.integrations.libero import LiberoEnv, canonical_observation
    except ImportError as exc:  # pragma: no cover - optional heavy stack
        raise ImportError(
            "VLA dependencies are missing. Install extras with: pip install -e '.[vla]' "
            "(LeRobot + hf-libero/LIBERO + PyTorch CUDA)."
        ) from exc
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device={config.device!r} requested but CUDA is not available")
    device = torch.device(config.device)
    suites = benchmark.get_benchmark_dict()
    if config.task_suite not in suites:
        raise ValueError(f"Unknown LIBERO task suite {config.task_suite!r}; choose from {sorted(suites)}")
    suite = suites[config.task_suite]()
    for task_id in config.task_ids:
        if task_id < 0 or task_id >= len(suite.tasks):
            raise ValueError(f"task_id {task_id} out of range [0, {len(suite.tasks) - 1}]")

    model_path = Path(config.model_path).expanduser()
    load_started = time.time()
    policy = SmolVLAPolicy.from_pretrained(
        str(model_path), local_files_only=model_path.exists()
    ).to(device).eval()
    preprocess, postprocess = make_pre_post_processors(
        policy.config, str(model_path),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    model_load_s = time.time() - load_started

    rows: list[dict[str, Any]] = []
    for condition in config.conditions:
        for task_id in config.task_ids:
            task = suite.get_task(task_id)
            for episode in range(config.n_episodes):
                episode_seed = config.seed + task_id * 100_000 + episode
                env = LiberoEnv(
                    task_suite=suite, task_id=task_id, task_suite_name=config.task_suite,
                    obs_type="pixels_agent_pos",
                    camera_name="agentview_image,robot0_eye_in_hand_image",
                    observation_height=config.observation_height,
                    observation_width=config.observation_width,
                    episode_length=config.max_episode_steps,
                    episode_index=episode, hard_reset=True, init_states=True,
                )
                image_rng = np.random.default_rng(episode_seed + 17)
                action_rng = np.random.default_rng(episode_seed + 31)
                torch.manual_seed(episode_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(episode_seed)
                policy.reset()
                started = time.time()
                success = False
                steps = 0
                total_reward = 0.0
                max_abs_action = 0.0
                instruction = task.language
                perturbed = perturb_instruction(instruction, condition.language_mode)
                try:
                    raw_obs, _ = env.reset(seed=episode_seed)
                    buffer = ActionDelayBuffer(
                        condition.action_delay_steps, action_dim=env.action_space.shape[0]
                    )
                    while steps < config.max_episode_steps:
                        canonical = canonical_observation(raw_obs)
                        canonical = perturb_observation_images(canonical, condition.image, image_rng)
                        frame = _to_policy_frame(canonical, perturbed, torch)
                        batch = preprocess(frame)
                        with torch.inference_mode():
                            action = policy.select_action(batch)
                        raw_action = _extract_action(postprocess(action), torch)
                        delayed = buffer.push(raw_action)
                        applied = perturb_action_noise(
                            delayed, condition.action_noise_std, action_rng
                        ).astype(np.float32)
                        raw_obs, reward, terminated, truncated, step_info = env.step(applied)
                        steps += 1
                        total_reward += float(reward)
                        max_abs_action = max(max_abs_action, float(np.max(np.abs(applied))))
                        if step_info.get("is_success"):
                            success = True
                            break
                        if terminated or truncated:
                            break
                finally:
                    env.close()
                rows.append(
                    {
                        "condition": condition.name,
                        "task_suite": config.task_suite,
                        "task_id": task_id,
                        "task_name": task.name,
                        "episode": episode,
                        "seed": episode_seed,
                        "success": bool(success),
                        "steps": int(steps),
                        "wall_time_s": float(time.time() - started),
                        "episode_return": float(total_reward),
                        "max_abs_action": float(max_abs_action),
                        "language_mode": condition.language_mode,
                        "instruction": instruction,
                        "perturbed_instruction": perturbed,
                        "image_perturbation": dumps_json(asdict(condition.image), indent=None),
                        "action_delay_steps": condition.action_delay_steps,
                        "action_noise_std": condition.action_noise_std,
                        "observation_height": config.observation_height,
                        "observation_width": config.observation_width,
                    }
                )

    episodes = pd.DataFrame(rows)
    summary = summarize_vla_rows(rows)
    episodes.to_csv(run_dir / "vla_episodes.csv", index=False, encoding="utf-8")
    summary.to_csv(run_dir / "vla_summary.csv", index=False, encoding="utf-8")
    (run_dir / "config.resolved.json").write_text(dumps_json(config.to_dict()), encoding="utf-8")
    plot_path = _write_vla_plot(summary, run_dir)
    manifest = {
        "experiment": config.name,
        "description": config.description,
        "rl_controlbench_version": __version__,
        "created_utc": utc_now(),
        "model_path": str(config.model_path),
        "device": config.device,
        "model_load_s": round(model_load_s, 2),
        "n_episodes": int(len(rows)),
        "outputs": {"episodes": "vla_episodes.csv", "summary": "vla_summary.csv",
                    "plot": plot_path, "report": "report.html"},
    }
    (run_dir / "manifest.json").write_text(dumps_json(manifest), encoding="utf-8")
    _write_vla_html(run_dir, config, summary, manifest, plot_path)
    return {"run_dir": str(run_dir), "summary": summary, "episodes": episodes, "manifest": manifest}


def _write_vla_plot(summary: pd.DataFrame, run_dir: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = ensure_dir(run_dir / "plots")
    fig, ax = plt.subplots(figsize=(max(6.0, 1.4 * len(summary)), 3.8), layout="constrained")
    means = summary["success_rate"].to_numpy(dtype=float)
    lows = summary["success_ci95_low"].to_numpy(dtype=float)
    highs = summary["success_ci95_high"].to_numpy(dtype=float)
    errors = np.vstack([np.clip(means - lows, 0, None), np.clip(highs - means, 0, None)])
    x = np.arange(len(summary))
    bars = ax.bar(x, means, yerr=errors, capsize=3, color="#0072B2", width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["condition"], rotation=20 if len(summary) > 3 else 0, ha="right")
    ax.set_ylabel("Task success rate")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("VLA robustness conditions")
    ax.grid(axis="y", alpha=0.25)
    for rect, value in zip(bars, means):
        ax.annotate(f"{100 * value:.0f}%", (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    path = plot_dir / "vla_success_by_condition.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return "plots/vla_success_by_condition.png"


def _write_vla_html(
    run_dir: Path, config: VLARunConfig, summary: pd.DataFrame, manifest: dict, plot_path: str
) -> None:
    image_b64 = base64.b64encode((run_dir / plot_path).read_bytes()).decode("ascii")
    table = summary.to_html(index=False, border=0, float_format=lambda v: f"{v:.4g}")
    html_text = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>{config.name} - VLA robustness report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1f2933}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}}th,td{{border-bottom:1px solid #e4e7eb;padding:.4rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
</style></head><body><h1>VLA Robustness Evaluation</h1>
<p><strong>{config.name}</strong> · model <code>{config.model_path}</code> · device <code>{config.device}</code> ·
{manifest['n_episodes']} episodes · model load {manifest['model_load_s']} s</p>
<p>{config.description}</p>
<table><tr><th>Task suite</th><td>{config.task_suite}</td><th>Task ids</th><td>{config.task_ids}</td></tr></table>
<h2>Summary</h2>{table}<h2>Success rate</h2><img src="data:image/png;base64,{image_b64}" alt="VLA success">
<p>Per-episode data: <code>vla_episodes.csv</code>. Exact definitions of image/language/action perturbations are in <code>docs/vla_guide.md</code>.</p>
</body></html>"""
    (run_dir / "report.html").write_text(html_text, encoding="utf-8")
