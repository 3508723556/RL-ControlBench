"""VLA closed-loop robustness evaluation for LeRobot policies on LIBERO (optional [vla] extra)."""
from __future__ import annotations

import base64
import html as html_lib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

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
from .vla_defense import (
    IMAGE_DEFENSES,
    ActionSmoother,
    apply_image_defense,
    load_purifier,
)


@dataclass(frozen=True)
class VLACondition:
    name: str
    language_mode: str = "none"
    image: ImagePerturbation = field(default_factory=ImagePerturbation)
    action_delay_steps: int = 0
    action_noise_std: float = 0.0
    adaptive_patch: bool = False
    adaptive_patch_size: int = 24
    adaptive_patch_budget: int = 12
    adaptive_patch_method: str = "blackbox"
    adaptive_patch_steps: int = 30
    adaptive_patch_lr: float = 0.08
    adaptive_patch_candidates: int = 9
    adaptive_patch_linf: float = 0.0
    image_defense: str = "none"
    defense_model_path: str = ""
    action_ema: float = 0.0

    def __post_init__(self) -> None:
        if self.language_mode not in LANGUAGE_MODES:
            raise ValueError(f"language_mode must be one of {LANGUAGE_MODES}")
        if self.image_defense not in IMAGE_DEFENSES:
            raise ValueError(f"image_defense must be one of {IMAGE_DEFENSES}")
        if self.action_delay_steps < 0:
            raise ValueError("action_delay_steps must be non-negative")
        if self.action_noise_std < 0 or not np.isfinite(self.action_noise_std):
            raise ValueError("action_noise_std must be finite and non-negative")
        if self.adaptive_patch_size < 1 or self.adaptive_patch_budget < 1:
            raise ValueError("adaptive_patch_size and adaptive_patch_budget must be positive")
        if self.adaptive_patch_method not in ("blackbox", "gradient", "gradient_linf"):
            raise ValueError("adaptive_patch_method must be 'blackbox', 'gradient' or 'gradient_linf'")
        if not np.isfinite(self.adaptive_patch_linf) or not (0.0 <= self.adaptive_patch_linf <= 0.5):
            raise ValueError("adaptive_patch_linf must be finite and within [0, 0.5]")
        if self.adaptive_patch_steps < 1:
            raise ValueError("adaptive_patch_steps must be positive")
        if not np.isfinite(self.adaptive_patch_lr) or self.adaptive_patch_lr <= 0:
            raise ValueError("adaptive_patch_lr must be finite and positive")
        if not (1 <= int(self.adaptive_patch_candidates) <= 9):
            raise ValueError("adaptive_patch_candidates must be within [1, 9]")
        if not np.isfinite(self.action_ema) or not (0.0 <= self.action_ema < 1.0):
            raise ValueError("action_ema must be within [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "language_mode": self.language_mode,
            "image": asdict(self.image),
            "action_delay_steps": int(self.action_delay_steps),
            "action_noise_std": float(self.action_noise_std),
            "adaptive_patch": bool(self.adaptive_patch),
            "adaptive_patch_size": int(self.adaptive_patch_size),
            "adaptive_patch_budget": int(self.adaptive_patch_budget),
            "adaptive_patch_method": str(self.adaptive_patch_method),
            "adaptive_patch_steps": int(self.adaptive_patch_steps),
            "adaptive_patch_lr": float(self.adaptive_patch_lr),
            "adaptive_patch_candidates": int(self.adaptive_patch_candidates),
            "adaptive_patch_linf": float(self.adaptive_patch_linf),
            "image_defense": str(self.image_defense),
            "defense_model_path": str(self.defense_model_path),
            "action_ema": float(self.action_ema),
        }


@dataclass
class VLARunConfig:
    name: str
    model_path: str
    task_suite: str = "libero_spatial"
    task_ids: list[int] = field(default_factory=lambda: [0])
    n_episodes: int = 1
    episode_start: int = 0
    max_episode_steps: int = 280
    action_steps: int | None = None
    observation_height: int = 128
    observation_width: int = 128
    seed: int = 1000
    device: str = "cuda"
    conditions: list[VLACondition] = field(default_factory=list)
    lora_path: str | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "model_path": self.model_path,
            "lora_path": self.lora_path,
            "task_suite": self.task_suite,
            "task_ids": list(self.task_ids),
            "n_episodes": self.n_episodes,
            "episode_start": self.episode_start,
            "max_episode_steps": self.max_episode_steps,
            "action_steps": self.action_steps,
            "observation_height": self.observation_height,
            "observation_width": self.observation_width,
            "seed": self.seed,
            "device": self.device,
            "conditions": [c.to_dict() for c in self.conditions],
        }


def _condition_from_dict(data: dict[str, Any]) -> VLACondition:
    allowed = {
        "name", "language_mode", "image", "action_delay_steps", "action_noise_std",
        "adaptive_patch", "adaptive_patch_size", "adaptive_patch_budget",
        "adaptive_patch_method", "adaptive_patch_steps", "adaptive_patch_lr",
        "adaptive_patch_candidates", "adaptive_patch_linf",
        "image_defense", "defense_model_path", "action_ema",
    }
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown condition fields: {sorted(unknown)}")
    return VLACondition(
        name=str(data.get("name", "clean")),
        language_mode=str(data.get("language_mode", "none")),
        image=parse_image_perturbation(data.get("image")),
        action_delay_steps=int(data.get("action_delay_steps", 0)),
        action_noise_std=float(data.get("action_noise_std", 0.0)),
        adaptive_patch=bool(data.get("adaptive_patch", False)),
        adaptive_patch_size=int(data.get("adaptive_patch_size", 24)),
        adaptive_patch_budget=int(data.get("adaptive_patch_budget", 12)),
        adaptive_patch_method=str(data.get("adaptive_patch_method", "blackbox")),
        adaptive_patch_steps=int(data.get("adaptive_patch_steps", 30)),
        adaptive_patch_lr=float(data.get("adaptive_patch_lr", 0.08)),
        adaptive_patch_candidates=int(data.get("adaptive_patch_candidates", 9)),
        adaptive_patch_linf=float(data.get("adaptive_patch_linf", 0.0)),
        image_defense=str(data.get("image_defense", "none")),
        defense_model_path=str(data.get("defense_model_path", "")),
        action_ema=float(data.get("action_ema", 0.0)),
    )


def load_vla_config(path: str | Path) -> VLARunConfig:
    source = Path(path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("VLA config must be a YAML mapping")
    allowed = {
        "name", "description", "model_path", "lora_path", "task_suite", "task_ids", "n_episodes",
        "episode_start", "max_episode_steps", "action_steps", "observation_height",
        "observation_width", "seed", "device", "conditions",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown VLA config fields: {sorted(unknown)}")
    if "model_path" not in raw:
        raise ValueError("VLA config requires 'model_path'")
    model_path = os.path.expanduser(os.path.expandvars(str(raw["model_path"])))
    raw_lora = raw.get("lora_path")
    lora_path = os.path.expanduser(os.path.expandvars(str(raw_lora))) if raw_lora else None
    task_ids = [int(t) for t in (raw.get("task_ids") or [0])]
    if not task_ids:
        raise ValueError("task_ids must not be empty")
    n_episodes = int(raw.get("n_episodes", 1))
    episode_start = int(raw.get("episode_start", 0))
    max_steps = int(raw.get("max_episode_steps", 280))
    action_steps = raw.get("action_steps")
    action_steps = int(action_steps) if action_steps is not None else None
    height = int(raw.get("observation_height", 128))
    width = int(raw.get("observation_width", 128))
    if n_episodes < 1 or episode_start < 0 or max_steps < 1 or height < 16 or width < 16:
        raise ValueError("n_episodes, max_episode_steps and observation sizes must be positive enough; episode_start >= 0")
    if action_steps is not None and action_steps < 1:
        raise ValueError("action_steps must be positive when provided")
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
        episode_start=episode_start,
        max_episode_steps=max_steps,
        action_steps=action_steps,
        observation_height=height,
        observation_width=width,
        seed=int(raw.get("seed", 1000)),
        device=str(raw.get("device", "cuda")),
        conditions=conditions,
        lora_path=lora_path,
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


def summarize_vla_by_task(rows: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """Aggregate VLA episodes by (condition, task_id) for multi-task analysis."""
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("no VLA evaluation rows to summarize")
    if "task_id" not in frame.columns:
        raise ValueError("episode table must contain task_id for per-task summary")
    columns = [
        "condition", "task_id", "task_name", "n", "n_success", "success_rate",
        "success_ci95_low", "success_ci95_high", "mean_steps", "mean_wall_time_s",
    ]
    condition_order = list(dict.fromkeys(frame["condition"].astype(str).tolist()))
    output: list[dict[str, Any]] = []
    for condition in condition_order:
        subset = frame[frame["condition"].astype(str) == condition]
        for task_id in sorted(subset["task_id"].astype(int).unique().tolist()):
            group = subset[subset["task_id"].astype(int) == task_id]
            successes = _as_bool_series(group["success"])
            n = int(len(group))
            n_success = float(successes.sum())
            rate, low, high = _wilson_interval(n_success, n)
            task_name = str(group["task_name"].iloc[0]) if "task_name" in group.columns else f"task_{task_id}"
            output.append(
                {
                    "condition": condition,
                    "task_id": int(task_id),
                    "task_name": task_name,
                    "n": n,
                    "n_success": int(n_success),
                    "success_rate": rate,
                    "success_ci95_low": low,
                    "success_ci95_high": high,
                    "mean_steps": float(group["steps"].mean()),
                    "mean_wall_time_s": float(group["wall_time_s"].mean()),
                }
            )
    return pd.DataFrame(output, columns=columns)


def regenerate_vla_outputs(run_dir: str | Path, config: VLARunConfig) -> pd.DataFrame:
    """Recompute summary, task breakdown, plots and HTML from ``vla_episodes.csv``."""
    run_path = Path(run_dir)
    episodes = pd.read_csv(run_path / "vla_episodes.csv")
    if "task_id" in episodes.columns and not episodes.empty:
        config.task_ids = sorted(int(t) for t in episodes["task_id"].unique())
    if "episode" in episodes.columns and not episodes.empty:
        config.episode_start = int(episodes["episode"].min())
        config.n_episodes = int(episodes.groupby("task_id")["episode"].nunique().max())
    summary = summarize_vla_rows(episodes.to_dict("records"))
    task_summary = summarize_vla_by_task(episodes)
    (run_path / "config.resolved.json").write_text(dumps_json(config.to_dict()), encoding="utf-8")
    summary.to_csv(run_path / "vla_summary.csv", index=False, encoding="utf-8")
    task_summary.to_csv(run_path / "vla_task_summary.csv", index=False, encoding="utf-8")
    plot_path = _write_vla_plot(summary, run_path)
    task_plot_path = _write_vla_task_plot(task_summary, run_path)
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
        "task_summary": "vla_task_summary.csv",
        "plot": plot_path,
        "task_plot": task_plot_path,
        "report": "report.html",
    }
    manifest_path.write_text(dumps_json(manifest), encoding="utf-8")
    _write_vla_html(run_path, config, summary, manifest, plot_path, task_summary, task_plot_path)
    return summary


def _to_policy_frame(canonical_obs: dict[str, np.ndarray], instruction: str, torch_module):
    frame: dict[str, Any] = {"task": instruction}
    for key, value in canonical_obs.items():
        array = np.asarray(value)
        if key.startswith("observation.images."):
            if array.ndim != 3 or array.shape[-1] != 3:
                raise ValueError(f"image {key!r} must be HWC RGB, got {array.shape}")
            # LeRobot policies expect float images in [0, 1]. SmolVLA rescales uint8
            # internally, but pi0 does not, so normalizing here makes the input contract
            # consistent across architectures.
            frame[key] = (
                torch_module.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).permute(2, 0, 1)
                / 255.0
            )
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


def summarize_action_telemetry(
    applied_actions: Sequence[np.ndarray],
    policy_forward_times_s: Sequence[float],
    *,
    saturation_threshold: float = 0.99,
) -> dict[str, float]:
    """Summarize action smoothness, saturation and per-step policy latency.

    ``applied_actions`` are the clipped actions actually sent to the environment
    after noise/delay/smoothing. Action-delta L2 measures step-to-step action
    variation (lower is smoother) and saturation is the fraction of action
    dimensions at or beyond ``saturation_threshold`` in absolute value.
    """
    if applied_actions:
        actions = np.asarray(applied_actions, dtype=np.float64).reshape(len(applied_actions), -1)
        action_l2 = np.linalg.norm(actions, axis=1)
        delta_l2 = np.linalg.norm(np.diff(actions, axis=0), axis=1) if len(actions) > 1 else np.zeros(1)
        mean_action_l2 = float(np.mean(action_l2))
        mean_action_delta_l2 = float(np.mean(delta_l2)) if len(actions) > 1 else 0.0
        saturation_frac = float(np.mean(np.abs(actions) >= float(saturation_threshold)))
    else:
        mean_action_l2 = float("nan")
        mean_action_delta_l2 = float("nan")
        saturation_frac = float("nan")
    if policy_forward_times_s:
        times_ms = 1000.0 * np.asarray(policy_forward_times_s, dtype=np.float64)
        step_mean = float(np.mean(times_ms))
        step_p50 = float(np.percentile(times_ms, 50))
        step_p95 = float(np.percentile(times_ms, 95))
    else:
        step_mean = step_p50 = step_p95 = float("nan")
    return {
        "mean_action_l2": mean_action_l2,
        "mean_action_delta_l2": mean_action_delta_l2,
        "action_saturation_frac": saturation_frac,
        "policy_step_ms_mean": step_mean,
        "policy_step_ms_p50": step_p50,
        "policy_step_ms_p95": step_p95,
    }


def _camera_rename_map(
    image_keys: list[str],
    existing: dict[str, str] | None = None,
    canonical_keys: tuple[str, ...] = ("observation.images.image", "observation.images.image2"),
) -> dict[str, str]:
    """Map canonical LIBERO camera keys to a policy's expected image feature names."""
    rename_map = dict(existing or {})
    image_key_set = set(image_keys)
    targets = [key for key in image_keys if "empty_camera" not in key]
    for source, target in zip(canonical_keys, targets):
        if source not in image_key_set:
            rename_map[source] = target
    return rename_map


def _preprocessor_rename_map(model_path: Path) -> dict[str, str]:
    path = model_path / "policy_preprocessor.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    for step in data.get("steps", []):
        if step.get("registry_name") == "rename_observations_processor":
            value = step.get("config", {}).get("rename_map") or {}
            return {str(k): str(v) for k, v in value.items()}
    return {}


def _policy_image_keys(policy) -> list[str]:
    features = getattr(policy.config, "image_features", None)
    if isinstance(features, dict):
        return [str(key) for key in features]
    input_features = getattr(policy.config, "input_features", None) or {}
    keys: list[str] = []
    for key, feature in input_features.items():
        feature_type = getattr(feature, "type", None)
        type_value = str(getattr(feature_type, "value", feature_type)).lower()
        if "visual" in type_value or str(key).startswith("observation.images."):
            keys.append(str(key))
    return keys


ADAPTIVE_PATCH_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0), (255, 255, 255), (255, 0, 0),
    (0, 0, 255), (0, 255, 0), (255, 255, 0),
)


def _adaptive_patch_candidates(
    height: int, width: int, size: int, budget: int
) -> list[dict[str, Any]]:
    """Deterministic black-box patch candidate set: five locations x color choices."""
    patch_size = max(1, min(int(size), int(height), int(width)))
    positions = [
        (0, 0),
        (int(width) - patch_size, 0),
        (0, int(height) - patch_size),
        (int(width) - patch_size, int(height) - patch_size),
        ((int(width) - patch_size) // 2, (int(height) - patch_size) // 2),
    ]
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[int, int, tuple[int, int, int]]] = set()
    for color in ADAPTIVE_PATCH_COLORS:
        for x, y in positions:
            key = (int(x), int(y), tuple(int(c) for c in color))
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                {"x": int(x), "y": int(y), "size": int(patch_size), "color": list(color)}
            )
            if len(candidates) >= int(budget):
                return candidates
    return candidates


def _apply_adaptive_patch(
    observation: dict[str, np.ndarray], patch: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Overlay a square patch, apply a per-camera full-image delta, or set full images."""
    result = dict(observation)
    if patch.get("delta_b64"):
        size = int(patch["size"])
        for key, encoded in patch["delta_b64"].items():
            if key not in result:
                continue
            raw = base64.b64decode(str(encoded))
            delta = np.frombuffer(raw, dtype=np.int8).reshape(size, size, 3).astype(np.int16)
            array = np.asarray(result[key]).astype(np.int16)
            if array.shape[:2] != (size, size):
                continue
            result[key] = np.clip(array + delta, 0, 255).astype(np.uint8)
        return result
    if patch.get("per_camera_pixels_b64"):
        size = int(patch["size"])
        for key, encoded in patch["per_camera_pixels_b64"].items():
            if key not in result:
                continue
            raw = base64.b64decode(str(encoded))
            result[key] = np.frombuffer(raw, dtype=np.uint8).reshape(size, size, 3).copy()
        return result
    size = int(patch["size"])
    x, y = int(patch["x"]), int(patch["y"])
    pixels = None
    if patch.get("pixels_b64"):
        raw = base64.b64decode(str(patch["pixels_b64"]))
        pixels = np.frombuffer(raw, dtype=np.uint8).reshape(size, size, 3)
    else:
        color = np.asarray(patch["color"], dtype=np.uint8).reshape(3)
    for key, value in observation.items():
        if not key.startswith("observation.images."):
            continue
        array = np.array(value, copy=True)
        if array.ndim != 3 or array.shape[-1] != 3:
            continue
        height, width = array.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + size), min(height, y + size)
        if x1 > x0 and y1 > y0:
            if pixels is not None:
                array[y0:y1, x0:x1, :] = pixels[: y1 - y0, : x1 - x0]
            else:
                array[y0:y1, x0:x1, :] = color
        result[key] = array
    return result


def _mutate_adaptive_patch(
    patch: dict[str, Any],
    height: int,
    width: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Local random mutation around the current best patch for iterative black-box search."""
    size = int(patch["size"])
    x = int(np.clip(int(patch["x"]) + int(rng.integers(-12, 13)), 0, max(0, width - size)))
    y = int(np.clip(int(patch["y"]) + int(rng.integers(-12, 13)), 0, max(0, height - size)))
    color = [int(np.clip(int(c) + int(rng.integers(-80, 81)), 0, 255)) for c in patch["color"]]
    return {"x": x, "y": y, "size": size, "color": color}


def _first_policy_action(
    policy, preprocess, postprocess, frame: dict[str, Any], torch_module, seed: int
) -> np.ndarray:
    """One deterministic policy query used for black-box adaptive patch selection."""
    policy.reset()
    torch_module.manual_seed(int(seed))
    if torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(int(seed))
    batch = preprocess(frame)
    with torch_module.inference_mode():
        action = policy.select_action(batch)
    return _extract_action(postprocess(action), torch_module)


def _gradient_patch_positions(height: int, width: int, size: int) -> list[tuple[int, int]]:
    """Candidate patch locations ordered as four corners, center, then edge midpoints."""
    patch = max(1, min(int(size), int(height), int(width)))
    ys = sorted({0, (int(height) - patch) // 2, int(height) - patch})
    xs = sorted({0, (int(width) - patch) // 2, int(width) - patch})
    ordered = [
        (0, 0), (0, int(width) - patch), (int(height) - patch, 0),
        (int(height) - patch, int(width) - patch), ((int(height) - patch) // 2, (int(width) - patch) // 2),
        (0, (int(width) - patch) // 2), ((int(height) - patch) // 2, 0),
        ((int(height) - patch) // 2, int(width) - patch),
        (int(height) - patch, (int(width) - patch) // 2),
    ]
    positions: list[tuple[int, int]] = []
    for y in ys:
        for x in xs:
            if (y, x) not in positions:
                positions.append((int(y), int(x)))
    return [pos for pos in ordered if pos in positions] + [pos for pos in positions if pos not in ordered]


def _gradient_adaptive_patch(
    policy,
    preprocess,
    canonical_init: dict[str, np.ndarray],
    instruction: str,
    torch_module,
    *,
    size: int,
    steps: int,
    learning_rate: float,
    seed: int,
    candidates: int = 9,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """White-box sign-PGD patch attack through a differentiable policy's action chunk."""
    if not hasattr(policy, "_get_action_chunk"):
        raise RuntimeError(
            "gradient adaptive patch requires a policy exposing _get_action_chunk (e.g. SmolVLA)"
        )
    functional = torch_module.nn.functional
    policy.reset()
    policy.eval()
    with torch_module.no_grad():
        frame = _to_policy_frame(canonical_init, instruction, torch_module)
        clean_batch = preprocess(frame)
    image_keys = [
        key for key, value in clean_batch.items()
        if key.startswith("observation.images.") and torch_module.is_tensor(value)
        and value.ndim == 4 and "empty" not in key
    ]
    if not image_keys:
        raise RuntimeError("preprocessed batch has no image tensors for gradient attack")
    reference_image = clean_batch[image_keys[0]]
    height, width = int(reference_image.shape[-2]), int(reference_image.shape[-1])
    patch_size = max(1, min(int(size), height, width))
    positions = _gradient_patch_positions(height, width, patch_size)
    positions = positions[: max(1, min(int(candidates), len(positions)))]
    batch_size = len(positions)
    device = reference_image.device
    generator = torch_module.Generator(device=device)
    generator.manual_seed(int(seed) % (2**63))
    chunk_size = int(getattr(policy.config, "chunk_size", 50))
    max_action_dim = int(getattr(policy.config, "max_action_dim", 32))
    n_action_steps = int(getattr(policy.config, "n_action_steps", 10) or 10)
    noise = torch_module.randn((1, chunk_size, max_action_dim), generator=generator, device=device)
    with torch_module.no_grad():
        clean_action = policy._get_action_chunk(clean_batch, noise=noise)
    action_dim = int(clean_action.shape[-1])
    n_eval_steps = max(1, min(n_action_steps, int(clean_action.shape[1])))
    reference = clean_action[:, :n_eval_steps, :action_dim].detach()
    reference_expanded = reference.expand(batch_size, -1, -1)

    template: dict[str, Any] = {}
    for key, value in clean_batch.items():
        if torch_module.is_tensor(value):
            if value.ndim >= 1 and value.shape[0] == 1:
                template[key] = value.detach().expand(batch_size, *value.shape[1:]).clone()
            else:
                template[key] = value.detach().clone()
        else:
            template[key] = value
    mask_parts = []
    ones = torch_module.ones((1, 1, patch_size, patch_size), device=device)
    for y, x in positions:
        mask_parts.append(functional.pad(ones, (x, width - patch_size - x, y, height - patch_size - y)))
    mask_full = torch_module.cat(mask_parts, dim=0)
    base_images = {
        key: template[key].detach().expand(batch_size, *template[key].shape[1:]).clone()
        for key in image_keys
    }

    def _forward_with_patch(patch_tensor):
        padded = []
        for index, (y, x) in enumerate(positions):
            padded.append(
                functional.pad(
                    patch_tensor[index : index + 1],
                    (x, width - patch_size - x, y, height - patch_size - y),
                )
            )
        patch_full = torch_module.cat(padded, dim=0)
        attacked = dict(template)
        for key in image_keys:
            attacked[key] = base_images[key] * (1.0 - mask_full) + patch_full
        actions = policy._get_action_chunk(
            attacked, noise=noise.expand(batch_size, -1, -1)
        )
        return actions[:, :n_eval_steps, :action_dim]

    torch_module.manual_seed(int(seed))
    patch = torch_module.rand(
        (batch_size, 3, patch_size, patch_size), device=device, dtype=torch_module.float32
    )
    patch.requires_grad_(True)
    for _ in range(int(steps)):
        actions = _forward_with_patch(patch)
        diff = actions - reference_expanded
        scores = (diff ** 2).sum(dim=(1, 2))
        (-scores.sum()).backward()
        with torch_module.no_grad():
            grad = patch.grad
            if grad is None:
                break
            patch.add_(float(learning_rate) * torch_module.sign(grad))
            patch.clamp_(0.0, 1.0)
            patch.grad = None
    with torch_module.no_grad():
        actions = _forward_with_patch(patch)
        diff = actions - reference_expanded
        scores = (diff ** 2).sum(dim=(1, 2))
        first_shift = torch_module.linalg.vector_norm(diff[:, 0, :], dim=-1)
        best_index = int(torch_module.argmax(scores).item())
        chunk_l2 = float(torch_module.sqrt(scores[best_index]).item())
        first_l2 = float(first_shift[best_index].item())
        best_pixels = patch[best_index].detach().cpu().numpy().transpose(1, 2, 0)
    pixels = np.clip(np.rint(best_pixels * 255.0), 0, 255).astype(np.uint8)
    y, x = positions[best_index]
    chosen = {
        "x": int(x),
        "y": int(y),
        "size": int(patch_size),
        "pixels_b64": base64.b64encode(pixels.tobytes()).decode("ascii"),
    }
    meta = {
        "chosen": chosen,
        "method": "gradient",
        "objective": "first_chunk_action_mse",
        "queries": int(steps) * batch_size,
        "gradient_steps": int(steps),
        "candidates": int(batch_size),
        "learning_rate": float(learning_rate),
        "action_shift_l2": round(first_l2, 6),
        "chunk_shift_l2": round(chunk_l2, 6),
    }
    return chosen, meta


def _gradient_linf_attack(
    policy,
    preprocess,
    canonical_init: dict[str, np.ndarray],
    instruction: str,
    torch_module,
    *,
    epsilon: float,
    steps: int,
    learning_rate: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Full-image l_inf sign-PGD attack through the frozen policy action chunk."""
    if not hasattr(policy, "_get_action_chunk"):
        raise RuntimeError(
            "gradient_linf attack requires a policy exposing _get_action_chunk (e.g. SmolVLA)"
        )
    if epsilon < 0 or learning_rate <= 0 or steps < 1:
        raise ValueError("gradient_linf requires epsilon >= 0, learning_rate > 0 and steps >= 1")
    policy.reset()
    policy.eval()
    with torch_module.no_grad():
        frame = _to_policy_frame(canonical_init, instruction, torch_module)
        clean_batch = preprocess(frame)
    image_keys = [
        key for key, value in clean_batch.items()
        if key.startswith("observation.images.") and torch_module.is_tensor(value)
        and value.ndim == 4 and "empty" not in key
    ]
    if not image_keys:
        raise RuntimeError("preprocessed batch has no image tensors for gradient_linf attack")
    device = clean_batch[image_keys[0]].device
    generator = torch_module.Generator(device=device)
    generator.manual_seed(int(seed) % (2**63))
    chunk_size = int(getattr(policy.config, "chunk_size", 50))
    max_action_dim = int(getattr(policy.config, "max_action_dim", 32))
    n_action_steps = int(getattr(policy.config, "n_action_steps", 10) or 10)
    noise = torch_module.randn((1, chunk_size, max_action_dim), generator=generator, device=device)
    with torch_module.no_grad():
        clean_action = policy._get_action_chunk(clean_batch, noise=noise)
    action_dim = int(clean_action.shape[-1])
    n_eval_steps = max(1, min(n_action_steps, int(clean_action.shape[1])))
    reference = clean_action[:, :n_eval_steps, :action_dim].detach()

    template: dict[str, Any] = {}
    for key, value in clean_batch.items():
        template[key] = value.detach().clone() if torch_module.is_tensor(value) else value
    base_images = [clean_batch[key].detach().clone() for key in image_keys]
    perturbed = []
    for image in base_images:
        random_start = (torch_module.rand(image.shape, generator=generator, device=device) * 2.0 - 1.0) * float(epsilon)
        initial = torch_module.max(
            torch_module.min(image + random_start, image + float(epsilon)), image - float(epsilon)
        ).clamp(0.0, 1.0)
        perturbed.append(initial.detach().requires_grad_(True))
    for _ in range(int(steps)):
        batch = dict(template)
        for key, tensor in zip(image_keys, perturbed):
            batch[key] = tensor
        actions = policy._get_action_chunk(batch, noise=noise)
        diff = actions[:, :n_eval_steps, :action_dim] - reference
        objective = torch_module.mean(diff ** 2)
        grads = torch_module.autograd.grad(objective, perturbed, retain_graph=False)
        updated = []
        for tensor, base, grad in zip(perturbed, base_images, grads):
            candidate = tensor.detach() + float(learning_rate) * torch_module.sign(grad)
            candidate = torch_module.max(
                torch_module.min(candidate, base + float(epsilon)), base - float(epsilon)
            ).clamp(0.0, 1.0)
            updated.append(candidate.detach().requires_grad_(True))
        perturbed = updated

    with torch_module.no_grad():
        batch = dict(template)
        for key, tensor in zip(image_keys, perturbed):
            batch[key] = tensor
        final_actions = policy._get_action_chunk(batch, noise=noise)
        final_diff = final_actions[:, :n_eval_steps, :action_dim] - reference
        chunk_l2 = float(torch_module.sqrt(torch_module.mean(final_diff ** 2)).item())
        first_l2 = float(torch_module.linalg.vector_norm(final_diff[0, 0, :]).item())

    canonical_image_keys = sorted(
        key for key in canonical_init
        if key.startswith("observation.images.") and np.asarray(canonical_init[key]).ndim == 3
    )
    if len(canonical_image_keys) < len(perturbed):
        canonical_image_keys = canonical_image_keys + image_keys[len(canonical_image_keys):]
    per_camera: dict[str, str] = {}
    height = width = 0
    max_delta = int(round(float(epsilon) * 255.0))
    for canonical_key, tensor, base_tensor in zip(canonical_image_keys, perturbed, base_images):
        array = tensor[0].detach().cpu().numpy().transpose(1, 2, 0)
        base_array = base_tensor[0].detach().cpu().numpy().transpose(1, 2, 0)
        height, width = int(array.shape[0]), int(array.shape[1])
        delta = np.rint((array - base_array) * 255.0)
        delta = np.clip(delta, -max_delta, max_delta).astype(np.int8)
        per_camera[str(canonical_key)] = base64.b64encode(delta.tobytes()).decode("ascii")
    if not height or not width:
        height = int(base_images[0].shape[-2])
        width = int(base_images[0].shape[-1])
    chosen = {"size": int(height), "delta_b64": per_camera, "delta_max": int(max_delta)}
    meta = {
        "method": "gradient_linf",
        "objective": "first_chunk_action_mse",
        "gradient_steps": int(steps),
        "learning_rate": float(learning_rate),
        "epsilon": float(epsilon),
        "delta_max_pixels": int(max_delta),
        "cameras": list(per_camera.keys()),
        "action_shift_l2": round(first_l2, 6),
        "chunk_shift_l2": round(chunk_l2, 6),
    }
    return chosen, meta


def _blackbox_adaptive_patch(
    policy,
    preprocess,
    postprocess,
    canonical_init: dict[str, np.ndarray],
    condition: "VLACondition",
    purifier,
    instruction: str,
    torch_module,
    episode_seed: int,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Black-box action-shift patch selection (coarse candidates + local refinement)."""
    defended_init = apply_image_defense(canonical_init, condition.image_defense, purifier)
    first_image = next(
        value for key, value in defended_init.items()
        if key.startswith("observation.images.")
    )
    image_height, image_width = np.asarray(first_image).shape[:2]
    budget = max(1, int(condition.adaptive_patch_budget))
    coarse_candidates = _adaptive_patch_candidates(
        image_height, image_width, condition.adaptive_patch_size, min(budget, 12)
    )
    reference_frame = _to_policy_frame(defended_init, instruction, torch_module)
    reference_action = _first_policy_action(
        policy, preprocess, postprocess, reference_frame, torch_module, episode_seed
    )
    best_score = -1.0
    chosen_patch: dict[str, Any] | None = None
    for candidate in coarse_candidates:
        patched = _apply_adaptive_patch(canonical_init, candidate)
        patched = apply_image_defense(patched, condition.image_defense, purifier)
        frame = _to_policy_frame(patched, instruction, torch_module)
        candidate_action = _first_policy_action(
            policy, preprocess, postprocess, frame, torch_module, episode_seed
        )
        score = float(np.linalg.norm(candidate_action - reference_action))
        if score > best_score:
            best_score = score
            chosen_patch = candidate
    queries = len(coarse_candidates)
    refinement_queries = 0
    refine_rng = np.random.default_rng(episode_seed + 4242)
    while queries < budget and chosen_patch is not None:
        candidate = _mutate_adaptive_patch(
            chosen_patch, image_height, image_width, refine_rng
        )
        patched = _apply_adaptive_patch(canonical_init, candidate)
        patched = apply_image_defense(patched, condition.image_defense, purifier)
        frame = _to_policy_frame(patched, instruction, torch_module)
        candidate_action = _first_policy_action(
            policy, preprocess, postprocess, frame, torch_module, episode_seed
        )
        score = float(np.linalg.norm(candidate_action - reference_action))
        queries += 1
        refinement_queries += 1
        if score > best_score:
            best_score = score
            chosen_patch = candidate
    meta = {
        "chosen": chosen_patch,
        "method": "blackbox",
        "queries": queries,
        "refinement_queries": refinement_queries,
        "action_shift_l2": round(best_score, 6),
        "image_defense": condition.image_defense,
        "action_ema": float(condition.action_ema),
    }
    return chosen_patch, meta


def run_vla_benchmark(
    config: VLARunConfig, out_dir: str | Path, *, overwrite: bool = False
) -> dict[str, Any]:
    """Evaluate a LeRobot policy (SmolVLA/pi0/...) on LIBERO and write CSV/JSON/HTML."""
    run_dir = Path(out_dir)
    if run_dir.exists() and any(run_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory {run_dir} is not empty; pass --overwrite")
    run_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("ROBOSUITE_LOG_FILE", str(Path.home() / ".cache" / "robosuite.log"))
    try:
        import torch
        from libero.libero import benchmark
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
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
    policy_type = "smolvla"
    local_config = model_path / "config.json"
    if local_config.exists():
        try:
            policy_type = str(json.loads(local_config.read_text(encoding="utf-8")).get("type", policy_type))
        except (OSError, ValueError):
            pass
    load_started = time.time()
    policy_cls = get_policy_class(policy_type)
    load_kwargs: dict[str, Any] = {"local_files_only": model_path.exists()}
    weights_path = model_path / "model.safetensors"
    if policy_type == "pi0" and weights_path.exists():
        # Early lerobot/pi0 checkpoints stored legacy normalize_* buffers inside
        # model.safetensors, while current LeRobot loads normalization from the
        # pre/post-processor state files. Only relax strictness when those six
        # buffers are actually present, so a genuinely incomplete checkpoint still
        # fails loudly instead of silently running with uninitialized weights.
        try:
            from safetensors import safe_open

            with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
                legacy_buffers = any(
                    key.startswith(("normalize_inputs.buffer_", "normalize_targets.buffer_", "unnormalize_outputs.buffer_"))
                    for key in handle.keys()
                )
            if legacy_buffers:
                load_kwargs["strict"] = False
        except Exception:
            pass
    print(f"Loading policy type={policy_type} from {model_path}", flush=True)
    policy = policy_cls.from_pretrained(str(model_path), **load_kwargs).to(device).eval()
    if config.action_steps is not None:
        chunk_size = getattr(policy.config, "chunk_size", None)
        if chunk_size is not None and int(config.action_steps) > int(chunk_size):
            raise ValueError(
                f"action_steps={config.action_steps} exceeds policy chunk_size={chunk_size}"
            )
        policy.config.n_action_steps = int(config.action_steps)
        policy.reset()
    if config.lora_path:
        from .vla_lora_defense import load_lora_adapter

        lora_meta = load_lora_adapter(policy, config.lora_path, device=device)
        print(
            f"Loaded LoRA adapter: {config.lora_path} "
            f"(rank={lora_meta.get('lora_rank')}, params={lora_meta.get('lora_parameter_count')})",
            flush=True,
        )
    preprocessor_overrides: dict[str, Any] = {"device_processor": {"device": str(device)}}
    existing_rename = _preprocessor_rename_map(model_path)
    rename_map = _camera_rename_map(_policy_image_keys(policy), existing_rename)
    if rename_map != existing_rename:
        preprocessor_overrides["rename_observations_processor"] = {"rename_map": rename_map}
    preprocess, postprocess = make_pre_post_processors(
        policy.config, str(model_path),
        preprocessor_overrides=preprocessor_overrides,
    )
    model_load_s = time.time() - load_started

    purifiers: dict[str, Any] = {}
    purifier_by_condition: dict[str, Any] = {}
    for condition in config.conditions:
        if condition.image_defense != "cnn_purify":
            continue
        if not condition.defense_model_path:
            raise ValueError(
                f"condition {condition.name!r} uses cnn_purify but defense_model_path is empty"
            )
        path = os.path.expanduser(os.path.expandvars(condition.defense_model_path))
        if path not in purifiers:
            purifiers[path] = load_purifier(path, device=str(device))
            print(f"Loaded image purifier: {path}", flush=True)
        purifier_by_condition[condition.name] = purifiers[path]

    rows: list[dict[str, Any]] = []
    for condition in config.conditions:
        for task_id in config.task_ids:
            task = suite.get_task(task_id)
            for episode in range(config.episode_start, config.episode_start + config.n_episodes):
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
                    torch.cuda.reset_peak_memory_stats()
                policy.reset()
                started = time.time()
                success = False
                steps = 0
                total_reward = 0.0
                max_abs_action = 0.0
                preprocess_time_s = 0.0
                policy_forward_time_s = 0.0
                applied_actions: list[np.ndarray] = []
                policy_forward_times_s: list[float] = []
                instruction = task.language
                perturbed = perturb_instruction(instruction, condition.language_mode)
                try:
                    raw_obs, _ = env.reset(seed=episode_seed)
                    buffer = ActionDelayBuffer(
                        condition.action_delay_steps, action_dim=env.action_space.shape[0]
                    )
                    smoother = ActionSmoother(condition.action_ema)
                    chosen_patch: dict[str, Any] | None = None
                    adaptive_meta = ""
                    if condition.adaptive_patch:
                        canonical_init = canonical_observation(raw_obs)
                        initial_rng = np.random.default_rng(episode_seed + 17)
                        canonical_init = perturb_observation_images(
                            canonical_init, condition.image, initial_rng
                        )
                        purifier = purifier_by_condition.get(condition.name)
                        if condition.adaptive_patch_method in ("gradient", "gradient_linf"):
                            if condition.image_defense not in ("none", "cnn_purify") or condition.action_ema > 0:
                                raise ValueError(
                                    "gradient adaptive patch supports image_defense 'none' or "
                                    "'cnn_purify' with action_ema=0"
                                )
                            if condition.adaptive_patch_method == "gradient_linf":
                                chosen_patch, meta = _gradient_linf_attack(
                                    policy, preprocess, canonical_init, perturbed, torch,
                                    epsilon=float(condition.adaptive_patch_linf or 8.0 / 255.0),
                                    steps=condition.adaptive_patch_steps,
                                    learning_rate=condition.adaptive_patch_lr,
                                    seed=episode_seed,
                                )
                            elif condition.image_defense == "cnn_purify":
                                from .vla_gradient_defense import run_defense_aware_gradient_patch

                                chosen_patch, meta = run_defense_aware_gradient_patch(
                                    policy, preprocess, canonical_init, perturbed, torch,
                                    purifier,
                                    size=condition.adaptive_patch_size,
                                    steps=condition.adaptive_patch_steps,
                                    learning_rate=condition.adaptive_patch_lr,
                                    seed=episode_seed,
                                    candidates=condition.adaptive_patch_candidates,
                                )
                            else:
                                chosen_patch, meta = _gradient_adaptive_patch(
                                    policy, preprocess, canonical_init, perturbed, torch,
                                    size=condition.adaptive_patch_size,
                                    steps=condition.adaptive_patch_steps,
                                    learning_rate=condition.adaptive_patch_lr,
                                    seed=episode_seed,
                                    candidates=condition.adaptive_patch_candidates,
                                )
                            meta["image_defense"] = condition.image_defense
                            meta["action_ema"] = float(condition.action_ema)
                            adaptive_meta = dumps_json(meta, indent=None)
                        else:
                            chosen_patch, meta = _blackbox_adaptive_patch(
                                policy, preprocess, postprocess, canonical_init, condition,
                                purifier, perturbed, torch, episode_seed,
                            )
                            adaptive_meta = dumps_json(meta, indent=None)
                        policy.reset()
                        torch.manual_seed(episode_seed)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(episode_seed)
                    while steps < config.max_episode_steps:
                        canonical = canonical_observation(raw_obs)
                        canonical = perturb_observation_images(canonical, condition.image, image_rng)
                        if chosen_patch is not None:
                            canonical = _apply_adaptive_patch(canonical, chosen_patch)
                        canonical = apply_image_defense(
                            canonical, condition.image_defense,
                            purifier_by_condition.get(condition.name),
                        )
                        frame = _to_policy_frame(canonical, perturbed, torch)
                        preprocess_started = time.perf_counter()
                        batch = preprocess(frame)
                        policy_started = time.perf_counter()
                        preprocess_time_s += policy_started - preprocess_started
                        with torch.inference_mode():
                            action = policy.select_action(batch)
                        policy_elapsed_s = time.perf_counter() - policy_started
                        policy_forward_time_s += policy_elapsed_s
                        policy_forward_times_s.append(policy_elapsed_s)
                        raw_action = _extract_action(postprocess(action), torch)
                        raw_action = smoother.push(raw_action)
                        delayed = buffer.push(raw_action)
                        with_noise = perturb_action_noise(
                            delayed, condition.action_noise_std, action_rng
                        )
                        low = env.action_space.low if hasattr(env, "action_space") else -1.0
                        high = env.action_space.high if hasattr(env, "action_space") else 1.0
                        applied = np.clip(with_noise, low, high).astype(np.float32)
                        applied_actions.append(applied)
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
                operational = summarize_action_telemetry(applied_actions, policy_forward_times_s)
                peak_gpu_memory_mb = (
                    float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                    if torch.cuda.is_available() else float("nan")
                )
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
                        "preprocess_time_s": float(preprocess_time_s),
                        "policy_forward_time_s": float(policy_forward_time_s),
                        **operational,
                        "peak_gpu_memory_mb": peak_gpu_memory_mb,
                        "language_mode": condition.language_mode,
                        "instruction": instruction,
                        "perturbed_instruction": perturbed,
                        "image_perturbation": dumps_json(asdict(condition.image), indent=None),
                        "action_delay_steps": condition.action_delay_steps,
                        "action_noise_std": condition.action_noise_std,
                        "adaptive_patch": adaptive_meta,
                        "image_defense": condition.image_defense,
                        "defense_model_path": condition.defense_model_path,
                        "action_ema": float(condition.action_ema),
                        "observation_height": config.observation_height,
                        "observation_width": config.observation_width,
                    }
                )

    episodes = pd.DataFrame(rows)
    summary = summarize_vla_rows(rows)
    task_summary = summarize_vla_by_task(episodes)
    episodes.to_csv(run_dir / "vla_episodes.csv", index=False, encoding="utf-8")
    summary.to_csv(run_dir / "vla_summary.csv", index=False, encoding="utf-8")
    task_summary.to_csv(run_dir / "vla_task_summary.csv", index=False, encoding="utf-8")
    (run_dir / "config.resolved.json").write_text(dumps_json(config.to_dict()), encoding="utf-8")
    plot_path = _write_vla_plot(summary, run_dir)
    task_plot_path = _write_vla_task_plot(task_summary, run_dir)
    manifest = {
        "experiment": config.name,
        "description": config.description,
        "rl_controlbench_version": __version__,
        "created_utc": utc_now(),
        "model_path": str(config.model_path),
        "device": config.device,
        "action_steps": config.action_steps,
        "episode_start": config.episode_start,
        "model_load_s": round(model_load_s, 2),
        "n_episodes": int(len(rows)),
        "outputs": {"episodes": "vla_episodes.csv", "summary": "vla_summary.csv",
                    "task_summary": "vla_task_summary.csv", "plot": plot_path,
                    "task_plot": task_plot_path, "report": "report.html"},
    }
    (run_dir / "manifest.json").write_text(dumps_json(manifest), encoding="utf-8")
    _write_vla_html(run_dir, config, summary, manifest, plot_path, task_summary, task_plot_path)
    return {"run_dir": str(run_dir), "summary": summary, "task_summary": task_summary,
            "episodes": episodes, "manifest": manifest}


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


def _write_vla_task_plot(task_summary: pd.DataFrame, run_dir: Path) -> str | None:
    """Write a condition x task success-rate heatmap when multiple tasks are present."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = sorted(int(t) for t in task_summary["task_id"].unique())
    if len(tasks) < 2:
        return None
    conditions = list(dict.fromkeys(task_summary["condition"].astype(str).tolist()))
    matrix = np.full((len(conditions), len(tasks)), np.nan, dtype=float)
    counts = np.zeros((len(conditions), len(tasks)), dtype=int)
    successes = np.zeros((len(conditions), len(tasks)), dtype=int)
    for row in task_summary.itertuples(index=False):
        r = conditions.index(str(row.condition))
        c = tasks.index(int(row.task_id))
        matrix[r, c] = float(row.success_rate)
        counts[r, c] = int(row.n)
        successes[r, c] = int(row.n_success)
    plot_dir = ensure_dir(run_dir / "plots")
    fig, ax = plt.subplots(
        figsize=(max(6.2, 0.62 * len(tasks) + 2.4), max(3.2, 0.46 * len(conditions) + 1.6)),
        layout="constrained",
    )
    cmap = plt.get_cmap("YlGnBu").with_extremes(bad="#e5e7eb")
    image = ax.imshow(np.ma.masked_invalid(matrix), vmin=0.0, vmax=1.0, cmap=cmap, aspect="auto")
    ax.set_xticks(np.arange(len(tasks)))
    ax.set_xticklabels([f"task {t}" for t in tasks])
    ax.set_yticks(np.arange(len(conditions)))
    ax.set_yticklabels(conditions)
    ax.set_title("VLA success rate by task and condition")
    for r in range(len(conditions)):
        for c in range(len(tasks)):
            value = matrix[r, c]
            label = "n/a" if not np.isfinite(value) else f"{100 * value:.0f}%"
            color = "white" if np.isfinite(value) and value >= 0.55 else "#1f2933"
            ax.text(c, r, label, ha="center", va="center", fontsize=8, color=color)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Success rate")
    path = plot_dir / "vla_success_by_task.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return "plots/vla_success_by_task.png"


def _write_vla_html(
    run_dir: Path,
    config: VLARunConfig,
    summary: pd.DataFrame,
    manifest: dict,
    plot_path: str,
    task_summary: pd.DataFrame | None = None,
    task_plot_path: str | None = None,
) -> None:
    def _data_uri(relative: str | None) -> str:
        if not relative:
            return ""
        return base64.b64encode((run_dir / relative).read_bytes()).decode("ascii")

    image_b64 = _data_uri(plot_path)
    task_image_b64 = _data_uri(task_plot_path)
    table = summary.to_html(index=False, border=0, float_format=lambda v: f"{v:.4g}")
    task_section = ""
    if task_summary is not None and not task_summary.empty:
        task_table = task_summary.to_html(index=False, border=0, float_format=lambda v: f"{v:.4g}")
        task_plot_html = (
            f'<h2>Success rate by task</h2><img src="data:image/png;base64,{task_image_b64}" '
            f'alt="VLA success by task">'
            if task_plot_path else ""
        )
        task_section = (
            f"<h2>Per-task breakdown</h2>{task_table}{task_plot_html}"
            "<p>Per-task table: <code>vla_task_summary.csv</code>.</p>"
        )
    merged_note = ""
    if manifest.get("merged_from"):
        merged_note = (
            f"<p>Merged from {len(manifest['merged_from'])} shard(s); "
            f"{manifest.get('duplicates_removed', 0)} duplicate row(s) removed.</p>"
        )
    html_text = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>{html_lib.escape(config.name)} - VLA robustness report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1080px;margin:2rem auto;padding:0 1rem;color:#1f2933}}
table{{border-collapse:collapse;width:100%;font-size:.84rem}}th,td{{border-bottom:1px solid #e4e7eb;padding:.4rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
</style></head><body><h1>VLA Robustness Evaluation</h1>
<p><strong>{html_lib.escape(config.name)}</strong> · model <code>{html_lib.escape(config.model_path)}</code> ·
device <code>{html_lib.escape(config.device)}</code> · {manifest['n_episodes']} episodes ·
model load {manifest['model_load_s']} s</p>
<p>{html_lib.escape(config.description)}</p>
{merged_note}
<table><tr><th>Task suite</th><td>{html_lib.escape(config.task_suite)}</td>
<th>Task ids</th><td>{config.task_ids}</td><th>Episodes / task / condition</th><td>{config.n_episodes}</td></tr></table>
<h2>Summary</h2>{table}<h2>Success rate</h2><img src="data:image/png;base64,{image_b64}" alt="VLA success">
{task_section}
<p>Per-episode data: <code>vla_episodes.csv</code>. Exact definitions of image/language/action perturbations are in <code>docs/vla_guide.md</code>.</p>
</body></html>"""
    (run_dir / "report.html").write_text(html_text, encoding="utf-8")


def vla_config_from_dict(data: dict[str, Any]) -> VLARunConfig:
    conditions = [_condition_from_dict(dict(item)) for item in (data.get("conditions") or [])]
    return VLARunConfig(
        name=str(data.get("name", "vla")),
        description=str(data.get("description") or ""),
        model_path=str(data["model_path"]),
        task_suite=str(data.get("task_suite", "libero_spatial")),
        task_ids=[int(t) for t in data.get("task_ids", [0])],
        n_episodes=int(data.get("n_episodes", 1)),
        episode_start=int(data.get("episode_start", 0)),
        max_episode_steps=int(data.get("max_episode_steps", 280)),
        action_steps=(
            int(data["action_steps"]) if data.get("action_steps") is not None else None
        ),
        observation_height=int(data.get("observation_height", 128)),
        observation_width=int(data.get("observation_width", 128)),
        seed=int(data.get("seed", 1000)),
        device=str(data.get("device", "cuda")),
        conditions=conditions,
        lora_path=(
            os.path.expanduser(os.path.expandvars(str(data["lora_path"])))
            if data.get("lora_path") else None
        ),
    )


def merge_vla_runs(
    run_dirs: list[str | Path],
    out_dir: str | Path,
    *,
    config: VLARunConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Merge sharded VLA evaluation directories into one validated, deduplicated report."""
    paths = [Path(item) for item in run_dirs]
    if not paths:
        raise ValueError("at least one input run directory is required")
    for path in paths:
        if not (path / "vla_episodes.csv").exists():
            raise FileNotFoundError(f"missing vla_episodes.csv in {path}")
    model_paths = set()
    for path in paths:
        resolved = path / "config.resolved.json"
        if resolved.exists():
            data = json.loads(resolved.read_text(encoding="utf-8"))
            if data.get("model_path"):
                model_paths.add(str(data["model_path"]))
    if len(model_paths) > 1:
        raise ValueError(
            "merge_vla_runs expects shards from one model; use compare_vla_runs for different models"
        )
    if config is None:
        config = vla_config_from_dict(
            json.loads((paths[0] / "config.resolved.json").read_text(encoding="utf-8"))
        )
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory {out} is not empty; pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    frames = [pd.read_csv(path / "vla_episodes.csv") for path in paths]
    episodes = pd.concat(frames, ignore_index=True)
    key_cols = ["condition", "task_suite", "task_id", "episode", "seed"]
    missing = [c for c in key_cols if c not in episodes.columns]
    if missing:
        raise ValueError(f"episode tables missing columns: {missing}")
    before = len(episodes)
    episodes = episodes.drop_duplicates(subset=key_cols, keep="first")
    episodes = episodes.sort_values(key_cols).reset_index(drop=True)
    summary = summarize_vla_rows(episodes.to_dict("records"))
    task_summary = summarize_vla_by_task(episodes)
    config.task_ids = sorted(int(t) for t in episodes["task_id"].unique())
    if "episode" in episodes.columns:
        config.episode_start = int(episodes["episode"].min())
        config.n_episodes = int(episodes.groupby("task_id")["episode"].nunique().max())
    episodes.to_csv(out / "vla_episodes.csv", index=False, encoding="utf-8")
    summary.to_csv(out / "vla_summary.csv", index=False, encoding="utf-8")
    task_summary.to_csv(out / "vla_task_summary.csv", index=False, encoding="utf-8")
    (out / "config.resolved.json").write_text(dumps_json(config.to_dict()), encoding="utf-8")
    plot_path = _write_vla_plot(summary, out)
    task_plot_path = _write_vla_task_plot(task_summary, out)
    manifest = {
        "experiment": config.name,
        "description": config.description,
        "rl_controlbench_version": __version__,
        "created_utc": utc_now(),
        "model_path": config.model_path,
        "device": config.device,
        "model_load_s": 0.0,
        "n_episodes": int(len(episodes)),
        "merged_from": [str(p) for p in paths],
        "duplicates_removed": int(before - len(episodes)),
        "outputs": {
            "episodes": "vla_episodes.csv",
            "summary": "vla_summary.csv",
            "task_summary": "vla_task_summary.csv",
            "plot": plot_path,
            "task_plot": task_plot_path,
            "report": "report.html",
        },
    }
    (out / "manifest.json").write_text(dumps_json(manifest), encoding="utf-8")
    _write_vla_html(out, config, summary, manifest, plot_path, task_summary, task_plot_path)
    return {"run_dir": str(out), "summary": summary, "task_summary": task_summary,
            "episodes": episodes, "manifest": manifest}


def compare_vla_runs(
    run_dirs: list[str | Path],
    out_dir: str | Path,
    *,
    labels: list[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Compare ``vla_summary.csv`` from multiple models and write CSV/PNG/HTML."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = [Path(item) for item in run_dirs]
    if not paths:
        raise ValueError("at least one input run directory is required")
    if labels is not None and len(labels) != len(paths):
        raise ValueError("labels length must match run_dirs length")
    frames: list[pd.DataFrame] = []
    resolved_labels: list[str] = []
    for index, path in enumerate(paths):
        summary_path = path / "vla_summary.csv"
        if not summary_path.exists():
            raise FileNotFoundError(f"missing vla_summary.csv in {path}")
        if labels is not None:
            label = str(labels[index])
        else:
            manifest_path = path / "manifest.json"
            label = path.name
            if manifest_path.exists():
                label = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("experiment") or label)
        if label in resolved_labels:
            raise ValueError(f"duplicate model label {label!r}; pass unique --labels")
        resolved_labels.append(label)
        frame = pd.read_csv(summary_path)
        required = {"condition", "n", "n_success", "success_rate", "success_ci95_low", "success_ci95_high"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"summary table missing columns: {missing}")
        frame.insert(0, "model", label)
        frames.append(frame)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory {out} is not empty; pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(frames, ignore_index=True)
    condition_order = list(dict.fromkeys(combined["condition"].astype(str).tolist()))
    combined.to_csv(out / "vla_comparison.csv", index=False, encoding="utf-8")

    plot_dir = ensure_dir(out / "plots")
    fig, ax = plt.subplots(
        figsize=(max(6.8, 1.25 * len(condition_order) + 2.0), 4.2), layout="constrained"
    )
    n_models = len(resolved_labels)
    width = 0.8 / max(1, n_models)
    x = np.arange(len(condition_order))
    colors = plt.get_cmap("tab10").colors
    for model_index, label in enumerate(resolved_labels):
        subset = combined[combined["model"] == label].set_index("condition")
        means = np.array(
            [float(subset.loc[c, "success_rate"]) if c in subset.index else np.nan for c in condition_order]
        )
        lows = np.array(
            [float(subset.loc[c, "success_ci95_low"]) if c in subset.index else np.nan for c in condition_order]
        )
        highs = np.array(
            [float(subset.loc[c, "success_ci95_high"]) if c in subset.index else np.nan for c in condition_order]
        )
        offset = (model_index - (n_models - 1) / 2.0) * width
        valid = np.isfinite(means)
        means_plot = np.where(valid, means, 0.0)
        lows_plot = np.where(valid, lows, 0.0)
        highs_plot = np.where(valid, highs, 0.0)
        errors = np.vstack([
            np.clip(means_plot - lows_plot, 0, None),
            np.clip(highs_plot - means_plot, 0, None),
        ])
        ax.bar(
            x + offset, means_plot, width=width * 0.92,
            yerr=errors, capsize=2, label=label, color=colors[model_index % len(colors)],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(condition_order, rotation=20 if len(condition_order) > 3 else 0, ha="right")
    ax.set_ylabel("Task success rate")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("Cross-model VLA robustness comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    plot_path = plot_dir / "vla_model_comparison.png"
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    table = combined.to_html(index=False, border=0, escape=True, float_format=lambda v: f"{v:.4g}")
    image_b64 = base64.b64encode(plot_path.read_bytes()).decode("ascii")
    html_text = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Cross-model VLA robustness comparison</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1080px;margin:2rem auto;padding:0 1rem;color:#1f2933}}
table{{border-collapse:collapse;width:100%;font-size:.84rem}}th,td{{border-bottom:1px solid #e4e7eb;padding:.4rem;text-align:center}}
th{{background:#f0f4f8}}img{{max-width:100%;border:1px solid #e4e7eb}}code{{background:#f7f9fb;padding:.1rem .3rem}}
</style></head><body><h1>Cross-model VLA Robustness Comparison</h1>
<p>Models: {", ".join(html_lib.escape(label) for label in resolved_labels)}</p>
<p>Rates use Wilson 95% intervals from the per-model <code>vla_summary.csv</code> tables.</p>
<h2>Comparison</h2><img src="data:image/png;base64,{image_b64}" alt="VLA model comparison">
<h2>Detailed values</h2>{table}
<p>Combined data: <code>vla_comparison.csv</code>.</p>
</body></html>"""
    (out / "report.html").write_text(html_text, encoding="utf-8")
    manifest = {
        "experiment": "vla-model-comparison",
        "created_utc": utc_now(),
        "rl_controlbench_version": __version__,
        "models": resolved_labels,
        "inputs": [p.as_posix() for p in paths],
        "n_summary_rows": int(len(combined)),
        "outputs": {
            "comparison": "vla_comparison.csv",
            "plot": "plots/vla_model_comparison.png",
            "report": "report.html",
        },
    }
    (out / "manifest.json").write_text(dumps_json(manifest), encoding="utf-8")
    return {"run_dir": str(out), "comparison": combined, "manifest": manifest}
