"""Policy-in-the-loop defense training for VLA policies.

Instead of reconstructing clean pixels (the MSE-trained purifiers in
``vla_defense.py``), this module trains the image purifier so that the *frozen
VLA policy* produces the same action chunk on purified corrupted observations
as it does on clean observations.  Gradients flow through the frozen policy's
differentiable action-chunk sampler (``_get_action_chunk``) into the purifier;
the VLA weights are not updated.  This is a self-distillation / observation-
augmentation defense that directly optimises the task loss used at evaluation.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..utils import utc_now
from .vla_defense import _build_purifier_network, _resolve_torch_device, corrupt_image_eval_matched
from .vla_eval import (
    _camera_rename_map,
    _policy_image_keys,
    _preprocessor_rename_map,
    _to_policy_frame,
)


def collect_policy_frames(
    task_suite: str = "libero_goal",
    task_ids: Sequence[int] = (0, 4, 7),
    *,
    frames_per_task: int = 40,
    steps_per_episode: int = 8,
    height: int = 128,
    width: int = 128,
    seed: int = 4321,
) -> list[dict[str, Any]]:
    """Collect clean LIBERO frames (both cameras + state + task instruction)."""
    import os as _os

    _os.environ.setdefault("MUJOCO_GL", "egl")
    _os.environ.setdefault("ROBOSUITE_LOG_FILE", str(Path.home() / ".cache" / "robosuite.log"))
    from libero.libero import benchmark
    from lerobot.sim.integrations.libero import LiberoEnv, canonical_observation

    suites = benchmark.get_benchmark_dict()
    if task_suite not in suites:
        raise ValueError(f"Unknown LIBERO task suite {task_suite!r}")
    suite = suites[task_suite]()
    rng = np.random.default_rng(int(seed))
    records: list[dict[str, Any]] = []
    for task_id in task_ids:
        task = suite.get_task(int(task_id))
        instruction = str(task.language)
        collected = 0
        episode = 0
        while collected < int(frames_per_task) and episode < int(frames_per_task) + 6:
            env = LiberoEnv(
                task_suite=suite,
                task_id=int(task_id),
                task_suite_name=task_suite,
                obs_type="pixels_agent_pos",
                camera_name="agentview_image,robot0_eye_in_hand_image",
                observation_height=int(height),
                observation_width=int(width),
                episode_length=max(20, int(steps_per_episode) + 4),
                episode_index=episode % 10,
                hard_reset=True,
                init_states=True,
            )
            try:
                raw_obs, _ = env.reset(seed=int(seed) + int(task_id) * 1000 + episode)
                low = env.action_space.low if hasattr(env, "action_space") else -1.0
                high = env.action_space.high if hasattr(env, "action_space") else 1.0
                for step in range(int(steps_per_episode)):
                    if collected >= int(frames_per_task):
                        break
                    canonical = canonical_observation(raw_obs)
                    images = {
                        key: np.asarray(value, dtype=np.uint8)
                        for key, value in canonical.items()
                        if key.startswith("observation.images.")
                    }
                    state = np.asarray(canonical["observation.state"], dtype=np.float32)
                    records.append(
                        {"task": instruction, "images": images, "state": state}
                    )
                    collected += 1
                    action = rng.uniform(low, high).astype(np.float32) * 0.35
                    if step % 4 == 3:
                        action = -0.5 * np.asarray(action, dtype=np.float32)
                    raw_obs, _reward, terminated, truncated, info = env.step(action)
                    if info.get("is_success") or terminated or truncated:
                        break
            finally:
                env.close()
            episode += 1
    if not records:
        raise RuntimeError("no LIBERO frames were collected for policy-loss defense training")
    return records


def train_policy_loss_purifier(
    model_path: str | Path,
    out_path: str | Path,
    *,
    task_suite: str = "libero_goal",
    task_ids: Sequence[int] = (0, 4, 7),
    frames_per_task: int = 40,
    steps_per_episode: int = 8,
    steps: int = 300,
    batch_size: int = 4,
    hidden: int = 24,
    architecture: str = "resunet_v2",
    learning_rate: float = 1e-3,
    seed: int = 0,
    device: str = "cuda",
    n_eval_steps: int = 10,
    corrupt_fraction: float = 0.85,
    val_samples: int = 12,
) -> dict[str, Any]:
    """Train a purifier against the frozen VLA action loss (self-distillation)."""
    import torch
    import torch.optim as torch_optim
    import torch.optim.lr_scheduler as torch_lr_scheduler
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    if not (0.0 <= corrupt_fraction <= 1.0):
        raise ValueError("corrupt_fraction must be within [0, 1]")
    torch_module = torch
    torch.manual_seed(int(seed))
    resolved_device = _resolve_torch_device(torch_module, device)
    device_obj = torch_module.device(resolved_device)

    model_dir = Path(model_path).expanduser()
    policy_type = "smolvla"
    local_config = model_dir / "config.json"
    if local_config.exists():
        try:
            policy_type = str(json.loads(local_config.read_text(encoding="utf-8")).get("type", policy_type))
        except (OSError, ValueError):
            pass
    print(f"Loading policy type={policy_type} from {model_dir}", flush=True)
    load_kwargs: dict[str, Any] = {"local_files_only": model_dir.exists()}
    weights_path = model_dir / "model.safetensors"
    if policy_type == "pi0" and weights_path.exists():
        try:
            from safetensors import safe_open

            with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
                legacy = any(
                    key.startswith(("normalize_inputs.buffer_", "normalize_targets.buffer_", "unnormalize_outputs.buffer_"))
                    for key in handle.keys()
                )
            if legacy:
                load_kwargs["strict"] = False
        except Exception:
            pass
    policy = get_policy_class(policy_type).from_pretrained(str(model_dir), **load_kwargs).to(device_obj).eval()
    if int(n_eval_steps) > int(policy.config.chunk_size):
        raise ValueError(f"n_eval_steps={n_eval_steps} exceeds policy chunk_size={policy.config.chunk_size}")
    policy.config.n_action_steps = int(n_eval_steps)
    policy.reset()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)

    existing_rename = _preprocessor_rename_map(model_dir)
    rename_map = _camera_rename_map(_policy_image_keys(policy), existing_rename)
    overrides: dict[str, Any] = {"device_processor": {"device": str(device_obj)}}
    if rename_map != existing_rename:
        overrides["rename_observations_processor"] = {"rename_map": rename_map}
    preprocess, _postprocess = make_pre_post_processors(
        policy.config, str(model_dir), preprocessor_overrides=overrides
    )

    started = utc_now()
    t0 = time.time()
    records = collect_policy_frames(
        task_suite, task_ids, frames_per_task=frames_per_task,
        steps_per_episode=steps_per_episode, seed=int(seed) + 4321,
    )
    print(f"Collected {len(records)} frames for policy-loss defense training", flush=True)

    chunk_size = int(getattr(policy.config, "chunk_size", 50))
    max_action_dim = int(getattr(policy.config, "max_action_dim", 32))

    cached: list[dict[str, Any]] = []
    image_keys: list[str] | None = None
    with torch_module.no_grad():
        for index, record in enumerate(records):
            images = record["images"]
            canonical = {**images, "observation.state": record["state"]}
            frame = _to_policy_frame(canonical, record["task"], torch_module)
            batch = preprocess(frame)
            current_image_keys = [
                key for key, value in batch.items()
                if key.startswith("observation.images.") and torch_module.is_tensor(value)
                and value.ndim == 4 and "empty" not in key
            ]
            if image_keys is None:
                image_keys = current_image_keys
            static: dict[str, Any] = {}
            for key, value in batch.items():
                if key in current_image_keys or not torch_module.is_tensor(value):
                    continue
                static[key] = value.detach().cpu()
            generator = torch_module.Generator(device="cpu")
            generator.manual_seed(int(seed) * 100003 + index)
            noise = torch_module.randn((1, chunk_size, max_action_dim), generator=generator)
            gpu_batch = {}
            for key, value in batch.items():
                if torch_module.is_tensor(value):
                    gpu_batch[key] = value.to(device_obj)
            actions = policy._get_action_chunk(gpu_batch, noise=noise.to(device_obj))
            action_dim = int(actions.shape[-1])
            ref_action = actions[:, : int(n_eval_steps), :action_dim].detach().cpu()
            # Map each policy image key back to the raw canonical image.
            raw_key_by_policy_key: dict[str, str] = {}
            canonical_image_keys = sorted(images.keys())
            if len(current_image_keys) == len(canonical_image_keys):
                for policy_key, canonical_key in zip(current_image_keys, canonical_image_keys):
                    raw_key_by_policy_key[policy_key] = canonical_key
            else:
                for policy_key in current_image_keys:
                    raw_key_by_policy_key[policy_key] = canonical_image_keys[0]
            cached.append(
                {
                    "raw_images": {key: np.asarray(value, dtype=np.uint8) for key, value in images.items()},
                    "raw_key_by_policy_key": raw_key_by_policy_key,
                    "static": static,
                    "noise": noise,
                    "ref_action": ref_action,
                }
            )
            if (index + 1) % 40 == 0:
                print(f"Prepared clean references {index + 1}/{len(records)}", flush=True)
    if image_keys is None or not cached:
        raise RuntimeError("failed to prepare image tensors for policy-loss defense training")
    action_dim = int(cached[0]["ref_action"].shape[-1])
    static_keys = sorted(cached[0]["static"].keys())

    def _corrupt_record(record_cache: dict[str, Any], rng: np.random.Generator, corrupt: bool) -> dict[str, np.ndarray]:
        if not corrupt:
            return {key: arr for key, arr in record_cache["raw_images"].items()}
        return {
            key: corrupt_image_eval_matched(arr, rng)
            for key, arr in record_cache["raw_images"].items()
        }

    def _build_image_chunks(
        indices: Sequence[int], corrupt_flags: Sequence[bool], rng: np.random.Generator
    ) -> Any:
        chunks: list[Any] = []
        for index, corrupt in zip(indices, corrupt_flags):
            record_cache = cached[index]
            images = _corrupt_record(record_cache, rng, bool(corrupt))
            per_record = []
            for policy_key in image_keys:
                raw_key = record_cache["raw_key_by_policy_key"][policy_key]
                array = images[raw_key]
                per_record.append(
                    torch_module.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).permute(2, 0, 1)
                    / 255.0
                )
            chunks.append(torch_module.stack(per_record, dim=0))
        return torch_module.stack(chunks, dim=0).to(device_obj)  # (B, K, 3, H, W)

    network = _build_purifier_network(hidden, architecture).to(device_obj)
    optimizer = torch_optim.AdamW(network.parameters(), lr=float(learning_rate), weight_decay=1e-4)
    scheduler = torch_lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(steps)))
    rng = np.random.default_rng(int(seed) + 777)

    # Fixed validation set for baseline vs purified action MSE.
    val_indices = list(range(min(int(val_samples), len(cached))))
    val_rng_base = np.random.default_rng(int(seed) + 2024)
    with torch_module.no_grad():
        val_batch: dict[str, Any] = {}
        for key in static_keys:
            val_batch[key] = torch_module.cat(
                [cached[i]["static"][key] for i in val_indices], dim=0
            ).to(device_obj)
        val_corrupt_stack = _build_image_chunks(
            val_indices, [True] * len(val_indices), val_rng_base
        )
        for k, policy_key in enumerate(image_keys):
            val_batch[policy_key] = val_corrupt_stack[:, k]
        val_noise = torch_module.cat([cached[i]["noise"] for i in val_indices], dim=0).to(device_obj)
        val_ref = torch_module.cat([cached[i]["ref_action"] for i in val_indices], dim=0).to(device_obj)
        val_pred_corrupt = policy._get_action_chunk(val_batch, noise=val_noise)
        baseline_action_mse = float(
            torch_module.mean(
                (val_pred_corrupt[:, : int(n_eval_steps), :action_dim] - val_ref) ** 2
            ).item()
        )

    train_losses: list[float] = []
    for step in range(int(steps)):
        indices = rng.integers(0, len(cached), size=int(batch_size)).tolist()
        corrupt_flags = rng.random(len(indices)) < float(corrupt_fraction)
        batch: dict[str, Any] = {}
        for key in static_keys:
            batch[key] = torch_module.cat([cached[i]["static"][key] for i in indices], dim=0).to(device_obj)
        stacked = _build_image_chunks(indices, corrupt_flags, rng)
        flat = stacked.reshape(-1, 3, *stacked.shape[-2:])
        purified = network(flat).reshape(len(indices), len(image_keys), *stacked.shape[-3:])
        for k, policy_key in enumerate(image_keys):
            batch[policy_key] = purified[:, k]
        noise = torch_module.cat([cached[i]["noise"] for i in indices], dim=0).to(device_obj)
        ref = torch_module.cat([cached[i]["ref_action"] for i in indices], dim=0).to(device_obj)
        actions = policy._get_action_chunk(batch, noise=noise)
        loss = torch_module.mean(
            (actions[:, : int(n_eval_steps), :action_dim] - ref) ** 2
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        train_losses.append(float(loss.item()))
        if (step + 1) % 50 == 0:
            print(f"policy-loss purifier step {step + 1}/{steps} loss {train_losses[-1]:.5f}", flush=True)

    network.eval()
    with torch_module.no_grad():
        val_batch_purified = {key: value for key, value in val_batch.items() if key not in image_keys}
        flat = torch_module.cat([val_corrupt_stack[:, k] for k in range(len(image_keys))], dim=0)
        purified_flat = network(flat)
        offset = 0
        for k, policy_key in enumerate(image_keys):
            count = val_corrupt_stack[:, k].shape[0]
            val_batch_purified[policy_key] = purified_flat[offset : offset + count]
            offset += count
        val_pred_purified = policy._get_action_chunk(val_batch_purified, noise=val_noise)
        purified_action_mse = float(
            torch_module.mean(
                (val_pred_purified[:, : int(n_eval_steps), :action_dim] - val_ref) ** 2
            ).item()
        )

    elapsed = round(time.time() - t0, 2)
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in network.state_dict().items()},
        "hidden": int(hidden),
        "architecture": architecture,
        "profile": "policy_loss",
        "base_model": str(model_dir),
        "task_suite": task_suite,
        "task_ids": [int(t) for t in task_ids],
        "train_frames": int(len(cached)),
        "val_samples": int(len(val_indices)),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "corrupt_fraction": float(corrupt_fraction),
        "val_action_mse_corrupt": round(baseline_action_mse, 6),
        "val_action_mse_purified": round(purified_action_mse, 6),
        "final_train_loss": round(float(np.mean(train_losses[-20:])), 6) if train_losses else None,
        "seconds": elapsed,
        "seed": int(seed),
        "created_utc": utc_now(),
    }
    torch_module.save(payload, destination)
    return {
        "out_path": str(destination),
        "frames": int(len(cached)),
        "steps": int(steps),
        "architecture": architecture,
        "device": resolved_device,
        "seconds": elapsed,
        "val_action_mse_corrupt": payload["val_action_mse_corrupt"],
        "val_action_mse_purified": payload["val_action_mse_purified"],
        "action_mse_reduction": (
            round(1.0 - purified_action_mse / baseline_action_mse, 6)
            if baseline_action_mse > 0 else 0.0
        ),
        "started_utc": started,
    }
