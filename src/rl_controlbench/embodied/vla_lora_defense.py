"""Policy-weight LoRA adaptation against perturbed observations for SmolVLA.

Unlike the input-purifier defenses (``vla_defense.py`` / ``vla_policy_defense.py``),
this module keeps the pretrained VLA weights frozen and inserts small low-rank
adapters (LoRA) into selected action-expert linear layers.  Only the adapters
are trained, using clean action chunks as references on corrupted observations
(eval-matched corruptions plus random localized patches).  The v1.9 recipe
supports clean/corrupt paired views, a clean-MSE budget penalty, held-out
validation checkpoint selection, and gradient clipping.  The adapter can be
loaded by ``rlcb vla-eval --lora-path``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..utils import utc_now
from .vla_defense import _resolve_torch_device, corrupt_image_eval_matched
from .vla_eval import _camera_rename_map, _policy_image_keys, _preprocessor_rename_map, _to_policy_frame
from .vla_policy_defense import collect_policy_frames

DEFAULT_LORA_TARGETS = (
    "lm_expert.layers.12",
    "lm_expert.layers.13",
    "lm_expert.layers.14",
    "lm_expert.layers.15",
    "action_in_proj",
    "action_out_proj",
    "action_time_mlp",
    "state_proj",
)


def _lora_linear_class():
    import torch
    from torch import nn

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
            super().__init__()
            self.base = base
            for parameter in self.base.parameters():
                parameter.requires_grad_(False)
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scale = float(alpha) / float(rank)
            device = base.weight.device
            self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features, device=device, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank, device=device, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

        @property
        def weight(self):
            return self.base.weight

        @property
        def bias(self):
            return self.base.bias

        @property
        def in_features(self):
            return self.base.in_features

        @property
        def out_features(self):
            return self.base.out_features

        def forward(self, inputs):
            base_output = self.base(inputs)
            delta = (inputs @ self.lora_A.to(inputs.dtype).transpose(0, 1)) @ self.lora_B.to(inputs.dtype).transpose(0, 1)
            return base_output + delta.to(base_output.dtype) * self.scale

    return LoRALinear


def apply_lora_adapters(
    policy: Any,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    target_substrings: Sequence[str] = DEFAULT_LORA_TARGETS,
) -> list[str]:
    """Replace selected ``nn.Linear`` modules with frozen-base LoRA adapters."""
    import torch
    from torch import nn

    if rank < 1 or alpha <= 0:
        raise ValueError("LoRA rank must be >= 1 and alpha must be positive")
    lora_cls = _lora_linear_class()
    selected: list[str] = []
    for name, module in list(policy.named_modules()):
        if not isinstance(module, nn.Linear) or module.__class__.__name__ == "LoRALinear":
            continue
        if not any(needle in name for needle in target_substrings):
            continue
        parent_name, _, child_name = name.rpartition(".")
        parent = policy.get_submodule(parent_name) if parent_name else policy
        setattr(parent, child_name, lora_cls(module, int(rank), float(alpha)))
        selected.append(name)
    if not selected:
        raise RuntimeError("no policy linear modules matched LoRA target patterns")
    return selected


def lora_parameters(policy: Any) -> list[Any]:
    return [parameter for name, parameter in policy.named_parameters() if "lora_" in name]


def save_lora_adapter(policy: Any, out_path: str | Path, metadata: dict[str, Any]) -> Path:
    import torch

    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    state = {name: value.detach().cpu() for name, value in policy.named_parameters() if "lora_" in name}
    payload = {**metadata, "state_dict": state}
    torch.save(payload, destination)
    return destination


def load_lora_adapter(policy: Any, checkpoint_path: str | Path, *, device: Any = None) -> dict[str, Any]:
    """Attach adapters matching a saved checkpoint and copy its weights into ``policy``."""
    import torch

    path = Path(checkpoint_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"LoRA adapter checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    targets = tuple(payload.get("target_substrings") or DEFAULT_LORA_TARGETS)
    apply_lora_adapters(
        policy,
        rank=int(payload.get("lora_rank", 8)),
        alpha=float(payload.get("lora_alpha", 16.0)),
        target_substrings=targets,
    )
    state = payload.get("state_dict", {})
    own = dict(policy.named_parameters())
    missing = [key for key in state if key not in own]
    unexpected = [key for key in own if "lora_" in key and key not in state]
    if missing or unexpected:
        raise RuntimeError(
            f"LoRA checkpoint mismatch: missing={missing[:4]} unexpected={unexpected[:4]}"
        )
    target_device = device if device is not None else next(policy.parameters()).device
    with torch.no_grad():
        for key, value in state.items():
            own[key].copy_(value.to(target_device))
            own[key].requires_grad_(False)
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    policy.eval()
    return {key: value for key, value in payload.items() if key != "state_dict"}


def _random_patch(image: np.ndarray, rng: np.random.Generator, size: int = 24) -> np.ndarray:
    result = np.asarray(image, dtype=np.uint8).copy()
    height, width = result.shape[:2]
    patch = max(1, min(int(size), height, width))
    y = int(rng.integers(0, height - patch + 1))
    x = int(rng.integers(0, width - patch + 1))
    color = rng.integers(0, 256, size=3, dtype=np.uint8)
    result[y : y + patch, x : x + patch] = color
    return result


def _corrupt_images(
    images: dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    corrupt: bool,
    random_patch_prob: float = 0.5,
) -> dict[str, np.ndarray]:
    if not corrupt:
        return {key: np.asarray(value, dtype=np.uint8) for key, value in images.items()}
    output: dict[str, np.ndarray] = {}
    use_patch = rng.random() < float(random_patch_prob)
    for key, value in images.items():
        array = np.asarray(value, dtype=np.uint8)
        output[key] = _random_patch(array, rng, 24) if use_patch else corrupt_image_eval_matched(array, rng)
    return output


def _pgd_ascent_step(images: Any, base: Any, grad: Any, *, epsilon: float, learning_rate: float) -> Any:
    """One l_inf sign-PGD ascent step projected back to [base-eps, base+eps] and [0, 1]."""
    import torch

    if float(epsilon) < 0 or float(learning_rate) < 0:
        raise ValueError("epsilon and learning_rate must be non-negative")
    updated = images.detach() + float(learning_rate) * torch.sign(grad)
    projected = torch.max(torch.min(updated, base + float(epsilon)), base - float(epsilon))
    return projected.clamp(0.0, 1.0)


def _aggregate_corrupt_losses(losses: Sequence[Any], aggregation: str) -> Any:
    """Combine corrupted-view losses as mean or worst-case max."""
    import torch

    stacked = torch.stack(list(losses))
    if aggregation == "max":
        return stacked.max()
    if aggregation == "mean":
        return stacked.mean()
    raise ValueError("aggregation must be 'mean' or 'max'")


def _validation_indices(n_frames: int, n_val: int) -> list[int]:
    """Deterministically reserve evenly spaced validation frames."""
    if n_frames <= 0:
        return []
    requested = max(1, min(int(n_val), int(n_frames)))
    if requested == 1:
        return [0]
    if requested == n_frames:
        return list(range(n_frames))
    return sorted({int(round(i * (n_frames - 1) / (requested - 1))) for i in range(requested)})


def _select_best_checkpoint(
    history: Sequence[dict[str, Any]],
    *,
    max_clean_ratio: float = 4.0,
    clean_tol: float = 5e-5,
) -> tuple[dict[str, Any], float]:
    """Pick the lowest corrupt MSE checkpoint that preserves clean behaviour.

    A small validation set cannot justify large clean-action drift merely to
    lower corrupted-action MSE, so checkpoints whose clean MSE exceeds
    ``max(max_clean_ratio * baseline, baseline + clean_tol)`` are rejected.
    """
    if not history:
        raise ValueError("validation history must not be empty")
    baseline = history[0]
    limit = max(
        float(max_clean_ratio) * float(baseline["clean_mse"]),
        float(baseline["clean_mse"]) + float(clean_tol),
    )
    feasible = [row for row in history if float(row["clean_mse"]) <= limit + 1e-12]
    if not feasible:
        feasible = [baseline]
    best = min(feasible, key=lambda row: (float(row["corrupt_mse"]), int(row["step"])))
    return best, limit


def train_lora_defense(
    model_path: str | Path,
    out_path: str | Path,
    *,
    task_suite: str = "libero_goal",
    task_ids: Sequence[int] = (0, 4, 7),
    frames_per_task: int = 40,
    steps_per_episode: int = 8,
    steps: int = 200,
    batch_size: int = 2,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    target_substrings: Sequence[str] = DEFAULT_LORA_TARGETS,
    learning_rate: float = 2e-4,
    seed: int = 0,
    device: str = "cuda",
    n_eval_steps: int = 10,
    corrupt_fraction: float = 0.85,
    random_patch_prob: float = 0.5,
    val_samples: int = 12,
    weight_decay: float = 1e-4,
    clean_weight: float = 2.0,
    corrupt_weight: float = 1.0,
    val_eval_every: int = 20,
    max_clean_ratio: float = 4.0,
    clean_tol: float = 5e-5,
    grad_clip_norm: float = 1.0,
    clean_penalty_weight: float = 0.0,
    corrupt_views: int = 1,
    corruption_aggregation: str = "mean",
    adversarial_steps: int = 0,
    adversarial_epsilon: float = 8.0 / 255.0,
    adversarial_lr: float = 2.0 / 255.0,
    adversarial_weight: float = 1.0,
) -> dict[str, Any]:
    """Train LoRA adapters on frozen SmolVLA to reproduce clean action chunks.

    Every optimisation step builds a clean view and ``corrupt_views`` corrupted
    views of the same mini-batch.  Corrupted-view losses are combined by
    ``corruption_aggregation`` (``mean`` or worst-case ``max``), then minimised
    together with ``clean_weight * MSE_clean`` and an optional exact penalty
    ``clean_penalty_weight * max(0, MSE_clean - clean_limit)`` that enforces the
    clean-preservation budget during training.  Validation frames are excluded
    from training and the saved adapter is the lowest-corrupt-MSE checkpoint
    whose clean MSE stays within the configured tolerance of the unadapted
    baseline.
    """
    import torch
    import torch.optim as torch_optim
    import torch.optim.lr_scheduler as torch_lr_scheduler
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    if not (0.0 <= corrupt_fraction <= 1.0) or not (0.0 <= random_patch_prob <= 1.0):
        raise ValueError("corrupt_fraction and random_patch_prob must be within [0, 1]")
    if clean_weight < 0 or corrupt_weight < 0 or (clean_weight == 0 and corrupt_weight == 0):
        raise ValueError("clean_weight and corrupt_weight must be non-negative and not both zero")
    if max_clean_ratio <= 0 or clean_tol < 0:
        raise ValueError("max_clean_ratio must be positive and clean_tol must be non-negative")
    if grad_clip_norm < 0 or clean_penalty_weight < 0:
        raise ValueError("grad_clip_norm and clean_penalty_weight must be non-negative")
    if int(corrupt_views) < 1:
        raise ValueError("corrupt_views must be at least 1")
    if corruption_aggregation not in {"mean", "max"}:
        raise ValueError("corruption_aggregation must be 'mean' or 'max'")
    if int(adversarial_steps) < 0 or adversarial_epsilon < 0 or adversarial_weight < 0:
        raise ValueError("adversarial_steps, adversarial_epsilon and adversarial_weight must be non-negative")
    if int(adversarial_steps) > 0 and adversarial_lr <= 0:
        raise ValueError("adversarial_lr must be positive when adversarial_steps > 0")
    torch_module = torch
    torch.manual_seed(int(seed))
    resolved_device = _resolve_torch_device(torch_module, device)
    device_obj = torch_module.device(resolved_device)
    model_dir = Path(model_path).expanduser()
    local_config = model_dir / "config.json"
    policy_type = "smolvla"
    if local_config.exists():
        try:
            policy_type = str(json.loads(local_config.read_text(encoding="utf-8")).get("type", policy_type))
        except (OSError, ValueError):
            pass
    print(f"Loading policy type={policy_type} from {model_dir}", flush=True)
    policy = get_policy_class(policy_type).from_pretrained(
        str(model_dir), local_files_only=model_dir.exists()
    ).to(device_obj).eval()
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
    print(f"Collected {len(records)} frames for LoRA defense training", flush=True)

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
            gpu_batch = {
                key: value.to(device_obj)
                for key, value in batch.items() if torch_module.is_tensor(value)
            }
            actions = policy._get_action_chunk(gpu_batch, noise=noise.to(device_obj))
            action_dim = int(actions.shape[-1])
            ref_action = actions[:, : int(n_eval_steps), :action_dim].detach().cpu()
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
        raise RuntimeError("failed to prepare image tensors for LoRA defense training")
    action_dim = int(cached[0]["ref_action"].shape[-1])
    static_keys = sorted(cached[0]["static"].keys())
    val_indices = _validation_indices(len(cached), int(val_samples))
    val_set = set(val_indices)
    train_indices = [index for index in range(len(cached)) if index not in val_set] or val_indices

    # Attach adapters only after clean references are cached.
    selected_modules = apply_lora_adapters(
        policy, rank=lora_rank, alpha=lora_alpha, target_substrings=tuple(target_substrings)
    )
    lora_params = lora_parameters(policy)
    for parameter in lora_params:
        parameter.requires_grad_(True)
    print(
        f"LoRA train frames={len(train_indices)} val frames={len(val_indices)} "
        f"clean_weight={clean_weight} corrupt_weight={corrupt_weight}",
        flush=True,
    )

    def _build_images(indices: Sequence[int], corrupt_flags: Sequence[bool], rng: np.random.Generator):
        chunks = []
        for index, corrupt in zip(indices, corrupt_flags):
            record_cache = cached[index]
            images = _corrupt_images(
                record_cache["raw_images"], rng, corrupt=bool(corrupt),
                random_patch_prob=random_patch_prob,
            )
            per_record = []
            for policy_key in image_keys:
                raw_key = record_cache["raw_key_by_policy_key"][policy_key]
                array = images[raw_key]
                per_record.append(
                    torch_module.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).permute(2, 0, 1)
                    / 255.0
                )
            chunks.append(torch_module.stack(per_record, dim=0))
        return torch_module.stack(chunks, dim=0).to(device_obj)

    def _batch_from_images(indices: Sequence[int], stacked: Any):
        batch: dict[str, Any] = {}
        for key in static_keys:
            batch[key] = torch_module.cat([cached[i]["static"][key] for i in indices], dim=0).to(device_obj)
        for k, policy_key in enumerate(image_keys):
            batch[policy_key] = stacked[:, k]
        noise = torch_module.cat([cached[i]["noise"] for i in indices], dim=0).to(device_obj)
        ref = torch_module.cat([cached[i]["ref_action"] for i in indices], dim=0).to(device_obj)
        return batch, noise, ref

    def _forward_mse_images(indices: Sequence[int], stacked: Any):
        batch, noise, ref = _batch_from_images(indices, stacked)
        actions = policy._get_action_chunk(batch, noise=noise)
        return torch_module.mean((actions[:, : int(n_eval_steps), :action_dim] - ref) ** 2)

    def _forward_mse(indices: Sequence[int], corrupt_flags: Sequence[bool], rng: np.random.Generator):
        return _forward_mse_images(indices, _build_images(indices, corrupt_flags, rng))

    def _adversarial_images(indices: Sequence[int], rng: np.random.Generator):
        """Full-image l_inf PGD that maximises clean-action discrepancy through the frozen policy."""
        base = _build_images(indices, [False] * len(indices), rng).detach()
        if int(adversarial_steps) <= 0 or float(adversarial_epsilon) <= 0:
            return base
        _, _, ref = _batch_from_images(indices, base)
        random_start = rng.uniform(
            -float(adversarial_epsilon), float(adversarial_epsilon), size=tuple(base.shape)
        ).astype(np.float32)
        initial = (base + torch_module.from_numpy(random_start).to(device_obj)).clamp(0.0, 1.0)
        perturbed = initial.detach().requires_grad_(True)
        for _ in range(int(adversarial_steps)):
            batch, noise, _ = _batch_from_images(indices, perturbed)
            actions = policy._get_action_chunk(batch, noise=noise)
            diff = actions[:, : int(n_eval_steps), :action_dim] - ref
            objective = torch_module.mean(diff ** 2)
            grad = torch_module.autograd.grad(objective, perturbed, retain_graph=False)[0]
            perturbed = _pgd_ascent_step(
                perturbed, base, grad,
                epsilon=float(adversarial_epsilon), learning_rate=float(adversarial_lr),
            ).detach().requires_grad_(True)
        return perturbed.detach()

    def _evaluate(step: int) -> dict[str, float]:
        with torch_module.no_grad():
            corrupt_rng = np.random.default_rng(int(seed) + 2024)
            clean_rng = np.random.default_rng(int(seed) + 2025)
            corrupt_mse = float(
                _forward_mse(val_indices, [True] * len(val_indices), corrupt_rng).item()
            )
            clean_mse = float(
                _forward_mse(val_indices, [False] * len(val_indices), clean_rng).item()
            )
        return {"step": int(step), "corrupt_mse": corrupt_mse, "clean_mse": clean_mse}

    history: list[dict[str, float]] = [_evaluate(0)]
    _, clean_limit = _select_best_checkpoint(
        history, max_clean_ratio=max_clean_ratio, clean_tol=clean_tol
    )
    best_entry = history[0]
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in policy.named_parameters() if "lora_" in key
    }

    optimizer = torch_optim.AdamW(lora_params, lr=float(learning_rate), weight_decay=float(weight_decay))
    scheduler = torch_lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(steps)))
    rng = np.random.default_rng(int(seed) + 777)
    train_losses: list[float] = []
    eval_every = max(1, int(val_eval_every))
    for step in range(1, int(steps) + 1):
        indices = rng.choice(
            train_indices, size=int(batch_size), replace=len(train_indices) < int(batch_size)
        ).tolist()
        corrupt_losses = []
        for _view in range(int(corrupt_views)):
            corrupt_flags = rng.random(len(indices)) < float(corrupt_fraction)
            corrupt_losses.append(_forward_mse(indices, corrupt_flags, rng))
        corrupt_loss = _aggregate_corrupt_losses(corrupt_losses, corruption_aggregation)
        adversarial_loss = None
        if int(adversarial_steps) > 0:
            adv_images = _adversarial_images(indices, rng)
            adversarial_loss = _forward_mse_images(indices, adv_images)
        clean_loss = _forward_mse(indices, [False] * len(indices), rng)
        clean_excess = torch_module.relu(clean_loss - float(clean_limit))
        loss = (
            float(corrupt_weight) * corrupt_loss
            + float(clean_weight) * clean_loss
            + float(clean_penalty_weight) * clean_excess
        )
        if adversarial_loss is not None:
            loss = loss + float(adversarial_weight) * adversarial_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip_norm > 0:
            torch_module.nn.utils.clip_grad_norm_(lora_params, float(grad_clip_norm))
        optimizer.step()
        scheduler.step()
        train_losses.append(float(loss.item()))
        if step % 25 == 0:
            adv_text = f" adv {float(adversarial_loss.item()):.5f}" if adversarial_loss is not None else ""
            print(
                f"LoRA step {step}/{steps} loss {train_losses[-1]:.5f} "
                f"corrupt {float(corrupt_loss.item()):.5f} clean {float(clean_loss.item()):.6f}{adv_text}",
                flush=True,
            )
        if step % eval_every == 0 or step == int(steps):
            history.append(_evaluate(step))
            candidate, _ = _select_best_checkpoint(
                history, max_clean_ratio=max_clean_ratio, clean_tol=clean_tol
            )
            if int(candidate["step"]) != int(best_entry["step"]):
                best_entry = candidate
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in policy.named_parameters() if "lora_" in key
                }
                print(
                    f"LoRA selected step {best_entry['step']} corrupt "
                    f"{best_entry['corrupt_mse']:.5f} clean {best_entry['clean_mse']:.6f}",
                    flush=True,
                )

    own_parameters = dict(policy.named_parameters())
    with torch_module.no_grad():
        for key, value in best_state.items():
            own_parameters[key].copy_(value)
    baseline_corrupt_mse = float(history[0]["corrupt_mse"])
    baseline_clean_mse = float(history[0]["clean_mse"])
    val_corrupt_mse = float(best_entry["corrupt_mse"])
    val_clean_mse = float(best_entry["clean_mse"])

    elapsed = round(time.time() - t0, 2)
    payload_meta = {
        "method": "lora_policy_adaptation",
        "base_model": str(model_dir),
        "lora_rank": int(lora_rank),
        "lora_alpha": float(lora_alpha),
        "target_substrings": list(target_substrings),
        "selected_modules": selected_modules,
        "lora_parameter_count": int(sum(p.numel() for p in lora_params)),
        "task_suite": task_suite,
        "task_ids": [int(t) for t in task_ids],
        "total_frames": int(len(cached)),
        "train_frames": int(len(train_indices)),
        "val_samples": int(len(val_indices)),
        "val_indices": [int(index) for index in val_indices],
        "steps": int(steps),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "corrupt_fraction": float(corrupt_fraction),
        "random_patch_prob": float(random_patch_prob),
        "clean_weight": float(clean_weight),
        "corrupt_weight": float(corrupt_weight),
        "val_eval_every": int(val_eval_every),
        "max_clean_ratio": float(max_clean_ratio),
        "clean_tol": float(clean_tol),
        "clean_penalty_weight": float(clean_penalty_weight),
        "grad_clip_norm": float(grad_clip_norm),
        "corrupt_views": int(corrupt_views),
        "corruption_aggregation": str(corruption_aggregation),
        "adversarial_steps": int(adversarial_steps),
        "adversarial_epsilon": float(adversarial_epsilon),
        "adversarial_lr": float(adversarial_lr),
        "adversarial_weight": float(adversarial_weight),
        "clean_mse_limit": round(float(clean_limit), 8),
        "best_step": int(best_entry["step"]),
        "checkpoints_evaluated": int(len(history)),
        "val_history": [
            {
                "step": int(row["step"]),
                "corrupt_mse": round(float(row["corrupt_mse"]), 6),
                "clean_mse": round(float(row["clean_mse"]), 6),
            }
            for row in history
        ],
        "val_action_mse_corrupt_before": round(baseline_corrupt_mse, 6),
        "val_action_mse_corrupt_after": round(val_corrupt_mse, 6),
        "val_action_mse_clean_before": round(baseline_clean_mse, 6),
        "val_action_mse_clean_after": round(val_clean_mse, 6),
        "final_train_loss": round(float(np.mean(train_losses[-20:])), 6) if train_losses else None,
        "seconds": elapsed,
        "seed": int(seed),
        "created_utc": utc_now(),
    }
    destination = save_lora_adapter(policy, out_path, payload_meta)
    return {
        "out_path": str(destination),
        "frames": int(len(train_indices)),
        "total_frames": int(len(cached)),
        "steps": int(steps),
        "best_step": int(best_entry["step"]),
        "checkpoints_evaluated": int(len(history)),
        "selected_modules": len(selected_modules),
        "lora_parameter_count": payload_meta["lora_parameter_count"],
        "val_action_mse_corrupt_before": payload_meta["val_action_mse_corrupt_before"],
        "val_action_mse_corrupt_after": payload_meta["val_action_mse_corrupt_after"],
        "val_action_mse_clean_before": payload_meta["val_action_mse_clean_before"],
        "val_action_mse_clean_after": payload_meta["val_action_mse_clean_after"],
        "seconds": elapsed,
        "started_utc": started,
    }
