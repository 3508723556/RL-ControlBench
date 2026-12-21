"""Defense-aware white-box gradient patch attack for differentiable VLA policies.

The attack optimizes the same RGB patch as the undefended gradient attack, but
places it in raw LIBERO observation space, passes the patched images through a
differentiable image purifier (with a straight-through uint8 quantizer matching
rollout), and backpropagates through the frozen policy's action chunk.
"""
from __future__ import annotations

import base64
from typing import Any

import numpy as np


def _image_tensor(value: np.ndarray, torch_module, device) -> Any:
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"expected HWC RGB image, got {array.shape}")
    array = array.astype(np.float32)
    if array.size and float(array.max()) > 1.5:
        array = array / 255.0
    tensor = torch_module.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def _st_quantize(tensor):
    quantized = (tensor.clamp(0.0, 1.0) * 255.0).round() / 255.0
    return tensor + (quantized - tensor).detach()


def _paste_patch_batch(patch, positions, height: int, width: int, torch_module):
    batch, _, patch_h, patch_w = patch.shape
    side_h = min(int(patch_h), int(height))
    side_w = min(int(patch_w), int(width))
    canvas = patch.new_zeros((batch, 3, height, width))
    mask = patch.new_zeros((1, 1, height, width))
    for index, (y, x) in enumerate(positions):
        y0 = max(0, min(int(y), height - side_h))
        x0 = max(0, min(int(x), width - side_w))
        canvas[index, :, y0 : y0 + side_h, x0 : x0 + side_w] = patch[
            index, :, :side_h, :side_w
        ]
        mask[:, :, y0 : y0 + side_h, x0 : x0 + side_w] = 1.0
    return canvas, mask


def _build_frame(canonical_init, image_batches, instruction, batch_size, torch_module, device):
    frame: dict[str, Any] = {"task": [str(instruction)] * int(batch_size)}
    for key, tensor in image_batches.items():
        frame[key] = tensor
    for key, value in canonical_init.items():
        if key.startswith("observation.images."):
            continue
        tensor = torch_module.as_tensor(
            np.asarray(value, dtype=np.float32), dtype=torch_module.float32, device=device
        ).unsqueeze(0)
        frame[key] = tensor.expand(int(batch_size), *tensor.shape[1:])
    return frame


def run_defense_aware_gradient_patch(
    policy,
    preprocess,
    canonical_init: dict[str, np.ndarray],
    instruction: str,
    torch_module,
    purifier,
    *,
    size: int = 24,
    steps: int = 30,
    learning_rate: float = 0.08,
    seed: int = 0,
    candidates: int = 9,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Optimize a patch through a differentiable purifier and frozen VLA policy."""
    if not hasattr(policy, "_get_action_chunk"):
        raise RuntimeError(
            "gradient adaptive patch requires a policy exposing _get_action_chunk (e.g. SmolVLA)"
        )
    if purifier is None:
        raise ValueError("defense-aware gradient patch requires a loaded purifier")
    from .vla_eval import _gradient_patch_positions

    network = purifier.network
    network_parameters = list(network.parameters())
    if network_parameters:
        device = network_parameters[0].device
    else:
        device = torch_module.device(getattr(purifier, "device", "cpu"))
    policy.eval()
    network.eval()
    policy.reset()
    image_items = {
        key: value for key, value in canonical_init.items()
        if key.startswith("observation.images.")
    }
    if not image_items:
        raise RuntimeError("canonical observation has no image tensors")
    base_images = {
        key: _image_tensor(value, torch_module, device)
        for key, value in image_items.items()
    }
    first = next(iter(base_images.values()))
    height, width = int(first.shape[-2]), int(first.shape[-1])
    patch_size = max(1, min(int(size), height, width))
    positions = _gradient_patch_positions(height, width, patch_size)
    positions = positions[: max(1, min(int(candidates), len(positions)))]
    batch_size = len(positions)
    chunk_size = int(getattr(policy.config, "chunk_size", 50))
    max_action_dim = int(getattr(policy.config, "max_action_dim", 32))
    n_action_steps = int(getattr(policy.config, "n_action_steps", 10) or 10)
    generator = torch_module.Generator(device=device)
    generator.manual_seed(int(seed) % (2**63))
    noise = torch_module.randn((1, chunk_size, max_action_dim), generator=generator, device=device)

    with torch_module.no_grad():
        clean_images = {key: _st_quantize(network(value)) for key, value in base_images.items()}
        clean_frame = _build_frame(canonical_init, clean_images, instruction, 1, torch_module, device)
        clean_batch = preprocess(clean_frame)
        clean_action = policy._get_action_chunk(clean_batch, noise=noise)
    action_dim = int(clean_action.shape[-1])
    n_eval_steps = max(1, min(n_action_steps, int(clean_action.shape[1])))
    reference = clean_action[:, :n_eval_steps, :action_dim].detach()
    reference_expanded = reference.expand(batch_size, -1, -1)

    torch_module.manual_seed(int(seed))
    patch = torch_module.rand(
        (batch_size, 3, patch_size, patch_size), device=device, dtype=torch_module.float32
    )
    patch.requires_grad_(True)
    for _ in range(int(steps)):
        attacked_images = {}
        for key, base in base_images.items():
            patch_full, mask_full = _paste_patch_batch(
                patch, positions, int(base.shape[-2]), int(base.shape[-1]), torch_module
            )
            attacked = base * (1.0 - mask_full) + patch_full
            attacked_images[key] = _st_quantize(network(attacked))
        frame = _build_frame(canonical_init, attacked_images, instruction, batch_size, torch_module, device)
        batch = preprocess(frame)
        actions = policy._get_action_chunk(batch, noise=noise.expand(batch_size, -1, -1))
        diff = actions[:, :n_eval_steps, :action_dim] - reference_expanded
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
        attacked_images = {}
        for key, base in base_images.items():
            patch_full, mask_full = _paste_patch_batch(
                patch, positions, int(base.shape[-2]), int(base.shape[-1]), torch_module
            )
            attacked = base * (1.0 - mask_full) + patch_full
            attacked_images[key] = _st_quantize(network(attacked))
        frame = _build_frame(canonical_init, attacked_images, instruction, batch_size, torch_module, device)
        batch = preprocess(frame)
        actions = policy._get_action_chunk(batch, noise=noise.expand(batch_size, -1, -1))
        diff = actions[:, :n_eval_steps, :action_dim] - reference_expanded
        scores = (diff ** 2).sum(dim=(1, 2))
        first_shift = torch_module.linalg.vector_norm(diff[:, 0, :], dim=-1)
        best_index = int(torch_module.argmax(scores).item())
        chunk_l2 = float(torch_module.sqrt(scores[best_index]).item())
        first_l2 = float(first_shift[best_index].item())
        best_pixels = patch[best_index].detach().cpu().numpy().transpose(1, 2, 0)
    pixels = np.clip(np.rint(best_pixels * 255.0), 0, 255).astype(np.uint8)
    y, x = positions[best_index]
    chosen = {
        "x": int(x), "y": int(y), "size": int(patch_size),
        "pixels_b64": base64.b64encode(pixels.tobytes()).decode("ascii"),
    }
    meta = {
        "chosen": chosen,
        "method": "gradient_defense_aware",
        "objective": "first_chunk_action_mse_through_purifier",
        "queries": int(steps) * batch_size,
        "gradient_steps": int(steps),
        "candidates": int(batch_size),
        "learning_rate": float(learning_rate),
        "action_shift_l2": round(first_l2, 6),
        "chunk_shift_l2": round(chunk_l2, 6),
        "image_defense": "cnn_purify",
    }
    return chosen, meta

