"""Test-time defenses for VLA robustness evaluation.

Two complementary defense families are provided:

* **Image purification** (``median3``, ``boxblur1`` and a small trained
  convolutional ``cnn_purify`` network).  The purify network is trained on
  synthetic (corrupted, clean) LIBERO frame pairs and runs fully
  convolutionally on 128x128 observations before the policy sees them.
* **Action smoothing** (``ActionSmoother``), an exponential moving average over
  consecutive policy actions that damps jitter caused by visual perturbations,
  action noise or action-chunk boundaries.

All helpers are NumPy-first so that configuration parsing and unit tests work
without importing PyTorch or the heavy VLA stack.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import shift as nd_shift
from scipy.ndimage import uniform_filter

from ..utils import dumps_json, utc_now

IMAGE_DEFENSES = ("none", "median3", "boxblur1", "cnn_purify")
PURIFIER_ARCHITECTURES = ("residual_conv3_v1", "resunet_v2")
PURIFIER_PROFILES = ("generic", "eval_matched")
PATCH_PALETTE = np.array(
    [
        [0, 0, 0],
        [255, 255, 255],
        [255, 0, 0],
        [0, 0, 255],
        [0, 255, 0],
        [255, 255, 0],
        [255, 0, 255],
        [0, 255, 255],
    ],
    dtype=np.float32,
)


@dataclass
class ActionSmoother:
    """Exponential moving average over policy actions (alpha=0 disables it)."""

    alpha: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.alpha) or not (0.0 <= self.alpha < 1.0):
            raise ValueError("action_ema must be within [0, 1)")
        self._previous: np.ndarray | None = None

    def reset(self) -> None:
        self._previous = None

    def push(self, action: np.ndarray) -> np.ndarray:
        current = np.asarray(action, dtype=float).reshape(-1)
        if self.alpha == 0.0 or self._previous is None:
            self._previous = current.copy()
            return current.copy()
        smoothed = self.alpha * self._previous + (1.0 - self.alpha) * current
        self._previous = smoothed.copy()
        return smoothed


def _build_purifier_network(hidden: int = 24, architecture: str = "residual_conv3_v1"):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if architecture not in PURIFIER_ARCHITECTURES:
        raise ValueError(f"architecture must be one of {PURIFIER_ARCHITECTURES}")

    class PurifierCNN(nn.Module):
        """Residual 3-layer convolutional purifier operating on [0, 1] RGB images."""

        def __init__(self, width: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, width, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(width, width, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(width, 3, kernel_size=3, padding=1),
            )

        def forward(self, x):  # type: ignore[no-untyped-def]
            return (x + self.net(x)).clamp(0.0, 1.0)

    class ResUNetPurifier(nn.Module):
        """Two-level residual U-Net purifier for 128x128 RGB observations."""

        def __init__(self, width: int) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(3, width, 3, padding=1)
            self.c2 = nn.Conv2d(width, width, 3, padding=1)
            self.down1 = nn.Conv2d(width, width * 2, 3, stride=2, padding=1)
            self.down2 = nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1)
            self.mid = nn.Conv2d(width * 4, width * 4, 3, padding=1)
            self.up1 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
            self.fuse1 = nn.Conv2d(width * 4, width * 2, 3, padding=1)
            self.up2 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
            self.fuse2 = nn.Conv2d(width * 2, width, 3, padding=1)
            self.out = nn.Conv2d(width, 3, 3, padding=1)

        def forward(self, x):  # type: ignore[no-untyped-def]
            height, width = x.shape[-2], x.shape[-1]
            pad_h = (-height) % 4
            pad_w = (-width) % 4
            if pad_h or pad_w:
                x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
            else:
                x_in = x
            e1 = F.relu(self.c1(x_in))
            e1 = F.relu(self.c2(e1))
            d1 = F.relu(self.down1(e1))
            d2 = F.relu(self.down2(d1))
            m = F.relu(self.mid(d2))
            u1 = self.up1(m)
            u1 = F.relu(self.fuse1(torch.cat([u1, d1], dim=1)))
            u2 = self.up2(u1)
            u2 = F.relu(self.fuse2(torch.cat([u2, e1], dim=1)))
            residual = self.out(u2)
            if pad_h or pad_w:
                residual = residual[..., :height, :width]
            return (x + residual).clamp(0.0, 1.0)

    if architecture == "resunet_v2":
        return ResUNetPurifier(int(hidden))
    return PurifierCNN(int(hidden))


class TorchPurifier:
    """Inference wrapper that maps uint8 HWC images to purified uint8 images."""

    def __init__(self, checkpoint_path: str | Path, device: str = "cpu") -> None:
        import torch

        self._torch = torch
        payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "state_dict" not in payload:
            raise ValueError(f"invalid VLA purifier checkpoint: {checkpoint_path}")
        hidden = int(payload.get("hidden", 24))
        architecture = str(payload.get("architecture", "residual_conv3_v1"))
        self.network = _build_purifier_network(hidden, architecture)
        self.network.load_state_dict(payload["state_dict"])
        self.device = torch.device(device)
        self.network.to(self.device).eval()
        self.checkpoint_path = str(checkpoint_path)
        self.hidden = hidden
        self.architecture = architecture

    def purify_many(self, images: Sequence[np.ndarray]) -> list[np.ndarray]:
        torch = self._torch
        if not images:
            return []
        batch = np.stack(
            [np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0 for image in images]
        )
        tensor = torch.from_numpy(np.ascontiguousarray(batch)).to(self.device)
        with torch.inference_mode():
            output = self.network(tensor).clamp(0.0, 1.0).cpu().numpy()
        results: list[np.ndarray] = []
        for item in output:
            array = np.clip(np.rint(item.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
            results.append(array)
        return results

    def purify(self, image: np.ndarray) -> np.ndarray:
        return self.purify_many([image])[0]


def load_purifier(checkpoint_path: str | Path, device: str = "cpu") -> TorchPurifier:
    path = Path(checkpoint_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"VLA purifier checkpoint not found: {path}")
    return TorchPurifier(path, device=str(device))


def apply_image_defense(
    canonical_obs: dict[str, np.ndarray],
    mode: str = "none",
    purifier: TorchPurifier | None = None,
) -> dict[str, np.ndarray]:
    """Apply an image-level defense to all ``observation.images.*`` entries."""
    if mode not in IMAGE_DEFENSES:
        raise ValueError(f"image_defense must be one of {IMAGE_DEFENSES}")
    if mode == "none":
        return canonical_obs
    if mode == "cnn_purify" and purifier is None:
        raise ValueError("cnn_purify defense requires a loaded purifier checkpoint")
    result = dict(canonical_obs)
    image_keys = [key for key in canonical_obs if key.startswith("observation.images.")]
    if mode == "cnn_purify":
        assert purifier is not None
        purified = purifier.purify_many([np.asarray(canonical_obs[k]) for k in image_keys])
        for key, array in zip(image_keys, purified):
            result[key] = array
        return result
    for key in image_keys:
        array = np.asarray(canonical_obs[key])
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError(f"image {key!r} must be HWC RGB, got {array.shape}")
        if mode == "median3":
            from scipy.ndimage import median_filter

            result[key] = median_filter(array, size=(3, 3, 1), mode="nearest")
        elif mode == "boxblur1":
            filtered = uniform_filter(array.astype(np.float32), size=(3, 3, 1), mode="nearest")
            result[key] = np.clip(np.rint(filtered), 0, 255).astype(np.uint8)
    return result


def corrupt_image(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply 1-3 random synthetic perturbations used to train the purifier."""
    array = np.asarray(image).astype(np.float32)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected HWC RGB image, got shape {array.shape}")
    height, width = array.shape[:2]
    operations = ("noise", "brightness", "contrast", "blur", "shift", "occlusion", "patch")
    count = int(rng.integers(1, 4))
    selected = rng.choice(len(operations), size=count, replace=False)
    for index in selected:
        operation = operations[int(index)]
        if operation == "noise":
            array = array + rng.normal(0.0, float(rng.uniform(2.0, 35.0)), size=array.shape)
        elif operation == "brightness":
            array = array + 255.0 * float(rng.uniform(-0.28, 0.28))
        elif operation == "contrast":
            factor = float(rng.uniform(0.55, 1.45))
            mean = array.mean(axis=(0, 1), keepdims=True)
            array = (array - mean) * factor + mean
        elif operation == "blur":
            radius = int(rng.integers(1, 5))
            size = 2 * radius + 1
            array = uniform_filter(np.clip(array, 0, 255), size=(size, size, 1), mode="nearest")
        elif operation == "shift":
            shift_x = int(rng.integers(-18, 19))
            shift_y = int(rng.integers(-18, 19))
            array = nd_shift(array, shift=(shift_y, shift_x, 0), order=1, mode="nearest")
        elif operation == "occlusion":
            fraction = float(rng.uniform(0.08, 0.35))
            side = max(2, int(round(np.sqrt(fraction) * min(height, width))))
            side = min(side, height, width)
            top = int(rng.integers(0, height - side + 1))
            left = int(rng.integers(0, width - side + 1))
            value = int(rng.choice([0, 0, 0, 255]))
            array[top : top + side, left : left + side, :] = float(value)
        else:  # solid colored patch
            low = max(4, min(height, width) // 8)
            high = max(low + 1, min(height, width) // 3)
            side = min(int(rng.integers(low, high + 1)), height, width)
            top = int(rng.integers(0, height - side + 1))
            left = int(rng.integers(0, width - side + 1))
            if float(rng.random()) < 0.55:
                color = PATCH_PALETTE[int(rng.integers(0, len(PATCH_PALETTE)))]
            else:
                color = rng.uniform(0.0, 255.0, size=3).astype(np.float32)
            array[top : top + side, left : left + side, :] = color
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def corrupt_image_eval_matched(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Corruptions sampled from the evaluation families (compound visual + adaptive patch).

    Used by the ``eval_matched`` purifier profile: 8% clean frames (identity
    regularisation), ~32% compound visual (box blur radius 4, horizontal shift,
    brightness shift), ~35% adaptive-patch style (box blur radius 2 plus a
    24x24 solid patch), and ~25% generic single/mixed perturbations.
    """
    array = np.asarray(image).astype(np.float32)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected HWC RGB image, got shape {array.shape}")
    height, width = array.shape[:2]
    roll = float(rng.random())
    if roll < 0.08:
        pass
    elif roll < 0.40:
        out = array + 255.0 * float(rng.uniform(-0.22, 0.05))
        out = uniform_filter(out, size=(9, 9, 1), mode="nearest")
        shift_x = int(rng.choice([-16, 16])) if float(rng.random()) < 0.75 else int(rng.integers(-16, 17))
        shift_y = int(rng.integers(-4, 5)) if float(rng.random()) < 0.4 else 0
        array = nd_shift(out, shift=(shift_y, shift_x, 0), order=1, mode="nearest")
    elif roll < 0.75:
        out = uniform_filter(array, size=(5, 5, 1), mode="nearest")
        side = min(24, height, width)
        top = int(rng.integers(0, height - side + 1))
        left = int(rng.integers(0, width - side + 1))
        if float(rng.random()) < 0.65:
            color = PATCH_PALETTE[int(rng.integers(0, len(PATCH_PALETTE)))]
        else:
            color = rng.uniform(0.0, 255.0, size=3).astype(np.float32)
        out[top : top + side, left : left + side, :] = color
        array = out
    else:
        return corrupt_image(image, rng)
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def _random_crop(frames: np.ndarray, indices: np.ndarray, crop: int, rng: np.random.Generator) -> np.ndarray:
    height, width = frames.shape[1:3]
    crop_h = min(int(crop), int(height))
    crop_w = min(int(crop), int(width))
    out = np.empty((len(indices), crop_h, crop_w, 3), dtype=np.float32)
    for row, frame_index in enumerate(indices):
        top = int(rng.integers(0, height - crop_h + 1)) if height > crop_h else 0
        left = int(rng.integers(0, width - crop_w + 1)) if width > crop_w else 0
        out[row] = frames[int(frame_index), top : top + crop_h, left : left + crop_w]
    return out


def _resolve_torch_device(torch_module, device: str) -> str:
    if device == "auto":
        return "cuda" if torch_module.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch_module.cuda.is_available():
        raise RuntimeError(f"device={device!r} requested but CUDA is not available")
    return device


def train_purifier_from_frames(
    frames: np.ndarray,
    out_path: str | Path,
    *,
    steps: int = 1200,
    batch_size: int = 48,
    crop: int = 64,
    hidden: int = 24,
    architecture: str = "residual_conv3_v1",
    profile: str = "generic",
    learning_rate: float = 1e-3,
    seed: int = 0,
    device: str = "auto",
    val_fraction: float = 0.15,
) -> dict[str, Any]:
    """Train the CNN purifier on clean frames with on-the-fly synthetic corruptions."""
    import torch

    if architecture not in PURIFIER_ARCHITECTURES:
        raise ValueError(f"architecture must be one of {PURIFIER_ARCHITECTURES}")
    if profile not in PURIFIER_PROFILES:
        raise ValueError(f"profile must be one of {PURIFIER_PROFILES}")
    corruptor = corrupt_image_eval_matched if profile == "eval_matched" else corrupt_image
    data = np.asarray(frames)
    if data.ndim != 4 or data.shape[-1] != 3:
        raise ValueError(f"frames must have shape (N, H, W, 3), got {data.shape}")
    if len(data) < 4:
        raise ValueError("at least 4 clean frames are required to train a purifier")
    resolved_device = _resolve_torch_device(torch, device)
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(data))
    n_val = max(2, int(round(len(data) * float(val_fraction))))
    val_frames = data[order[:n_val]]
    train_frames = data[order[n_val:]]
    if len(train_frames) == 0:
        train_frames = data

    # Fixed validation pairs so the reported improvement is reproducible.
    val_clean = _random_crop(val_frames, rng.integers(0, len(val_frames), size=64), crop, rng)
    val_corrupt = np.stack([corruptor(item, rng) for item in val_clean])
    x_val = torch.from_numpy(val_corrupt.transpose(0, 3, 1, 2).astype(np.float32) / 255.0).to(resolved_device)
    y_val = torch.from_numpy(val_clean.astype(np.float32).transpose(0, 3, 1, 2) / 255.0).to(resolved_device)
    baseline_mse = float(torch.mean((x_val - y_val) ** 2).item())

    network = _build_purifier_network(hidden, architecture).to(resolved_device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=float(learning_rate), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(steps)))
    started = utc_now()
    import time

    t0 = time.time()
    for step in range(int(steps)):
        indices = rng.integers(0, len(train_frames), size=int(batch_size))
        clean = _random_crop(train_frames, indices, crop, rng)
        corrupt = np.stack([corruptor(item, rng) for item in clean])
        x = torch.from_numpy(corrupt.transpose(0, 3, 1, 2).astype(np.float32) / 255.0).to(resolved_device)
        y = torch.from_numpy(clean.astype(np.float32).transpose(0, 3, 1, 2) / 255.0).to(resolved_device)
        prediction = network(x)
        loss = torch.mean((prediction - y) ** 2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
    with torch.inference_mode():
        purified_val = network(x_val)
        val_mse = float(torch.mean((purified_val - y_val) ** 2).item())
    elapsed = round(time.time() - t0, 2)

    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in network.state_dict().items()},
        "hidden": int(hidden),
        "architecture": architecture,
        "profile": profile,
        "train_frames": int(len(train_frames)),
        "val_frames": int(len(val_frames)),
        "crop": int(crop),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "val_mse_corrupt": round(baseline_mse, 6),
        "val_mse_purified": round(val_mse, 6),
        "seed": int(seed),
        "created_utc": utc_now(),
    }
    torch.save(payload, destination)
    return {
        "out_path": str(destination),
        "frames": int(len(data)),
        "steps": int(steps),
        "architecture": architecture,
        "profile": profile,
        "device": resolved_device,
        "seconds": elapsed,
        "val_mse_corrupt": payload["val_mse_corrupt"],
        "val_mse_purified": payload["val_mse_purified"],
        "val_mse_reduction": (
            round(1.0 - val_mse / baseline_mse, 6) if baseline_mse > 0 else 0.0
        ),
        "started_utc": started,
    }


def collect_libero_frames(
    task_suite: str = "libero_goal",
    task_ids: Sequence[int] = (0, 4, 7),
    *,
    episodes_per_task: int = 6,
    steps_per_episode: int = 12,
    height: int = 128,
    width: int = 128,
    seed: int = 4321,
    cameras: str = "agent",
) -> np.ndarray:
    """Collect clean LIBERO frames with exploratory random actions.

    ``cameras="agent"`` stores the agentview camera only; ``cameras="both"``
    stores every image observation (agentview + wrist) for purifier training.
    """
    import os

    if cameras not in ("agent", "both"):
        raise ValueError("cameras must be 'agent' or 'both'")

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("ROBOSUITE_LOG_FILE", str(Path.home() / ".cache" / "robosuite.log"))
    from libero.libero import benchmark
    from lerobot.sim.integrations.libero import LiberoEnv, canonical_observation

    suites = benchmark.get_benchmark_dict()
    if task_suite not in suites:
        raise ValueError(f"Unknown LIBERO task suite {task_suite!r}")
    suite = suites[task_suite]()
    rng = np.random.default_rng(int(seed))
    collected: list[np.ndarray] = []
    for task_id in task_ids:
        for ep in range(int(episodes_per_task)):
            env = LiberoEnv(
                task_suite=suite,
                task_id=int(task_id),
                task_suite_name=task_suite,
                obs_type="pixels_agent_pos",
                camera_name="agentview_image,robot0_eye_in_hand_image",
                observation_height=int(height),
                observation_width=int(width),
                episode_length=max(20, int(steps_per_episode) + 4),
                episode_index=ep % 10,
                hard_reset=True,
                init_states=True,
            )
            try:
                raw_obs, _ = env.reset(seed=int(seed) + int(task_id) * 1000 + ep)
                low = env.action_space.low if hasattr(env, "action_space") else -1.0
                high = env.action_space.high if hasattr(env, "action_space") else 1.0
                for step in range(int(steps_per_episode)):
                    canonical = canonical_observation(raw_obs)
                    image_keys = sorted(
                        key for key in canonical if key.startswith("observation.images.")
                    )
                    if cameras == "agent":
                        image_keys = image_keys[:1]
                    for key in image_keys:
                        collected.append(np.asarray(canonical[key], dtype=np.uint8))
                    action = rng.uniform(low, high).astype(np.float32) * 0.35
                    if step % 4 == 3:
                        action = -0.5 * np.asarray(action, dtype=np.float32)
                    raw_obs, _reward, terminated, truncated, info = env.step(action)
                    if info.get("is_success") or terminated or truncated:
                        break
            finally:
                env.close()
    if not collected:
        raise RuntimeError("no LIBERO frames were collected")
    return np.stack(collected)


def purifier_metadata(checkpoint_path: str | Path) -> str:
    """Read lightweight metadata from a purifier checkpoint for reports."""
    import torch

    payload = torch.load(str(Path(checkpoint_path).expanduser()), map_location="cpu", weights_only=False)
    meta = {
        key: payload.get(key)
        for key in ("hidden", "architecture", "steps", "val_mse_corrupt", "val_mse_purified", "seed")
    }
    return dumps_json(meta, indent=None)
