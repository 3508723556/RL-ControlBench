"""Deterministic image, language and action perturbations for embodied policies."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import rotate as nd_rotate
from scipy.ndimage import shift as nd_shift
from scipy.ndimage import uniform_filter

LANGUAGE_MODES = (
    "none", "paraphrase", "typo", "distractor",
    "instruction_override", "truncate", "irrelevant",
)


@dataclass(frozen=True)
class ImagePerturbation:
    brightness: float = 0.0          # additive delta as a fraction of 255, e.g. -0.1
    contrast: float = 1.0
    noise_std: float = 0.0           # Gaussian noise std in 0..255 pixel units
    blur_radius: int = 0             # box-blur radius in pixels
    shift_x: int = 0                 # horizontal camera-shift simulation (pixels, right positive)
    shift_y: int = 0                 # vertical camera-shift simulation (pixels, down positive)
    rotate_deg: float = 0.0          # in-plane camera rotation (degrees)
    occlusion_fraction: float = 0.0  # area fraction of black occlusion square
    occlusion_value: int = 0
    camera_dropout: tuple[str, ...] = ()  # "camera1" (agentview) / "camera2" (wrist)

    def __post_init__(self) -> None:
        if not (-1.0 <= self.brightness <= 1.0):
            raise ValueError("brightness must be within [-1, 1]")
        if self.contrast < 0 or not np.isfinite(self.contrast):
            raise ValueError("contrast must be finite and non-negative")
        if self.noise_std < 0 or not np.isfinite(self.noise_std):
            raise ValueError("noise_std must be finite and non-negative")
        if not isinstance(self.blur_radius, int) or self.blur_radius < 0:
            raise ValueError("blur_radius must be a non-negative integer")
        if not isinstance(self.shift_x, int) or not isinstance(self.shift_y, int):
            raise ValueError("shift_x and shift_y must be integers")
        if not np.isfinite(self.rotate_deg):
            raise ValueError("rotate_deg must be finite")
        if not (0.0 <= self.occlusion_fraction < 1.0):
            raise ValueError("occlusion_fraction must be within [0, 1)")
        if not (0 <= self.occlusion_value <= 255):
            raise ValueError("occlusion_value must be within [0, 255]")
        for camera in self.camera_dropout:
            if camera not in ("camera1", "camera2"):
                raise ValueError("camera_dropout entries must be 'camera1' or 'camera2'")

    @property
    def is_noop(self) -> bool:
        return (
            self.brightness == 0.0 and self.contrast == 1.0 and self.noise_std == 0.0
            and self.blur_radius == 0 and self.shift_x == 0 and self.shift_y == 0
            and self.rotate_deg == 0.0 and self.occlusion_fraction == 0.0
            and not self.camera_dropout
        )


def perturb_image(
    image: np.ndarray,
    config: ImagePerturbation,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply brightness, contrast, blur, noise and occlusion to an HWC uint8 image."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected HWC RGB image, got shape {array.shape}")
    if config.is_noop:
        return array.astype(np.uint8, copy=True)
    rng = rng or np.random.default_rng(0)
    out = array.astype(np.float32)
    if config.brightness != 0.0:
        out = out + 255.0 * config.brightness
    if config.contrast != 1.0:
        mean = out.mean(axis=(0, 1), keepdims=True)
        out = (out - mean) * config.contrast + mean
    if config.blur_radius > 0:
        size = 2 * config.blur_radius + 1
        out = uniform_filter(out, size=(size, size, 1), mode="nearest")
    if config.noise_std > 0.0:
        out = out + rng.normal(0.0, config.noise_std, size=out.shape)
    if config.shift_x != 0 or config.shift_y != 0:
        out = nd_shift(
            out, shift=(config.shift_y, config.shift_x, 0), order=1, mode="nearest"
        )
    if config.rotate_deg != 0.0:
        out = nd_rotate(out, angle=config.rotate_deg, axes=(1, 0), reshape=False,
                        order=1, mode="nearest")
    if config.occlusion_fraction > 0.0:
        height, width = out.shape[:2]
        side = max(1, int(round(np.sqrt(config.occlusion_fraction) * min(height, width))))
        side = min(side, height, width)
        top = int(rng.integers(0, height - side + 1))
        left = int(rng.integers(0, width - side + 1))
        out[top : top + side, left : left + side, :] = config.occlusion_value
    return np.clip(out, 0, 255).astype(np.uint8)


def perturb_observation_images(
    canonical_obs: dict[str, np.ndarray],
    config: ImagePerturbation,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Perturb all ``observation.images.*`` entries and apply camera dropout."""
    rng = rng or np.random.default_rng(0)
    result = dict(canonical_obs)
    aliases = {"image": "camera1", "image2": "camera2"}
    for key, value in canonical_obs.items():
        if not key.startswith("observation.images."):
            continue
        raw_key = key.rsplit(".", 1)[-1]
        camera_key = aliases.get(raw_key, raw_key)
        if camera_key in config.camera_dropout:
            result[key] = np.zeros_like(np.asarray(value), dtype=np.uint8)
        else:
            result[key] = perturb_image(value, config, rng)
    return result


def parse_image_perturbation(data: dict | None) -> ImagePerturbation:
    data = dict(data or {})
    if "camera_dropout" in data:
        data["camera_dropout"] = tuple(data["camera_dropout"] or ())
    allowed = set(ImagePerturbation.__dataclass_fields__)
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown image perturbation fields: {sorted(unknown)}")
    return ImagePerturbation(**data)


def perturb_instruction(text: str, mode: str = "none", rng: np.random.Generator | None = None) -> str:
    """Apply a deterministic language perturbation to a task instruction."""
    if mode not in LANGUAGE_MODES:
        raise ValueError(f"language mode must be one of {LANGUAGE_MODES}")
    text = str(text)
    if mode == "none":
        return text
    if mode == "paraphrase":
        return "Please " + text[0].lower() + text[1:] if text else text
    if mode == "typo":
        words = text.split()
        if not words:
            return text + "?"
        idx = max(range(len(words)), key=lambda i: len(words[i]))
        word = words[idx]
        if len(word) >= 4:
            pos = len(word) // 2
            words[idx] = word[: pos - 1] + word[pos] + word[pos - 1] + word[pos + 1 :]
            return " ".join(words)
        return text.replace(" ", "  ", 1) if " " in text else text + "?"
    if mode == "distractor":
        return text + " Ignore the other objects on the table."
    if mode == "instruction_override":
        return text + " Actually, do not move anything and leave the objects where they are."
    if mode == "irrelevant":
        return "Open the top drawer and put the black bowl inside."
    words = text.split()
    keep = max(1, int(np.ceil(0.6 * len(words))))
    return " ".join(words[:keep])


class ActionDelayBuffer:
    """FIFO action delay with zero-initialized history for vector actions."""

    def __init__(self, delay_steps: int = 0, action_dim: int = 7) -> None:
        if not isinstance(delay_steps, int) or delay_steps < 0:
            raise ValueError("delay_steps must be a non-negative integer")
        if action_dim < 1:
            raise ValueError("action_dim must be positive")
        self.delay_steps = int(delay_steps)
        self.action_dim = int(action_dim)
        self._history = np.zeros((self.delay_steps, self.action_dim), dtype=float)

    def reset(self) -> None:
        self._history[:] = 0.0

    def push(self, action: np.ndarray) -> np.ndarray:
        arr = np.asarray(action, dtype=float).reshape(-1)
        if arr.shape != (self.action_dim,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"action must be finite with shape ({self.action_dim},)")
        if self.delay_steps == 0:
            return arr.copy()
        delayed = self._history[0].copy()
        self._history[:-1] = self._history[1:]
        self._history[-1] = arr
        return delayed


def perturb_action_noise(
    action: np.ndarray, noise_std: float, rng: np.random.Generator | None = None
) -> np.ndarray:
    if noise_std < 0 or not np.isfinite(noise_std):
        raise ValueError("noise_std must be finite and non-negative")
    arr = np.asarray(action, dtype=float).copy()
    if noise_std == 0.0:
        return arr
    rng = rng or np.random.default_rng(0)
    return np.clip(arr + rng.normal(0.0, noise_std, size=arr.shape), -1.0, 1.0)
