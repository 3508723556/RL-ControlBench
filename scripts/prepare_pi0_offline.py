#!/usr/bin/env python3
"""Prepare a local lerobot/pi0 LIBERO checkpoint for offline LeRobot >= 0.7 evaluation.

This handles both checkpoint layouts used by LeRobot:

* ``lerobot/pi0_libero_finetuned_v044`` already ships processor state files and
  feature schemas; only the tokenizer path needs to point to a local directory.
* ``lerobot/pi0_libero_base`` (the old ``lerobot/pi0_libero`` target) stores the
  per-dataset normalization mean/std buffers inside ``model.safetensors`` and
  references ``google/paligemma-3b-pt-224`` remotely. When those legacy buffers
  are present, this script extracts them into the processor state files expected
  by ``make_pre_post_processors``.

Model weights are never modified. ``rlcb vla-eval`` loads pi0 with ``strict=False``
only when legacy normalization buffers are detected, so all model weights still
have to match the current LeRobot architecture.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

LEGACY_BUFFERS = {
    "observation.state.mean": "normalize_inputs.buffer_observation_state.mean",
    "observation.state.std": "normalize_inputs.buffer_observation_state.std",
    "action.mean": "normalize_targets.buffer_action.mean",
    "action.std": "normalize_targets.buffer_action.std",
}


def prepare_pi0_checkpoint(model_dir: Path, tokenizer_dir: Path) -> dict[str, object]:
    model_dir = model_dir.expanduser().resolve()
    tokenizer_dir = tokenizer_dir.expanduser().resolve()
    weights_path = model_dir / "model.safetensors"
    pre_path = model_dir / "policy_preprocessor.json"
    post_path = model_dir / "policy_postprocessor.json"
    for required in (weights_path, pre_path, post_path):
        if not required.exists():
            raise FileNotFoundError(f"missing expected pi0 checkpoint file: {required}")
    if not (tokenizer_dir / "tokenizer.json").exists():
        raise FileNotFoundError(f"missing PaliGemma tokenizer.json in {tokenizer_dir}")

    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
    legacy_present = any(key in keys for key in LEGACY_BUFFERS.values())

    pre = json.loads(pre_path.read_text(encoding="utf-8"))
    post = json.loads(post_path.read_text(encoding="utf-8"))
    pre_name = "policy_preprocessor_step_5_normalizer_processor.safetensors"
    post_name = "policy_postprocessor_step_1_unnormalizer_processor.safetensors"
    extracted: dict[str, object] = {}

    if legacy_present:
        state = load_file(str(weights_path))
        norm = {
            dst: state[src].detach().float().contiguous() for dst, src in LEGACY_BUFFERS.items()
        }
        save_file(norm, str(model_dir / pre_name))
        save_file(norm, str(model_dir / post_name))
        features = {
            "observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
            "observation.images.image2": {"type": "VISUAL", "shape": [3, 256, 256]},
            "observation.state": {"type": "STATE", "shape": [8]},
            "action": {"type": "ACTION", "shape": [7]},
        }
        if int(json.loads((model_dir / "config.json").read_text(encoding="utf-8")).get("empty_cameras", 0)):
            features["observation.images.empty_camera_0"] = {"type": "VISUAL", "shape": [3, 224, 224]}
        norm_map = {"VISUAL": "IDENTITY", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"}
        for step in pre.get("steps", []):
            if step.get("registry_name") == "normalizer_processor":
                step.setdefault("config", {})["features"] = features
                step["config"]["norm_map"] = norm_map
                step["state_file"] = pre_name
        for step in post.get("steps", []):
            if step.get("registry_name") == "unnormalizer_processor":
                step.setdefault("config", {})["features"] = features
                step["config"]["norm_map"] = norm_map
                step["state_file"] = post_name
        extracted = {key: tuple(value.shape) for key, value in norm.items()}
    else:
        for step in pre.get("steps", []):
            if step.get("registry_name") == "normalizer_processor":
                state_file = step.get("state_file")
                if not state_file or not (model_dir / state_file).exists():
                    raise FileNotFoundError(
                        f"checkpoint has no legacy buffers and normalizer state file is missing: {state_file}"
                    )
        for step in post.get("steps", []):
            if step.get("registry_name") == "unnormalizer_processor":
                state_file = step.get("state_file")
                if not state_file or not (model_dir / state_file).exists():
                    raise FileNotFoundError(
                        f"checkpoint has no legacy buffers and unnormalizer state file is missing: {state_file}"
                    )

    for step in pre.get("steps", []):
        name = step.get("registry_name")
        config = step.setdefault("config", {})
        if name == "tokenizer_processor":
            config["tokenizer_name"] = str(tokenizer_dir)
        elif name == "device_processor":
            config["device"] = "cuda"
    pre_path.write_text(json.dumps(pre, indent=2) + "\n", encoding="utf-8")
    post_path.write_text(json.dumps(post, indent=2) + "\n", encoding="utf-8")
    return {
        "model_dir": str(model_dir),
        "tokenizer_dir": str(tokenizer_dir),
        "legacy_buffers_extracted": bool(legacy_present),
        "extracted_shapes": extracted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local pi0 checkpoint directory")
    parser.add_argument("--tokenizer-dir", type=Path, required=True, help="Local PaliGemma tokenizer dir")
    args = parser.parse_args()
    info = prepare_pi0_checkpoint(args.model_dir, args.tokenizer_dir)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
