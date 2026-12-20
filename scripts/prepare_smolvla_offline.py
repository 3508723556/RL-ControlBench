#!/usr/bin/env python3
"""Point a local SmolVLA checkpoint at a local SmolVLM2 directory for offline use.

SmolVLA checkpoints reference the VLM/tokenizer by its Hub name even though the
``model.safetensors`` file already contains the fine-tuned VLM weights.  In an
offline environment, patch ``vlm_model_name`` and the preprocessor tokenizer
name to a local SmolVLM2 config/tokenizer directory.  No weights are modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def prepare_smolvla_checkpoint(model_dir: Path, vlm_dir: Path) -> dict[str, object]:
    model_dir = model_dir.expanduser().resolve()
    vlm_dir = vlm_dir.expanduser().resolve()
    config_path = model_dir / "config.json"
    pre_path = model_dir / "policy_preprocessor.json"
    for required in (config_path, pre_path, model_dir / "model.safetensors"):
        if not required.exists():
            raise FileNotFoundError(f"missing expected SmolVLA checkpoint file: {required}")
    if not (vlm_dir / "tokenizer.json").exists():
        raise FileNotFoundError(f"missing tokenizer.json in VLM directory {vlm_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    previous_vlm = config.get("vlm_model_name")
    config["vlm_model_name"] = str(vlm_dir)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    pre = json.loads(pre_path.read_text(encoding="utf-8"))
    updated_steps = 0
    for step in pre.get("steps", []):
        if step.get("registry_name") == "tokenizer_processor":
            step.setdefault("config", {})["tokenizer_name"] = str(vlm_dir)
            updated_steps += 1
    pre_path.write_text(json.dumps(pre, indent=2) + "\n", encoding="utf-8")
    return {
        "model_dir": str(model_dir),
        "vlm_dir": str(vlm_dir),
        "previous_vlm_model_name": previous_vlm,
        "tokenizer_steps_updated": updated_steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local SmolVLA checkpoint directory")
    parser.add_argument("--vlm-dir", type=Path, required=True, help="Local SmolVLM2 config/tokenizer directory")
    args = parser.parse_args()
    print(json.dumps(prepare_smolvla_checkpoint(args.model_dir, args.vlm_dir), indent=2))


if __name__ == "__main__":
    main()
