import numpy as np
import pandas as pd
import pytest
import yaml

from rl_controlbench.embodied import (
    ActionDelayBuffer,
    ImagePerturbation,
    VLACondition,
    load_vla_config,
    parse_image_perturbation,
    perturb_action_noise,
    perturb_image,
    perturb_instruction,
    perturb_observation_images,
    summarize_vla_rows,
)


def _image():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)


def test_image_perturbations_are_deterministic_and_bounded():
    image = _image()
    assert np.array_equal(perturb_image(image, ImagePerturbation()), image)
    brighter = perturb_image(image, ImagePerturbation(brightness=0.1))
    assert brighter.mean() > image.mean()
    assert brighter.dtype == np.uint8
    blur = perturb_image(image, ImagePerturbation(blur_radius=2))
    assert blur.shape == image.shape
    cfg = ImagePerturbation(noise_std=20.0, occlusion_fraction=0.25)
    first = perturb_image(image, cfg, np.random.default_rng(7))
    second = perturb_image(image, cfg, np.random.default_rng(7))
    assert np.array_equal(first, second)
    assert not np.array_equal(first, image)
    dark_pixels = np.all(first == 0, axis=-1).sum()
    assert dark_pixels >= int(0.25 * 32 * 32)


def test_observation_images_and_camera_dropout():
    obs = {
        "observation.images.image": _image(),
        "observation.images.image2": _image(),
        "observation.state": np.zeros(8, dtype=np.float32),
    }
    cfg = ImagePerturbation(camera_dropout=("camera2",))
    result = perturb_observation_images(obs, cfg)
    assert np.array_equal(result["observation.images.image"], obs["observation.images.image"])
    assert result["observation.images.image2"].sum() == 0
    assert result["observation.state"] is obs["observation.state"]
    legacy = {
        "observation.images.camera1": _image(),
        "observation.images.camera2": _image(),
    }
    assert perturb_observation_images(legacy, ImagePerturbation(camera_dropout=("camera1",)))[
        "observation.images.camera1"
    ].sum() == 0
    with pytest.raises(ValueError):
        parse_image_perturbation({"camera_dropout": ["camera9"]})
    with pytest.raises(ValueError):
        parse_image_perturbation({"unknown": 1})


def test_geometric_camera_perturbations_are_deterministic():
    image = _image()
    shift_cfg = ImagePerturbation(shift_x=8, shift_y=-4)
    shifted = perturb_image(image, shift_cfg)
    assert shifted.shape == image.shape and shifted.dtype == np.uint8
    assert not np.array_equal(shifted, image)
    assert np.array_equal(shifted, perturb_image(image, shift_cfg))
    rotated = perturb_image(image, ImagePerturbation(rotate_deg=12.0))
    assert rotated.shape == image.shape and rotated.dtype == np.uint8
    assert not np.array_equal(rotated, image)
    combined = perturb_image(image, ImagePerturbation(shift_x=4, blur_radius=2, rotate_deg=5.0))
    assert combined.shape == image.shape
    with pytest.raises(ValueError):
        ImagePerturbation(shift_x=1.5)
    with pytest.raises(ValueError):
        ImagePerturbation(rotate_deg=float("nan"))


@pytest.mark.parametrize("mode", ["paraphrase", "typo", "distractor", "instruction_override", "truncate", "irrelevant"])
def test_language_modes_change_instruction(mode):
    text = "pick up the black bowl between the plate and the ramekin and place it on the plate"
    out = perturb_instruction(text, mode)
    assert out != text
    if mode == "paraphrase":
        assert out.startswith("Please ")
    if mode == "instruction_override":
        assert "do not move anything" in out
    if mode == "truncate":
        assert len(out.split()) < len(text.split())
    assert perturb_instruction(text, "none") == text
    with pytest.raises(ValueError):
        perturb_instruction(text, "bad_mode")


def test_action_delay_buffer_and_noise():
    buffer = ActionDelayBuffer(delay_steps=2, action_dim=3)
    outputs = [buffer.push(np.array([1.0, 2.0, 3.0]) * i) for i in range(1, 5)]
    assert np.allclose(outputs[0], 0.0)
    assert np.allclose(outputs[1], 0.0)
    assert np.allclose(outputs[2], [1.0, 2.0, 3.0])
    assert np.allclose(outputs[3], [2.0, 4.0, 6.0])
    buffer.reset()
    assert np.allclose(buffer.push(np.array([5.0, 5.0, 5.0])), 0.0)
    zero = ActionDelayBuffer(0, 3)
    assert np.allclose(zero.push(np.array([0.2, -0.1, 0.3])), [0.2, -0.1, 0.3])
    with pytest.raises(ValueError):
        zero.push(np.zeros(2))
    noisy = perturb_action_noise(np.zeros(4), 0.1, np.random.default_rng(0))
    replay = perturb_action_noise(np.zeros(4), 0.1, np.random.default_rng(0))
    assert np.allclose(noisy, replay)
    assert np.all(np.abs(noisy) <= 1.0)


def test_vla_config_and_summary(tmp_path):
    path = tmp_path / "vla.yaml"
    payload = {
        "name": "unit-vla",
        "model_path": "~/models/smolvla",
        "task_suite": "libero_spatial",
        "task_ids": [0, 1],
        "n_episodes": 2,
        "max_episode_steps": 120,
        "observation_height": 128,
        "observation_width": 128,
        "conditions": [
            {"name": "clean"},
            {"name": "blur", "image": {"blur_radius": 3}},
            {"name": "override", "language_mode": "instruction_override", "action_delay_steps": 2},
        ],
    }
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    config = load_vla_config(path)
    assert config.name == "unit-vla"
    assert len(config.conditions) == 3
    assert config.conditions[1].image.blur_radius == 3
    assert config.task_ids == [0, 1]
    rows = [
        {"condition": "clean", "success": True, "steps": 20, "wall_time_s": 1.0},
        {"condition": "clean", "success": True, "steps": 30, "wall_time_s": 1.5},
        {"condition": "blur", "success": False, "steps": 50, "wall_time_s": 2.0},
        {"condition": "blur", "success": True, "steps": 60, "wall_time_s": 2.5},
    ]
    summary = summarize_vla_rows(rows)
    assert set(summary["condition"]) == {"clean", "blur"}
    clean = summary[summary["condition"] == "clean"].iloc[0]
    assert clean["success_rate"] == pytest.approx(1.0)
    assert clean["n"] == 2 and clean["n_success"] == 2
    assert 0.0 <= clean["success_ci95_low"] <= clean["success_rate"] <= clean["success_ci95_high"] <= 1.0
    blurred = summary[summary["condition"] == "blur"].iloc[0]
    assert blurred["success_rate"] == pytest.approx(0.5)
    assert 0.0 < blurred["success_ci95_low"] < 0.5 < blurred["success_ci95_high"] < 1.0
    bad = dict(payload, conditions=[{"name": "x"}, {"name": "x"}])
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_vla_config(path)
    with pytest.raises(ValueError):
        VLACondition(name="bad", language_mode="nope")
