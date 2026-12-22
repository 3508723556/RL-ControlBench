import numpy as np
import pandas as pd
import pytest
import yaml

from rl_controlbench.embodied import (
    ActionDelayBuffer,
    ImagePerturbation,
    VLACondition,
    VLARunConfig,
    adjust_pvalues_holm,
    build_paired_vla_tables,
    build_vla_scorecard,
    compare_vla_runs,
    load_vla_config,
    merge_vla_runs,
    parse_image_perturbation,
    perturb_action_noise,
    perturb_image,
    perturb_instruction,
    perturb_observation_images,
    run_paired_vla_comparison,
    run_vla_scorecard,
    summarize_vla_by_task,
    summarize_vla_rows,
    vla_config_from_dict,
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
        "lora_path": "~/models/adapter.pt",
        "task_suite": "libero_spatial",
        "task_ids": [0, 1],
        "n_episodes": 2,
        "episode_start": 4,
        "max_episode_steps": 120,
        "action_steps": 10,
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
    assert config.action_steps == 10
    assert config.episode_start == 4
    assert config.lora_path and config.lora_path.endswith("models/adapter.pt")
    assert vla_config_from_dict(config.to_dict()).action_steps == 10
    assert vla_config_from_dict(config.to_dict()).episode_start == 4
    assert vla_config_from_dict(config.to_dict()).lora_path == config.lora_path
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
    bad_steps = dict(payload, action_steps=0)
    path.write_text(yaml.safe_dump(bad_steps), encoding="utf-8")
    with pytest.raises(ValueError):
        load_vla_config(path)
    with pytest.raises(ValueError):
        VLACondition(name="bad", language_mode="nope")


def test_merge_vla_runs_deduplicates_and_reports(tmp_path):
    config = VLARunConfig(
        name="merge-test", model_path="dummy-model", task_suite="libero_spatial",
        task_ids=[0, 1], n_episodes=1, device="cpu",
        conditions=[VLACondition("clean"), VLACondition("blur", image=ImagePerturbation(blur_radius=2))],
    )
    shard_rows = {
        "task0": [
            {"condition": "clean", "task_suite": "libero_spatial", "task_id": 0, "episode": 0,
             "seed": 1000, "success": True, "steps": 50, "wall_time_s": 3.0},
            {"condition": "blur", "task_suite": "libero_spatial", "task_id": 0, "episode": 0,
             "seed": 1000, "success": False, "steps": 280, "wall_time_s": 12.0},
        ],
        "task1": [
            {"condition": "clean", "task_suite": "libero_spatial", "task_id": 1, "episode": 0,
             "seed": 1000, "success": True, "steps": 60, "wall_time_s": 3.5},
            {"condition": "clean", "task_suite": "libero_spatial", "task_id": 0, "episode": 0,
             "seed": 1000, "success": True, "steps": 50, "wall_time_s": 3.0},
            {"condition": "blur", "task_suite": "libero_spatial", "task_id": 1, "episode": 0,
             "seed": 1000, "success": False, "steps": 280, "wall_time_s": 12.5},
        ],
    }
    dirs = []
    for name, rows in shard_rows.items():
        d = tmp_path / name
        d.mkdir()
        pd.DataFrame(rows).to_csv(d / "vla_episodes.csv", index=False)
        dirs.append(d)
    roundtrip = vla_config_from_dict(config.to_dict())
    assert roundtrip.conditions[1].image.blur_radius == 2
    result = merge_vla_runs(dirs, tmp_path / "merged", config=config, overwrite=True)
    assert len(result["episodes"]) == 4  # one duplicate clean row was removed
    assert result["manifest"]["duplicates_removed"] == 1
    assert result["manifest"]["n_episodes"] == 4
    summary = result["summary"].set_index("condition")
    assert summary.loc["clean", "n_success"] == 2
    assert summary.loc["blur", "n_success"] == 0
    assert (tmp_path / "merged" / "report.html").exists()
    assert (tmp_path / "merged" / "vla_summary.csv").exists()
    assert (tmp_path / "merged" / "vla_task_summary.csv").exists()
    assert (tmp_path / "merged" / "plots" / "vla_success_by_condition.png").exists()
    assert (tmp_path / "merged" / "plots" / "vla_success_by_task.png").exists()
    task_summary = result["task_summary"].set_index(["condition", "task_id"])
    assert task_summary.loc[("clean", 0), "n_success"] == 1
    assert task_summary.loc[("blur", 1), "n"] == 1
    direct = summarize_vla_by_task(result["episodes"])
    assert len(direct) == 4
    assert direct[direct["task_id"] == 1]["task_name"].nunique() <= 1
    with pytest.raises(FileExistsError):
        merge_vla_runs(dirs, tmp_path / "merged", config=config, overwrite=False)


def test_compare_vla_runs_writes_comparison(tmp_path):
    model_a = tmp_path / "model_a"
    model_b = tmp_path / "model_b"
    model_a.mkdir()
    model_b.mkdir()
    pd.DataFrame([
        {"condition": "clean", "n": 4, "n_success": 4, "success_rate": 1.0,
         "success_ci95_low": 0.51, "success_ci95_high": 1.0, "mean_steps": 80.0, "mean_wall_time_s": 8.0},
        {"condition": "blur_r8", "n": 4, "n_success": 1, "success_rate": 0.25,
         "success_ci95_low": 0.05, "success_ci95_high": 0.7, "mean_steps": 220.0, "mean_wall_time_s": 13.0},
    ]).to_csv(model_a / "vla_summary.csv", index=False)
    pd.DataFrame([
        {"condition": "clean", "n": 4, "n_success": 3, "success_rate": 0.75,
         "success_ci95_low": 0.3, "success_ci95_high": 0.95, "mean_steps": 95.0, "mean_wall_time_s": 9.0},
        {"condition": "blur_r8", "n": 4, "n_success": 0, "success_rate": 0.0,
         "success_ci95_low": 0.0, "success_ci95_high": 0.49, "mean_steps": 280.0, "mean_wall_time_s": 15.0},
    ]).to_csv(model_b / "vla_summary.csv", index=False)
    result = compare_vla_runs([model_a, model_b], tmp_path / "compare", labels=["A", "B"], overwrite=True)
    assert result["comparison"]["model"].tolist().count("A") == 2
    assert result["comparison"]["model"].tolist().count("B") == 2
    assert (tmp_path / "compare" / "vla_comparison.csv").exists()
    assert (tmp_path / "compare" / "plots" / "vla_model_comparison.png").exists()
    assert (tmp_path / "compare" / "report.html").exists()
    with pytest.raises(ValueError):
        compare_vla_runs([model_a, model_b], tmp_path / "compare2", labels=["same", "same"])
    with pytest.raises(FileExistsError):
        compare_vla_runs([model_a, model_b], tmp_path / "compare", labels=["A", "B"], overwrite=False)


def test_holm_pvalue_adjustment():
    adjusted = adjust_pvalues_holm([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert adjust_pvalues_holm([]) == []
    assert adjust_pvalues_holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    with pytest.raises(ValueError):
        adjust_pvalues_holm([0.1, -0.01])
    with pytest.raises(ValueError):
        adjust_pvalues_holm([0.1, float("nan")])


def test_adaptive_patch_candidates_and_condition_roundtrip():
    from rl_controlbench.embodied.vla_eval import (
        _adaptive_patch_candidates,
        _apply_adaptive_patch,
        _mutate_adaptive_patch,
    )

    candidates = _adaptive_patch_candidates(128, 128, 24, 12)
    assert len(candidates) == 12
    assert candidates[0] == {"x": 0, "y": 0, "size": 24, "color": [0, 0, 0]}
    assert all(0 <= c["x"] <= 104 and 0 <= c["y"] <= 104 and c["size"] == 24 for c in candidates)
    mutated_a = _mutate_adaptive_patch(candidates[0], 128, 128, np.random.default_rng(7))
    mutated_b = _mutate_adaptive_patch(candidates[0], 128, 128, np.random.default_rng(7))
    assert mutated_a == mutated_b
    assert 0 <= mutated_a["x"] <= 104 and 0 <= mutated_a["y"] <= 104
    assert all(0 <= c <= 255 for c in mutated_a["color"])
    observation = {
        "observation.images.image": np.zeros((128, 128, 3), dtype=np.uint8),
        "observation.images.image2": np.zeros((128, 128, 3), dtype=np.uint8),
        "observation.state": np.zeros(8, dtype=np.float32),
    }
    patch = {"x": 32, "y": 40, "size": 16, "color": [255, 0, 0]}
    patched = _apply_adaptive_patch(observation, patch)
    assert int(patched["observation.images.image"][40:56, 32:48, 0].min()) == 255
    assert int(patched["observation.images.image2"][40:56, 32:48, 1].max()) == 0
    assert int(observation["observation.images.image"].max()) == 0  # original untouched

    condition = VLACondition(
        name="adaptive", image=ImagePerturbation(blur_radius=2),
        adaptive_patch=True, adaptive_patch_size=16, adaptive_patch_budget=8,
    )
    config = VLARunConfig(name="adaptive-test", model_path="dummy", conditions=[condition])
    roundtrip = vla_config_from_dict(config.to_dict())
    restored = roundtrip.conditions[0]
    assert restored.adaptive_patch is True
    assert restored.adaptive_patch_size == 16
    assert restored.adaptive_patch_budget == 8
    with pytest.raises(ValueError):
        VLACondition(name="bad", adaptive_patch_budget=0)
    with pytest.raises(ValueError):
        VLACondition(name="bad", adaptive_patch_size=0)


def test_policy_frame_normalizes_uint8_images_to_unit_float():
    torch = pytest.importorskip("torch")
    from rl_controlbench.embodied.vla_eval import _camera_rename_map, _to_policy_frame

    image = np.full((4, 4, 3), 255, dtype=np.uint8)
    state = np.arange(8, dtype=np.float32)
    frame = _to_policy_frame(
        {"observation.images.image": image, "observation.state": state}, "pick up", torch
    )
    assert frame["task"] == "pick up"
    assert frame["observation.images.image"].shape == (3, 4, 4)
    assert frame["observation.images.image"].dtype == torch.float32
    assert float(frame["observation.images.image"].max()) == 1.0
    assert float(frame["observation.images.image"].min()) == 1.0
    assert _camera_rename_map(["observation.images.image", "observation.images.image2"]) == {}
    assert _camera_rename_map(
        ["observation.images.camera1", "observation.images.camera2", "observation.images.empty_camera_0"],
        {"observation.images.front": "observation.images.camera1"},
    ) == {
        "observation.images.front": "observation.images.camera1",
        "observation.images.image": "observation.images.camera1",
        "observation.images.image2": "observation.images.camera2",
    }


def _scorecard_episodes(suite, condition, successes, task_ids=(0, 1), episodes=(0, 1)):
    rows = []
    for task_id in task_ids:
        for episode in episodes:
            success = bool(successes.get((condition, task_id, episode), False))
            rows.append({
                "condition": condition, "task_suite": suite, "task_id": task_id,
                "task_name": f"task_{task_id}", "episode": episode,
                "seed": 1000 + task_id * 100000 + episode, "success": success,
                "steps": 100 if success else 280, "wall_time_s": 9.0 if success else 14.0,
            })
    return rows


def test_vla_scorecard_metrics_and_report(tmp_path):
    model_a = tmp_path / "model_a"
    model_b = tmp_path / "model_b"
    model_zero = tmp_path / "model_zero"
    for d in (model_a, model_b, model_zero):
        d.mkdir()
    rows_a = []
    rows_a += _scorecard_episodes("libero_goal", "clean", {
        ("clean", 0, 0): True, ("clean", 0, 1): True, ("clean", 1, 0): True, ("clean", 1, 1): True,
    })
    rows_a += _scorecard_episodes("libero_goal", "blur_r8", {})
    pd.DataFrame(rows_a).to_csv(model_a / "vla_episodes.csv", index=False)

    rows_b = []
    rows_b += _scorecard_episodes("libero_object", "clean", {("clean", 0, 0): True, ("clean", 0, 1): True})
    rows_b += _scorecard_episodes("libero_object", "blur_r8", {("blur_r8", 0, 0): True, ("blur_r8", 0, 1): True})
    rows_b += _scorecard_episodes("libero_object", "action_delay_5", {("action_delay_5", 1, 0): True})
    pd.DataFrame(rows_b).to_csv(model_b / "vla_episodes.csv", index=False)

    rows_z = []
    rows_z += _scorecard_episodes("libero_spatial", "clean", {})
    rows_z += _scorecard_episodes("libero_spatial", "blur_r8", {})
    pd.DataFrame(rows_z).to_csv(model_zero / "vla_episodes.csv", index=False)

    scorecard = build_vla_scorecard(
        [model_a, model_b, model_zero], labels=["A", "B", "Zero"]
    ).set_index("model")
    assert scorecard.loc["A", "nominal_success"] == pytest.approx(1.0)
    assert scorecard.loc["A", "mean_perturbed_success"] == pytest.approx(0.0)
    assert scorecard.loc["A", "performance_drop"] == pytest.approx(1.0)
    assert scorecard.loc["A", "robustness_retention"] == pytest.approx(0.0)
    assert scorecard.loc["A", "worst_condition"] == "blur_r8"
    assert scorecard.loc["A", "worst_task_nominal_success"] == pytest.approx(1.0)

    assert scorecard.loc["B", "nominal_success"] == pytest.approx(0.5)
    assert scorecard.loc["B", "mean_perturbed_success"] == pytest.approx(0.375)
    assert scorecard.loc["B", "performance_drop"] == pytest.approx(0.125)
    assert scorecard.loc["B", "robustness_retention"] == pytest.approx(0.75)
    assert scorecard.loc["B", "worst_condition"] == "action_delay_5"
    assert scorecard.loc["B", "worst_condition_success"] == pytest.approx(0.25)
    assert int(scorecard.loc["B", "worst_task_id"]) == 1
    assert scorecard.loc["B", "worst_task_nominal_success"] == pytest.approx(0.0)
    assert scorecard.loc["B", "task_suite"] == "libero_object"

    assert pd.isna(scorecard.loc["Zero", "robustness_retention"])
    result = run_vla_scorecard(
        [model_a, model_b], tmp_path / "scorecard", labels=["A", "B"], overwrite=True
    )
    assert len(result["scorecard"]) == 2
    assert (tmp_path / "scorecard" / "vla_scorecard.csv").exists()
    assert (tmp_path / "scorecard" / "plots" / "vla_scorecard.png").exists()
    assert (tmp_path / "scorecard" / "report.html").exists()
    with pytest.raises(FileExistsError):
        run_vla_scorecard([model_a], tmp_path / "scorecard", labels=["A"], overwrite=False)
    with pytest.raises(ValueError):
        build_vla_scorecard([model_a], labels=["A"], clean_condition="no_such_condition")


def _write_paired_run(path, success_fn, suite="libero_goal"):
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    for condition in ("clean", "blur_r8"):
        for task_id in (0, 1, 2):
            for episode in (0, 1):
                success = bool(success_fn(condition, task_id, episode))
                rows.append({
                    "condition": condition, "task_suite": suite, "task_id": task_id,
                    "task_name": f"task_{task_id}", "episode": episode,
                    "seed": 1000 + task_id * 100000 + episode, "success": success,
                    "steps": 100 if success else 280, "wall_time_s": 9.0 if success else 14.0,
                })
    pd.DataFrame(rows).to_csv(path / "vla_episodes.csv", index=False)


def test_paired_vla_comparison_bootstrap_and_permutation(tmp_path):
    run_a = tmp_path / "a"
    run_b = tmp_path / "b"
    run_same = tmp_path / "same"
    _write_paired_run(run_a, lambda c, t, e: True)
    _write_paired_run(run_b, lambda c, t, e: False)
    _write_paired_run(run_same, lambda c, t, e: True)

    overall, conditions = build_paired_vla_tables(
        run_a, run_b, labels=["Always", "Never"], n_resamples=999, seed=0
    )
    row = overall.iloc[0]
    assert row["n_matched_episodes"] == 12
    assert row["n_units"] == 6
    assert row["success_a"] == pytest.approx(1.0)
    assert row["success_b"] == pytest.approx(0.0)
    assert row["mean_diff"] == pytest.approx(1.0)
    assert row["diff_ci95_low"] == pytest.approx(1.0)
    assert row["diff_ci95_high"] == pytest.approx(1.0)
    assert row["only_a"] == 12 and row["only_b"] == 0
    # With 6 matched clusters and all differences positive, the exact two-sided
    # sign-flip p-value is 2 / 2^6 = 0.03125; the Monte Carlo estimate is close.
    assert 0.015 < row["perm_p_two_sided"] < 0.08
    assert len(conditions) == 2
    assert conditions["mean_diff"].tolist() == pytest.approx([1.0, 1.0])

    same, _ = build_paired_vla_tables(run_a, run_same, labels=["A", "A2"], n_resamples=99)
    assert same.iloc[0]["mean_diff"] == pytest.approx(0.0)
    assert same.iloc[0]["perm_p_two_sided"] == pytest.approx(1.0)
    assert same.iloc[0]["diff_ci95_low"] == pytest.approx(0.0)
    assert same.iloc[0]["diff_ci95_high"] == pytest.approx(0.0)

    result = run_paired_vla_comparison(
        run_a, run_b, tmp_path / "paired", labels=["Always", "Never"],
        n_resamples=99, seed=1, overwrite=True,
    )
    assert (tmp_path / "paired" / "vla_paired.csv").exists()
    assert (tmp_path / "paired" / "vla_paired_by_condition.csv").exists()
    assert (tmp_path / "paired" / "plots" / "vla_paired_forest.png").exists()
    assert (tmp_path / "paired" / "report.html").exists()
    assert result["manifest"]["method"]["unit"] == "(task_suite, task_id, episode, seed)"


def test_paired_vla_comparison_requires_matched_keys(tmp_path):
    run_a = tmp_path / "a"
    run_b = tmp_path / "b"
    _write_paired_run(run_a, lambda c, t, e: True)
    _write_paired_run(run_b, lambda c, t, e: True)
    frame = pd.read_csv(run_b / "vla_episodes.csv")
    frame.iloc[:-1].to_csv(run_b / "vla_episodes.csv", index=False)
    with pytest.raises(ValueError, match="not fully matched"):
        build_paired_vla_tables(run_a, run_b, labels=["A", "B"], n_resamples=50)
    with pytest.raises(ValueError):
        build_paired_vla_tables(run_a, run_a, labels=["A", "B"])
    with pytest.raises(ValueError):
        build_paired_vla_tables(run_a, run_b, labels=["A", "A"])


def test_vla_action_telemetry_metrics():
    import numpy as np

    from rl_controlbench.embodied.vla_eval import summarize_action_telemetry

    actions = [
        np.array([0.0, 0.5], dtype=np.float32),
        np.array([1.0, 0.5], dtype=np.float32),
        np.array([1.0, -1.0], dtype=np.float32),
    ]
    metrics = summarize_action_telemetry(actions, [0.010, 0.020, 0.030])
    assert metrics["mean_action_l2"] == pytest.approx(
        float(np.mean([0.5, np.sqrt(1.25), np.sqrt(2.0)]))
    )
    assert metrics["mean_action_delta_l2"] == pytest.approx(1.25)
    assert metrics["action_saturation_frac"] == pytest.approx(3.0 / 6.0)
    assert metrics["policy_step_ms_mean"] == pytest.approx(20.0)
    assert metrics["policy_step_ms_p50"] == pytest.approx(20.0)
    assert metrics["policy_step_ms_p95"] == pytest.approx(29.0)
    assert np.isnan(summarize_action_telemetry([], [])["policy_step_ms_p50"])


def test_vla_lora_adapter_zero_init_and_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    from rl_controlbench.embodied.vla_lora_defense import (
        apply_lora_adapters,
        load_lora_adapter,
        lora_parameters,
        save_lora_adapter,
    )

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_expert = torch.nn.Module()
            self.lm_expert.layers = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(16)])
            self.action_out_proj = torch.nn.Linear(8, 4)

    policy = TinyPolicy().eval()
    inputs = torch.randn(2, 3, 8)
    with torch.no_grad():
        reference = policy.action_out_proj(policy.lm_expert.layers[14](inputs))
    selected = apply_lora_adapters(policy, rank=2, alpha=4.0)
    assert selected == [
        "lm_expert.layers.12", "lm_expert.layers.13", "lm_expert.layers.14",
        "lm_expert.layers.15", "action_out_proj",
    ]
    params = lora_parameters(policy)
    assert len(params) == 10 and all(p.requires_grad for p in params)
    adapted = policy.action_out_proj(policy.lm_expert.layers[14](inputs))
    assert torch.allclose(adapted, reference, atol=1e-6)
    with torch.no_grad():
        for parameter in params:
            parameter.add_(0.01)
    checkpoint = tmp_path / "lora.pt"
    save_lora_adapter(policy, checkpoint, {"lora_rank": 2, "lora_alpha": 4.0, "lora_parameter_count": int(sum(p.numel() for p in params))})
    loaded = TinyPolicy().eval()
    for index in (12, 13, 14, 15):
        loaded.lm_expert.layers[index].load_state_dict(policy.lm_expert.layers[index].base.state_dict())
    loaded.action_out_proj.load_state_dict(policy.action_out_proj.base.state_dict())
    meta = load_lora_adapter(loaded, checkpoint)
    assert meta["lora_rank"] == 2
    expected = policy.action_out_proj(policy.lm_expert.layers[14](inputs))
    actual = loaded.action_out_proj(loaded.lm_expert.layers[14](inputs))
    assert torch.allclose(actual, expected, atol=1e-6)


def test_vla_lora_validation_split_and_clean_aware_checkpoint_selection():
    from rl_controlbench.embodied.vla_lora_defense import (
        _select_best_checkpoint,
        _validation_indices,
    )

    indices = _validation_indices(120, 12)
    assert len(indices) == 12 and indices[0] == 0 and indices[-1] == 119
    assert len(set(indices)) == 12
    assert _validation_indices(5, 12) == [0, 1, 2, 3, 4]

    history = [
        {"step": 0, "corrupt_mse": 0.10, "clean_mse": 0.001},
        {"step": 20, "corrupt_mse": 0.02, "clean_mse": 0.05},
        {"step": 40, "corrupt_mse": 0.04, "clean_mse": 0.002},
        {"step": 60, "corrupt_mse": 0.03, "clean_mse": 0.0041},
    ]
    best, limit = _select_best_checkpoint(history, max_clean_ratio=4.0, clean_tol=5e-5)
    assert limit == pytest.approx(0.004)
    assert best["step"] == 40
    collapsed_only = [
        {"step": 0, "corrupt_mse": 0.10, "clean_mse": 0.001},
        {"step": 20, "corrupt_mse": 0.005, "clean_mse": 0.04},
    ]
    best_fallback, _ = _select_best_checkpoint(collapsed_only, max_clean_ratio=4.0, clean_tol=5e-5)
    assert best_fallback["step"] == 0


def test_lora_multi_view_corruption_aggregation():
    torch = pytest.importorskip("torch")
    from rl_controlbench.embodied.vla_lora_defense import _aggregate_corrupt_losses

    losses = [torch.tensor(1.0), torch.tensor(3.0)]
    assert float(_aggregate_corrupt_losses(losses, "mean")) == pytest.approx(2.0)
    assert float(_aggregate_corrupt_losses(losses, "max")) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        _aggregate_corrupt_losses(losses, "min")


def test_lora_pgd_ascent_projection():
    torch = pytest.importorskip("torch")
    from rl_controlbench.embodied.vla_lora_defense import _pgd_ascent_step

    base = torch.full((1, 3, 4, 4), 0.5)
    images = base.clone()
    grad = torch.ones_like(base)
    grad[..., 0, 0] = -1.0
    updated = _pgd_ascent_step(images, base, grad, epsilon=0.1, learning_rate=0.2)
    assert float(updated.max()) == pytest.approx(0.6)
    assert float(updated.min()) == pytest.approx(0.4)
    edge = _pgd_ascent_step(torch.full_like(base, 0.99), torch.full_like(base, 0.99), grad, epsilon=0.1, learning_rate=0.2)
    assert float(edge.max()) <= 1.0 and float(edge.min()) >= 0.0
    with pytest.raises(ValueError):
        _pgd_ascent_step(images, base, grad, epsilon=-0.1, learning_rate=0.2)


def test_vla_gradient_patch_config_and_pixel_application():
    import base64

    from rl_controlbench.embodied.vla_eval import _apply_adaptive_patch, _gradient_patch_positions

    condition = VLACondition(
        name="grad", adaptive_patch=True, adaptive_patch_method="gradient",
        adaptive_patch_size=16, adaptive_patch_steps=5, adaptive_patch_lr=0.05,
        adaptive_patch_candidates=3,
    )
    roundtrip = vla_config_from_dict(
        VLARunConfig(name="g", model_path="m", conditions=[condition]).to_dict()
    )
    grad = roundtrip.conditions[0]
    assert grad.adaptive_patch_method == "gradient"
    assert grad.adaptive_patch_steps == 5 and grad.adaptive_patch_lr == 0.05
    assert grad.adaptive_patch_candidates == 3
    with pytest.raises(ValueError):
        VLACondition(name="bad", adaptive_patch=True, adaptive_patch_candidates=0)
    with pytest.raises(ValueError):
        VLACondition(name="bad", adaptive_patch=True, adaptive_patch_candidates=10)
    with pytest.raises(ValueError):
        VLACondition(name="bad", adaptive_patch=True, adaptive_patch_method="nope")
    with pytest.raises(ValueError):
        VLACondition(name="bad", adaptive_patch=True, adaptive_patch_steps=0)
    with pytest.raises(ValueError):
        VLACondition(name="bad", adaptive_patch=True, adaptive_patch_lr=0.0)
    positions = _gradient_patch_positions(128, 128, 24)
    assert len(positions) == 9 and positions[0] == (0, 0)
    assert set(positions[:4]) == {(0, 0), (0, 104), (104, 0), (104, 104)}
    assert positions[4] == (52, 52)
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    pixels = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    patch = {"x": 4, "y": 6, "size": 8, "pixels_b64": base64.b64encode(pixels.tobytes()).decode()}
    patched = _apply_adaptive_patch({"observation.images.image": image}, patch)
    assert np.array_equal(patched["observation.images.image"][6:14, 4:12], pixels)
    assert int(patched["observation.images.image"].sum()) == int(pixels.sum())

    linf_condition = VLACondition(
        name="pgd", adaptive_patch=True, adaptive_patch_method="gradient_linf",
        adaptive_patch_steps=2, adaptive_patch_lr=2.0 / 255.0, adaptive_patch_linf=8.0 / 255.0,
    )
    linf_roundtrip = vla_config_from_dict(
        VLARunConfig(name="linf", model_path="m", conditions=[linf_condition]).to_dict()
    ).conditions[0]
    assert linf_roundtrip.adaptive_patch_method == "gradient_linf"
    assert linf_roundtrip.adaptive_patch_linf == pytest.approx(8.0 / 255.0)
    with pytest.raises(ValueError):
        VLACondition(name="bad", adaptive_patch=True, adaptive_patch_method="gradient_linf", adaptive_patch_linf=0.8)
    cam_a = np.full((16, 16, 3), 10, dtype=np.uint8)
    cam_b = np.full((16, 16, 3), 20, dtype=np.uint8)
    pixels_a = np.full((16, 16, 3), 33, dtype=np.uint8)
    pixels_b = np.full((16, 16, 3), 44, dtype=np.uint8)
    per_camera_patch = {
        "size": 16,
        "per_camera_pixels_b64": {
            "observation.images.image": base64.b64encode(pixels_a.tobytes()).decode(),
            "observation.images.image2": base64.b64encode(pixels_b.tobytes()).decode(),
        },
    }
    patched_both = _apply_adaptive_patch(
        {"observation.images.image": cam_a, "observation.images.image2": cam_b}, per_camera_patch
    )
    assert int(patched_both["observation.images.image"][0, 0, 0]) == 33
    assert int(patched_both["observation.images.image2"][0, 0, 0]) == 44
    delta = np.full((16, 16, 3), -8, dtype=np.int8)
    delta_patch = {
        "size": 16,
        "delta_b64": {"observation.images.image": base64.b64encode(delta.tobytes()).decode()},
        "delta_max": 8,
    }
    shifted = _apply_adaptive_patch(
        {"observation.images.image": np.full((16, 16, 3), 10, dtype=np.uint8)}, delta_patch
    )
    assert int(shifted["observation.images.image"][0, 0, 0]) == 2


def test_defense_aware_gradient_patch_through_identity_purifier():
    import base64

    torch = pytest.importorskip("torch")
    from rl_controlbench.embodied.vla_gradient_defense import run_defense_aware_gradient_patch

    class DummyConfig:
        chunk_size = 2
        max_action_dim = 2
        n_action_steps = 2

    class DummyPolicy:
        config = DummyConfig()

        def eval(self):
            return self

        def reset(self):
            return None

        def _get_action_chunk(self, batch, noise=None):
            image = batch["observation.images.image"]
            pooled = image.mean(dim=(1, 2, 3))
            action = torch.stack([pooled, pooled * 0.5], dim=-1).unsqueeze(1)
            return action.expand(-1, 2, -1)

    class DummyPurifier:
        network = torch.nn.Identity()
        device = torch.device("cpu")

    def preprocess(frame):
        return {"observation.images.image": frame["observation.images.image"]}

    rng = np.random.default_rng(0)
    canonical = {
        "observation.images.image": rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8),
        "observation.state": np.zeros(2, dtype=np.float32),
    }
    chosen, meta = run_defense_aware_gradient_patch(
        DummyPolicy(), preprocess, canonical, "open the drawer", torch, DummyPurifier(),
        size=8, steps=2, learning_rate=0.05, seed=0, candidates=2,
    )
    assert meta["method"] == "gradient_defense_aware"
    assert meta["image_defense"] == "cnn_purify"
    assert meta["candidates"] == 2
    assert np.isfinite(meta["action_shift_l2"])
    pixels = np.frombuffer(base64.b64decode(chosen["pixels_b64"]), dtype=np.uint8)
    assert pixels.size == 8 * 8 * 3
    assert 0 <= chosen["x"] <= 24 and 0 <= chosen["y"] <= 24


def test_vla_defense_config_and_image_filters(tmp_path):
    from rl_controlbench.embodied import ActionSmoother, apply_image_defense, corrupt_image

    path = tmp_path / "defense.yaml"
    payload = {
        "name": "unit-defense",
        "model_path": "~/models/smolvla",
        "task_ids": [0, 4],
        "n_episodes": 1,
        "conditions": [
            {"name": "median", "image_defense": "median3", "action_ema": 0.5},
            {"name": "purified", "image_defense": "cnn_purify",
             "defense_model_path": "~/models/vla_purifier.pt"},
            {"name": "smooth", "image_defense": "boxblur1", "action_ema": 0.0},
        ],
    }
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    config = load_vla_config(path)
    assert config.conditions[0].image_defense == "median3"
    assert config.conditions[0].action_ema == 0.5
    assert config.conditions[1].defense_model_path == "~/models/vla_purifier.pt"
    roundtrip = vla_config_from_dict(config.to_dict())
    assert roundtrip.conditions[1].image_defense == "cnn_purify"
    assert roundtrip.conditions[0].action_ema == 0.5
    with pytest.raises(ValueError):
        VLACondition(name="bad", image_defense="nope")
    with pytest.raises(ValueError):
        VLACondition(name="bad", action_ema=1.0)
    with pytest.raises(ValueError):
        apply_image_defense({"observation.images.image": _image()}, "cnn_purify", None)

    obs = {"observation.images.image": _image(), "observation.state": np.zeros(8)}
    clean = apply_image_defense(obs, "none")
    assert clean is obs
    for mode in ("median3", "boxblur1"):
        filtered = apply_image_defense(obs, mode)
        assert filtered["observation.images.image"].shape == obs["observation.images.image"].shape
        assert filtered["observation.images.image"].dtype == np.uint8
        assert np.array_equal(filtered["observation.state"], obs["observation.state"])

    smoother = ActionSmoother(0.5)
    assert np.allclose(smoother.push([1.0, 0.0]), [1.0, 0.0])
    assert np.allclose(smoother.push([0.0, 1.0]), [0.5, 0.5])
    assert np.allclose(smoother.push([0.0, 1.0]), [0.25, 0.75])
    smoother.reset()
    assert np.allclose(smoother.push([0.0, 1.0]), [0.0, 1.0])
    assert np.allclose(ActionSmoother(0.0).push([2.0, -1.0]), [2.0, -1.0])

    image = _image()
    first = corrupt_image(image, np.random.default_rng(11))
    second = corrupt_image(image, np.random.default_rng(11))
    assert first.shape == image.shape and first.dtype == np.uint8
    assert np.array_equal(first, second)


def test_vla_purifier_train_load_and_apply(tmp_path):
    torch = pytest.importorskip("torch")
    from rl_controlbench.embodied import apply_image_defense, load_purifier, train_purifier_from_frames

    rng = np.random.default_rng(3)
    frames = rng.integers(0, 256, size=(8, 32, 32, 3), dtype=np.uint8)
    checkpoint = tmp_path / "purifier.pt"
    meta = train_purifier_from_frames(
        frames, checkpoint, steps=5, batch_size=4, crop=16, hidden=8,
        learning_rate=1e-3, seed=0, device="cpu", val_fraction=0.25,
    )
    assert checkpoint.exists()
    assert meta["steps"] == 5 and meta["device"] == "cpu"
    assert meta["val_mse_corrupt"] > 0 and meta["val_mse_purified"] >= 0
    purifier = load_purifier(checkpoint, device="cpu")
    obs = {"observation.images.image": frames[0], "observation.state": np.zeros(8)}
    purified = apply_image_defense(obs, "cnn_purify", purifier)
    output = purified["observation.images.image"]
    assert output.shape == frames[0].shape and output.dtype == np.uint8
    assert np.array_equal(purified["observation.state"], obs["observation.state"])
    assert torch.isfinite(torch.tensor(output, dtype=torch.float32)).all()


def test_vla_purifier_resunet_and_eval_matched_profile(tmp_path):
    torch = pytest.importorskip("torch")
    from rl_controlbench.embodied import (
        corrupt_image_eval_matched,
        load_purifier,
        train_purifier_from_frames,
    )

    rng = np.random.default_rng(5)
    frames = rng.integers(0, 256, size=(8, 32, 32, 3), dtype=np.uint8)
    first = corrupt_image_eval_matched(frames[0], np.random.default_rng(7))
    second = corrupt_image_eval_matched(frames[0], np.random.default_rng(7))
    assert first.shape == frames[0].shape and first.dtype == np.uint8
    assert np.array_equal(first, second)
    checkpoint = tmp_path / "purifier_v2.pt"
    meta = train_purifier_from_frames(
        frames, checkpoint, steps=4, batch_size=4, crop=32, hidden=8,
        architecture="resunet_v2", profile="eval_matched", learning_rate=1e-3,
        seed=0, device="cpu", val_fraction=0.25,
    )
    assert meta["architecture"] == "resunet_v2" and meta["profile"] == "eval_matched"
    assert checkpoint.exists()
    purifier = load_purifier(checkpoint, device="cpu")
    assert purifier.architecture == "resunet_v2"
    output = purifier.purify(frames[0])
    assert output.shape == frames[0].shape and output.dtype == np.uint8
    assert torch.isfinite(torch.tensor(output, dtype=torch.float32)).all()
    with pytest.raises(ValueError):
        train_purifier_from_frames(frames, tmp_path / "bad.pt", steps=1, architecture="nope")
    with pytest.raises(ValueError):
        train_purifier_from_frames(frames, tmp_path / "bad.pt", steps=1, profile="nope")
