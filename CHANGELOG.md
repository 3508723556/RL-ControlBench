# Changelog

All notable changes to RL-ControlBench are documented here. The format follows Keep a Changelog and the project uses semantic versioning.

## [1.14.0] - 2026-12-26

- Added `rlcb boundary` to scan delay steps against a second factor. It distinguishes the first interruption, first confirmed failure, later recoveries and the end of a scan.
- Added optional calibration of PID and LQR on separate seeds, observed or Wilson decisions, and episode-level failure descriptions.
- Published an offline report, CSV and JSON data, and PNG and PDF figures for 3,360 calibration and 10,500 evaluation episodes. Existing metric definitions are unchanged.

## [1.13.0] - 2026-12-26

- Added `rlcb sensitivity` for paired two-factor grids, multi-tolerance rescoring and offline heatmaps with CSV, PNG and PDF export.
- Included the double-integrator CEM checkpoint and its SHA-256 in the run manifest. The reference experiment uses 100 initial states and 6,000 rollouts.
- Added tests for output regeneration, fixed replays, invalid grids and dwell-window boundaries. Previous experiment configurations retain their metric definitions.

## [1.12.0] - 2026-12-26

- Added a 40-episode CPU quickstart, Python policy factories and a matched 100-start PID/LQR/CEM experiment.
- Control metrics v2 records sampling design, initial state, reset seed for sampled NumPy starts and effective scenario count. Fixed replays have no confidence intervals. Rates use Wilson intervals. Continuous means require two valid observations for a Student-t interval.
- Fixed the initial step of total control variation and asymmetric error bars in interactive plots. Rerun old experiments to update these metrics. Rendering a saved summary keeps its original estimates.
- Added a first-use guide and a voluntary feedback form.

## [1.11.0] - 2026-12-22

### Added

- **End-to-end PGD adversarial LoRA training (v5)**: `train-vla-lora` adds `--adversarial-steps`, `--adversarial-epsilon`, `--adversarial-lr`, `--adversarial-weight`; `_adversarial_images` performs random-start full-image l_inf sign-PGD (2 steps, ε=8/255, step 2/255) through the frozen policy action chunk, then trains LoRA on the adversarial view plus clean/random-corruption views with clean-budget penalty and gradient clipping. Checkpoints `models/vla_lora_smolvla_{base,plus}_v5.pt`. Result: negative — base selects step 0 identity, Plus validation corrupt MSE 0.102224→0.101831 (clean 0.000268→0.000647); 3-task closed-loop Plus clean 12/12, blur 10/12, delay 8/12, strong 5/12, gradient patch 7/12 (baseline 10/12); all 6 Holm comparisons non-significant.
- **Full-image l_inf PGD evaluation (`gradient_linf`)**: `VLACondition.adaptive_patch_method="gradient_linf"` and `adaptive_patch_linf`; random-start per-camera PGD returns a clipped int8 `delta_b64` (≤8 px) applied to every frame to preserve dynamics. Config `configs/vla_lora_pgd_linf.yaml`; report `docs/showcase/vla_lora_policy_defense/pgd_linf_report.html` + `pgd_linf_summary.csv` / `pgd_linf_paired.csv`. Result (Goal 0/4/7, n=12): base baseline 10/12; Plus baseline 9/12, v3 9/12, v5 9/12; paired difference 0, p=1.0.
- v1.9 LoRA showcase updated with v5 variant and PGD-linf link; builder `scripts/build_showcase_lora_pgd.py`; tests extend PGD projection/roundtrip/delta application (**103 pytest tests**); version 1.11.0; `docs/release_notes_v1.11.0.md`; updated README/README_EN, technical report, baseline, VLA guide, safety card, roadmap, reproducibility, config reference, landing/showcase/leaderboard and numeric assertions.

## [1.10.0] - 2026-12-22

### Added

- **Full 10-task Goal LoRA confirmation (`docs/showcase/vla_lora_tasks10/`)**: clean-constrained v3 LoRA (trained on Goal 1/2/3/5/6/8/9; tasks 0/4/7 held out) evaluated on Goal tasks 0–9 × 4 initial states = 40 clusters, n=40/condition, for clean / blur_r8 / delay_5 / strong compound / sensor+language / adaptive gradient patch, with 10-task task-hierarchical exact sign-flip and per-task/split analyses. New no-LoRA baselines: `configs/vla_lora_baseline_extra.yaml` (strong/sensor) and 10-task gradient runs. Result: **0/12 unit-level Holm and 0/12 task-level Holm significant**; base clean 36→35/40, delay 20→18/40, adaptive gradient 11→15/40 (unit p=0.308, task p=0.438); Plus clean 37→37/40, blur 16→16/40, delay 14→15/40, strong 6→6/40, gradient 18→19/40. Continuous telemetry included where both sides have complete n=40 fields.
- **3-seed LoRA variance study**: v3 recipe trained at seed 1/2 (`models/vla_lora_smolvla_{base,plus}_v3_seed{1,2}.pt`) and evaluated on Goal 0/4/7 (n=12/condition). Seed 0's +1 gains do not replicate: Plus blur 10/9/9, delay 9/8/8, strong 6/5/5; base clean 12/11/12, delay 8/7/6 over seeds 0/1/2.
- **v4 multi-view worst-case training ablation**: `--corrupt-views` and `--corruption-aggregation {mean,max}` in `train-vla-lora` / `vla_lora_defense.py`; v4 uses 2 independent corrupt views with max aggregation plus clean-budget penalty and gradient clipping. Validation corrupt MSE improves slightly (base 0.1444→0.1369, Plus 0.1022→0.0980) with clean preserved, but 3-task closed-loop changes remain +1-episode/non-significant (Plus blur 9→10, gradient 10→11; base gradient 5→6, delay 8→7); all 12 Holm comparisons non-significant.
- Checkpoints `models/vla_lora_smolvla_{base,plus}_v3_seed{1,2}.pt` and `_v4.pt`; versioned builder `scripts/build_showcase_lora_tasks10.py` generates paired/task-hierarchical/split/per-task/telemetry/seed CSVs, two plots and report; v1.9 showcase updated with v4 and cross-link to full 10-task confirmation.
- Tests/docs: new multi-view aggregation test (**102 pytest tests**); version 1.10.0; `docs/release_notes_v1.10.0.md`; updated README/README_EN, technical report, baseline, VLA guide §16, safety card, roadmap, reproducibility, publishing, config reference, landing/showcase/leaderboard and numeric assertions.

## [1.9.0] - 2026-12-21

### Added

- **Policy-weight LoRA defense** (`embodied/vla_lora_defense.py`, `rlcb train-vla-lora`, `rlcb vla-eval --lora-path`, `configs/vla_lora_eval.yaml`): freeze SmolVLA and train rank-4/8 LoRA adapters on the last four action-expert layers plus action projections (33 modules; 475,776 params at rank 8, 237,888 at rank 4). Supports clean/corrupt paired views, a held-out validation split, clean-MSE budget selection, exact clean-budget penalty (`--clean-penalty-weight`), gradient clipping (`--grad-clip-norm`), and JSON/CLI `lora_path` loading.
- **Three-round Goal n=12 pilot** (`docs/showcase/vla_lora_policy_defense/`): v1 same-task single-view pilot collapses base clean 12/12→6/12 (0/12 Holm); v2 trains on held-out Goal tasks 1/2/3/5/6/8/9, uses paired clean/corrupt loss and clean-constrained checkpoint selection (base selects step 0 identity; Plus keeps clean 12/12, blur 9→10, strong compound 6→7; 0/6 Holm); v3 adds an exact clean-budget penalty and gradient clipping (base step 80, Plus step 90; both clean 12/12; Plus blur 9→10 and delay 8→9; base adaptive gradient 5→6; 0/12 Holm). All closed-loop effects are single-episode point estimates and non-significant after Holm; validation corrupt MSE improves 7.1% for v2 Plus and 3.9%–4.1% for v3 base/Plus (v2 base is the identity step-0 adapter).
- Checkpoints `models/vla_lora_smolvla_{base,plus}{,_v2,_v3}.pt`; versioned builder `scripts/build_showcase_lora_defense.py` generates paired/training CSVs, a 3-variant report and `plots/lora_success_overview.png`; leaderboard v1.9 block added.
- Tests/docs: new tests for held-out validation indices, clean-aware checkpoint selection and CLI clean-constraint flags (**101 pytest tests**); `scripts/check_docs_numbers.py` adds LoRA assertions; version 1.9.0; `docs/release_notes_v1.9.0.md`; updated README/README_EN, technical report, benchmark baseline, VLA guide §16, safety card, roadmap, reproducibility, publishing, config reference, landing/showcase/leaderboard.

## [1.8.0] - 2026-12-21

### Added

- **Full 10-task LIBERO unified VLA protocol**: tasks 0–9 across Spatial / Goal / Object / Long-10 × 5 conditions × 3 models (SmolVLA base, SmolVLA-Plus, pi0 finetuned), unified `action_steps=10`, seed=1000, **3600 episodes** total. Spatial/Goal: 10 tasks × 8 initial states = **80 clusters, n=80/condition** (400 episodes/model/suite); Object/Long-10: 10 tasks × 4 initial states = **40 clusters, n=40/condition** (200 episodes/model/suite). New tasks 2/3/6/9 merged with the existing tasks 0/1/4/5/7/8 via `scripts/build_showcase_tasks10.py`; showcase in `docs/showcase/vla_unified_tasks10/` (192 files, ~13.6 MB).
- **Unit-level paired tests (12 pairs, Holm)**: **9/12 significant** — Spatial all 3 pairs (base−Plus −8.8 pts Holm 0.006, base−pi0 −19.3 Holm 0.006, Plus−pi0 −10.5 Holm 0.022); Goal all 3 (base−Plus −9.5, base−pi0 −36.5, Plus−pi0 −27.0, all Holm 0.006); Object all 3 (base−Plus −8.5 Holm 0.032, base−pi0 −36.5 Holm 0.006, Plus−pi0 −28.0 Holm 0.006); Long-10 0/3 significant.
- **Exact task-level sign-flip with 10 tasks (2¹⁰=1024 patterns, min two-sided p=0.001953 < 0.00417)**: **4/12 task-level Holm-significant pairs** — Spatial base−pi0 −19.3 pts (p=0.0039, Holm 0.039), Goal base−pi0 −36.5 (p=0.0020, Holm 0.023), Object base−pi0 −36.5 (p=0.0020, Holm 0.023), Object Plus−pi0 −28.0 (p=0.0039, Holm 0.039). Remaining 8 pairs non-significant (e.g., Goal base−Plus p=0.039, Holm 0.125; Long-10 all non-significant).
- **Scorecard (clean / mean perturbed / retention)**: Spatial base 90.0% / 16.6% / 0.184, Plus 97.5% / 25.6% / 0.263, pi0 67.5% / 46.3% / 0.685; Goal 90.0 / 10.9 / 0.122, 96.3 / 21.3 / 0.221, 86.3 / 57.5 / 0.667; Object 87.5 / 17.5 / 0.200, 97.5 / 25.6 / 0.263, 87.5 / 63.1 / 0.721; Long-10 70.0 / 12.5 / 0.179, 77.5 / 18.8 / 0.242, 42.5 / 35.6 / 0.838 (base / Plus / pi0).
- **10-task mixed-effects model**: task random-intercept SD Spatial 0.508 [0.326, 0.790], Goal 0.454 [0.291, 0.708], Object 0.333 [0.212, 0.523], Long-10 0.673 [0.435, 1.041]. OR vs base: Goal pi0 5.54 [4.48, 6.85], Plus 1.53 [1.23, 1.91]; Spatial pi0 2.59 [2.09, 3.22], Plus 1.52 [1.22, 1.90]; Object pi0 4.46 [3.31, 5.99], Plus 1.30 [0.97, 1.74]; Long-10 pi0 1.71 [1.27, 2.30], Plus 1.25 [0.92, 1.70].
- **10-task continuous metrics**: timeout rates (base / Plus / pi0) Spatial 68.8/60.0/49.5%, Goal 73.3/63.8/36.8%, Object 68.5/60.0/32.0%, Long-10 76.0/69.5/63.0%; mean successful steps Spatial 104.8/123.2/108.1, Goal 119.8/119.5/120.1, Object 157.2/159.6/139.4, Long-10 263.0/280.4/274.3; mean wall time ~8.7–18.0 s.
- Tooling/tests/docs: generic `--showcase` support in `analyze_vla_hierarchy.py`, `analyze_vla_mixed_effects.py`, `analyze_vla_continuous.py`; new `test_exact_task_signflip_resolution_at_ten_tasks`; 98 pytest tests; version 1.8.0; `docs/release_notes_v1.8.0.md`; updated README/README_EN, technical report, benchmark baseline, statistical power, VLA guide §15, safety card, roadmap, reproducibility, publishing, landing/showcase/leaderboard and 10-task headline-number assertions.

## [1.7.0] - 2026-12-21

### Added

- Deep-ensemble world-model uncertainty and long-horizon audit (`embodied/world_model_eval.py`, `scripts/evaluate_world_model_uncertainty.py`, `docs/showcase/world_model_uncertainty/`): each of the 5 ensemble members is rolled out independently; `evaluate_rollouts` adds `ensemble_std_norm`, `ensemble_std_raw`, `n_models`, and summary means/CIs. Evaluation covers Walker2d / Ant (floor=0.05) / Hopper / Humanoid × 7 conditions × 8 episodes × 10 starts × horizons 1/5/10/20/50/100, with even-episode residual calibration and odd-episode held-out Gaussian NLL / chi-square coverage. Nominal h=100 NMSE: Walker2d 9.41, Ant 0.65, Hopper 58.95, Humanoid 400.97; obs0.02 h=100: 8.87 / 0.73 / 187.5 / 1.55×10⁶. Held-out 90% coverage is only 0%–87.5%; ensemble disagreement correlates with error on Walker2d (ρ≈0.70–0.88) and Hopper h=100 (ρ=0.972) but is negative for Ant nominal h=100 (ρ=−0.307), so it is not a reliable planning safety bound.
- VLA operational telemetry (`embodied/vla_eval.py`, `configs/vla_operational_audit.yaml`, `scripts/analyze_vla_operational.py`, `docs/showcase/vla_operational_audit/`): per-episode `mean_action_l2`, `mean_action_delta_l2`, `action_saturation_frac`, `policy_step_ms_mean/p50/p95`, `peak_gpu_memory_mb`, plus pure helper `summarize_action_telemetry` and unit test. Goal tasks 0/4/7 × 4 initial states (n=12/condition) × 6 conditions × 3 models = 216 episodes: success counts/12 base 12/0/8/1/1/0, Plus 12/9/8/3/6/0, pi0 10/7/6/7/2/4; P95 policy latency 156/208/211 ms and peak GPU memory 923/937/8617 MB; strong compound raises action-delta L2 from ~0.10 to 0.54–0.61; no episode reached saturation ≥0.5; high action variation (>2× clean) is more common among failures (40.0% / 58.8% / 30.6%) than successes (9.1% / 21.1% / 5.6%).
- CPU Docker image and publishing workflow (`Dockerfile`, `.dockerignore`, `.github/workflows/docker.yml`): builds core + `[web,interactive]` image, smoke-tests `rlcb --version`, `init-config`, and `validate`; publishes to GHCR (`ghcr.io/3508723556/rl-controlbench:<tag>` / `:latest`) on version tags. GPU VLA stack is not included in this image.
- Docs/tests: `docs/release_notes_v1.7.0.md`; version 1.7.0; 97 pytest tests; `scripts/check_docs_numbers.py` adds 105 assertions total, including world-model uncertainty, VLA operational telemetry, Docker/GHCR, and 18-template checks; updated README/README_EN, technical report, benchmark baseline, VLA guide, world-model/locomotion guides, safety card, config reference, reproducibility, publishing, roadmap, landing/showcase/leaderboard.

## [1.6.0] - 2026-12-21

### Added

- Task random-intercept mixed model (`scripts/analyze_vla_mixed_effects.py`, `docs/showcase/vla_unified_tasks6/extended/mixed_effects_report.html`): per-suite Bernoulli-logit `success ~ model + condition + (1 | task_id)` with `statsmodels.BinomialBayesMixedGLM`. Task random-intercept SD 0.368 (Spatial), 0.320 (Goal), 0.323 (Object), 0.734 (Long-10); Goal OR vs SmolVLA base 1.60 [1.23, 2.09] (Plus) and 3.73 [2.86, 4.87] (pi0). This is a parametric complement to the exact task-level test (still 0/12 Holm-significant), not proof of generalization to unseen tasks.
- Continuous and runtime VLA metrics (`scripts/analyze_vla_continuous.py`, `docs/showcase/vla_unified_tasks6/extended/continuous_metrics_report.html`): Goal timeout rates 68.3% / 56.3% / 37.1% (base / Plus / pi0), Long-10 80.8% / 70.0% / 71.7%; mean successful steps Goal 113.3 / 109.9 / 105.1 and Long-10 242.4 / 275.6 / 273.0; mean episode wall time 8.6–19.3 s. New `vla_episodes.csv` runs add `preprocess_time_s`, `policy_forward_time_s`, `policy_step_ms_mean` (older committed 6-task CSVs lack these telemetry columns).
- Official `lerobot-eval` clean LIBERO Goal alignment (`docs/showcase/vla_official_alignment/report.html`, configs + per-model official JSON): tasks 0/4/7 × 4 initial states, `n_action_steps=10`, seed=1000. Base 12/12 vs our 12/12, Plus 12/12 vs our 12/12, pi0 11/12 vs our 10/12 — **35/36 episode outcomes agree**; official run covers clean only.
- 3-seed gradient / defense-aware gradient attack repeat (seeds 1000/1001/1002 → `docs/showcase/vla_gradient_policy_defense/multiseed_attack_report.html`): success per 12, mean±sd: undefended gradient base 4.33±1.15 (pooled 13/36), Plus 9.00±1.00 (27/36); defense-aware gradient base 6.33±0.58 (19/36), Plus 6.67±0.58 (20/36). Defense remains purifier-only and does not close the gap to same-defense clean 11/12.
- Compound perturbation strength sweep (`configs/vla_compound_strength.yaml`, `docs/showcase/vla_compound_strength/report.html`): Goal n=12/condition; mild/medium/strong visual+action + sensor_language. Success /12: base 6/5/1/0, Plus 12/5/6/0, pi0 7/6/2/4. Strong vs mild is −41.7 / −50.0 / −41.7 pts, none Holm-significant (minimum Holm 0.352); Plus severity response is non-monotonic.
- Locomotion multi-seed expansion (`docs/showcase/locomotion_multiseed/`): Ant 80k × **5 seeds** nominal survival 653.6±152.3, obs-noise 0.02 410.6±104.2, delay-2 296.3±128.0; robust WM (`state_std_floor=0.05`) h=20 obs0.02 NMSE 0.694±0.116, raw RMSE 0.662. Hopper 120k × **3 seeds** nominal 532.5±418.8 (seeds 191.8/1000.0/405.6), delay-2 72.3±56.1. Walker2d stays 3 seeds (nominal 602.0±164.6, delay-2 173.1±282.5); Humanoid stays 1 seed (10-episode nominal 220.2 steps).
- CLI `rlcb vla-eval --seed` override plus `tests/test_cli.py::test_vla_eval_seed_override`; `statsmodels==0.14.6` / `patsy==1.0.2` added to `requirements-core.lock.txt` and `statsmodels>=0.14` to dev extras.
- Versioned showcase builders in `scripts/`: `build_showcase_multiseed.py`, `build_showcase_attack_seeds.py`, `build_showcase_compound_strength.py`, `build_showcase_official_alignment.py`; `check_docs_numbers.py` expanded to ~85 assertions; leaderboard prints `(1 seed)` instead of `nan±nan`.
- Docs: `docs/release_notes_v1.6.0.md`; updated README/README_EN, technical report, benchmark baseline, statistical power, vla guide, locomotion guide, safety card, config reference, roadmap, publishing, landing/showcase/leaderboard. 96 pytest tests.

## [1.5.0] - 2026-12-21

### Added

- Task-hierarchical VLA inference (`embodied/vla_hierarchy.py`, `scripts/analyze_vla_hierarchy.py`, `docs/showcase/vla_unified_tasks6/hierarchical/`): two-stage task/episode bootstrap and exact task-level sign-flip test (all 2^T sign patterns for T≤12). Unit-level 12-pair family has 6 Holm-significant results, but **task-level exact testing gives 0/12** after Holm correction (Goal base vs pi0 p=0.03125, Holm 0.375; minimum p=0.03125 > Holm threshold 0.00417 at 6 tasks). `scripts/power_analysis.py` adds random-task-difficulty power tables showing 0% Holm-12 power at 6–8 tasks and 88%/99% at 10 tasks for Δ=0.20/0.25.
- Defense-aware white-box gradient patch (`embodied/vla_gradient_defense.py`, `run_defense_aware_gradient_patch`): patch is placed in 128×128 raw observation space, passed through the differentiable v3 `resunet_v2` purifier with straight-through uint8 quantization, then backpropagated through the frozen SmolVLA action chunk. Configs `configs/vla_gradient_attack_v3_defended.yaml` and `..._plus.yaml` (bundled templates). Goal n=12: clean+v3 11/12 for both models; undefended gradient base 5/12, Plus 10/12; defense-aware gradient **7/12 for both** (relative to same-defense clean −33.3 pts; family=4 Holm non-significant: base 0.480, Plus 0.679).
- Ant world-model normalization fix: `fit_dynamics_ensemble(..., state_std_floor=1e-3)`, `train_locomotion_world_model(..., state_std_floor=1e-3)`, CLI `--state-std-floor` (also Hopper alias), checkpoint metadata. Ant ablation with 0.05/0.10/0.25 floors (`docs/showcase/ant_world_model/normalization_fix_ablation.csv`, `robust_normalization_report.html`); selected minimal floor=0.05 reduces 3-seed × 10-episode h=20 obs-noise-0.02 NMSE from 115.93±1.48 to **0.733±0.068** (raw RMSE 0.679±0.009 vs nominal 0.678±0.009), single-seed h=1 raw RMSE 2.094→0.509. New checkpoints `models/world_model_mujoco_ant_robust*.pt`.
- Locomotion evaluation upgraded to **10 policy episodes per condition** for Walker2d 300k and Ant 80k × 3 seeds: Walker2d nominal survival 602.0±164.6, fall 0.57±0.29, delay-2 173.1±282.5; Ant nominal 757.8±38.0, obs-noise-0.02 351.0±91.1 (still systematic degradation; old 5-episode estimate 212.9±30.1 was more pessimistic). `wm_multiseed.csv` now includes raw RMSE; `docs/showcase/locomotion_multiseed/` regenerated.
- Reproducibility/community: versioned `scripts/build_leaderboard.py`, `scripts/check_docs_numbers.py` (69 assertions, wired into CI), `requirements-core.lock.txt`, `requirements-vla.lock.txt`, `docs/reproducibility.md`, issue/PR templates, `SECURITY.md`, `docs/user_feedback_template.md`; 95 pytest tests (v1.4.0: 90).
- Docs: `docs/release_notes_v1.5.0.md`, updated README/README_EN/technical report/baseline/statistical power/vla guide §13/locomotion guide/safety card/config reference/landing/showcase/leaderboard/roadmap/publishing. Corrected v3 defense Holm statement: all 21 defense pairs are non-significant after Holm (p≥0.518, with 20 pairs at 1.0), not all p=1.0.

## [1.4.0] - 2026-12-21

### Added

- Unified VLA protocol expanded from 3 to **6 tasks per suite** (tasks 0/1/4/5/7/8, `action_steps=10`, 5 conditions): Spatial/Goal = 6 tasks × 8 initial states = **48 clusters (n=48/condition, 240 episodes/model/suite)**; Object/Long-10 = 6 tasks × 4 initial states = **24 clusters (n=24/condition, 120 episodes/model/suite)**. 6 of 12 overall paired tests pass Holm correction: Spatial base vs pi0 −20.4 pts (Holm 0.006); Goal base vs Plus −12.1, base vs pi0 −31.3, Plus vs pi0 −19.2 (all Holm 0.006); Object base vs pi0 −35.8 (0.006), Plus vs pi0 −30.8 (0.007). Goal Plus vs pi0 changes from −2.5 pts (3 tasks) to −19.2 pts (6 tasks). Showcase `docs/showcase/vla_unified_tasks6/`; `docs/statistical_power.md` §3.2.
- White-box gradient adaptive patch (`VLACondition.adaptive_patch_method="gradient"`, `adaptive_patch_steps`, `adaptive_patch_lr`, `adaptive_patch_candidates`): frozen SmolVLA `_get_action_chunk` + `VLAFlowMatching.sample_actions` backprop to a 24px RGB patch, 30-step sign-PGD (lr 0.08); configs `configs/vla_gradient_attack.yaml` (base, 9 candidates) and `configs/vla_gradient_attack_plus.yaml` (Plus, 7 candidates due to empty-camera memory); pixels serialized as `pixels_b64`. Goal n=12: base 12/12→5/12 (paired −58.3 pts, raw p=0.0175, Holm 0.070; stronger than black-box 7–8/12); Plus 10/12 (weaker than black-box 36q/72q 8/12, 7/12); pi0 not backpropagated. Showcase `docs/showcase/vla_gradient_policy_defense/`.
- Policy-loss defense training v3 (`embodied/vla_policy_defense.py`, `rlcb train-vla-defense`): `resunet_v2` purifier trained through the frozen SmolVLA action chunk on 120 Goal frames with `eval_matched` perturbations (batch 4, 300 steps, 204 s on RTX 4090; val action MSE 0.3447→0.1671); checkpoint `models/vla_purifier_policy.pt`; config `configs/vla_defense_v3.yaml`. Closed-loop Goal n=12: v3 improves over v1/v2 on compound perturbation (base 3/12 vs 1/12, 2/12; Plus 6/12 vs 3/12, 1/12) but does not beat no-defense overall (all 21 defense pairs non-significant after Holm correction, p≥0.518 with 20 pairs at 1.0); still purifier-only, not policy-weight adversarial fine-tuning.
- Multi-seed locomotion (seed 0/1/2, mean±std ddof=1): Walker2d 300k nominal survival 579.9±113.8, fall 0.60±0.20, return 2081.6±470.8, delay-2 survival 150.1±242.7 (seeds 1/2 fall within 10 steps); Ant 80k nominal survival 715.2±138.3, obs-noise-0.02 survival 212.9±30.1 (fall 1.0), world-model h=20 obs-noise-0.02 NMSE 115.93±1.48. Showcase `docs/showcase/locomotion_multiseed/`.
- World-model input/state noise augmentation (`fit_dynamics_ensemble(..., input_noise_std, state_noise_std)`, CLI `--input-noise-std` / `--state-noise-std`, unit test); Ant ablation (raw 0.02/0.05) is an honest negative result: nominal h=1 NMSE 0.6157→0.8187/1.2006 and obs-noise error barely changes, because 24/105 state dimensions have `state_std` clipped to 1e-3. `docs/showcase/ant_world_model/noise_augmentation_ablation.csv`.
- Docs/tests: `docs/release_notes_v1.4.0.md`, 90 pytest tests (v1.3.0: 88), updated README/README_EN/technical report/baseline/statistical power/safety card/config reference/vla guide/locomotion guide/roadmap/publishing/landing/showcase/leaderboard; bundled templates for all three new configs.

## [1.3.0] - 2026-12-21

### Added

- Unified VLA protocol completed for all four LIBERO suites: Object and Long-10 expanded to 3 tasks × 4 initial states = **12 clusters, n=12 per condition** across 3 models (`action_steps=10`); showcase `docs/showcase/vla_unified12_other/`. Holm-significant Object results: base vs pi0 −43.3 pts (Holm p=0.015), Plus vs pi0 −43.3 pts (Holm p=0.006); Long-10 base vs Plus −18.3 pts (Holm p=0.084).
- Attack scaling (`configs/vla_attack_scaling.yaml`, `docs/showcase/vla_attack_defense_v2/`): 72-query 24px patch and 36-query 32px patch at n=12/condition; Plus degrades monotonically 12/12→8/12→7/12 (72q vs 12q −41.7 pts, raw p=0.068, Holm 0.890), base/pi0 insensitive, patch size has no significant effect.
- Defense v2 (`resunet_v2` residual U-Net, `eval_matched` corruption profile, `--cameras both`, multi-checkpoint support; `rlcb train-vla-purifier --architecture --profile --cameras`; `configs/vla_defense_v2.yaml`; `models/vla_purifier_v2.pt` trained on 960 agent+wrist frames, val MSE 0.0283→0.0137). Honest negative result: v2 is gentler than v1 on clean/base/pi0 but hurts SmolVLA-Plus and does not outperform no-defense (all defense pairs Holm p=1.0).
- Retuned `WorldModelMPCPolicy` defaults (horizon 18, samples 1024, iterations 5, action_std 0.25, uncertainty 0.0, state_weights (30,0.2,40,1), terminal_scale 3.0): 10/10 nominal seeds settle in sweep; formal 13-condition × 5-seed result nominal success **4/5** (0 falls, RMSE 0.043; 5/5 at delay 0, action noise 0.02, mass 0.9), up from 0/5, though control energy remains high (3424) and 2-step delay fails. Showcase `docs/showcase/mujoco_world_model_mpc/`.
- Locomotion upgrades: Walker2d SAC 300k (`models/sac_walker2d.zip`) + 24k-transition world model (val_loss 0.007236) raise nominal speed 0.529→2.235, return 597→1542, survival 401→449, fall rate 1.0→0.8, delay-2 survival 164→430; Ant 300k trade-off study (`models/sac_ant_300k.zip`, canonical Ant stays 80k) and 40k-transition/hidden-384 world-model ablation (no material NMSE gain); `Humanoid-v5` env spec (obs 348, action 17) with exploratory 250k SAC baseline (`models/sac_humanoid.zip`), 24k-transition world model (`models/world_model_mujoco_humanoid.pt`), survival 195 steps nominal, mass-shift world-model failure; `docs/showcase/humanoid_world_model/`, updated `walker2d_world_model/`, `docs/locomotion_guide.md`.
- Docs/configs/tests: `configs/vla_defense_v2.yaml`, `configs/vla_attack_scaling.yaml` (bundled templates), 88 pytest tests, updated README/README_EN/technical report/baseline/statistical power/safety card/landing/showcase/leaderboard.

## [1.2.0] - 2026-12-21

### Added

- Incremental VLA sample expansion via `VLARunConfig.episode_start` / `rlcb vla-eval --episode-start` (merge-aware `vla-merge` updates `episode_start`/`n_episodes` and manifest); Spatial/Goal unified protocol expanded to 3 tasks × 8 initial states = **24 clusters, n=24 per condition** across 3 models (720 episodes total, `action_steps=10`), with showcase `docs/showcase/vla_unified24/` (scorecard, per-suite comparisons, 6 paired reports, Holm-adjusted `paired_summary.csv`). Three Holm-significant pairs: Goal base vs Plus −18.3 pts (Holm p=0.003), Goal base vs pi0 −20.8 pts (0.003), Spatial base vs pi0 −20.8 pts (0.010); Spatial Plus vs pi0 −17.5 pts (Holm 0.082).
- Iterative black-box adaptive visual patches: `_mutate_adaptive_patch` local refinement when `adaptive_patch_budget > 12`; `configs/vla_adaptive_iterative.yaml`; 12 vs 36 queries action-shift and success comparison (`docs/showcase/vla_adaptive_iterative/`).
- Test-time VLA defenses (`embodied/vla_defense.py`): `cnn_purify` residual CNN trained on 216 clean LIBERO frames with on-the-fly synthetic corruptions (`rlcb train-vla-purifier`, `models/vla_purifier.pt`, val MSE 0.0351→0.0194), `median3`/`boxblur1` image filters, `ActionSmoother` action EMA, `VLACondition.image_defense`/`defense_model_path`/`action_ema`; defense-aware adaptive patch selection; `configs/vla_defense.yaml` (+ `vla_defense_adaptive.yaml`) and n=12/condition showcase `docs/showcase/vla_defense/` (honest negative result: no stable defense gain; 36-query patches drop Plus 12/12→8/12, Holm p=0.875).
- Locomotion generalization from Hopper to `Walker2d-v5` and `Ant-v5`: `LOCOMOTION_ENV_SPECS`, `train_locomotion_policy`, `train_locomotion_world_model`, `run_locomotion_benchmark`; CLI `train-locomotion-policy`, `train-locomotion-world-model`, `eval-locomotion` (Hopper aliases kept). New checkpoints `models/sac_walker2d.zip`, `models/sac_ant.zip`, `models/world_model_mujoco_walker2d.pt` (val_loss 0.036811), `models/world_model_mujoco_ant.pt` (val_loss 0.524865); showcases `docs/showcase/walker2d_world_model/`, `docs/showcase/ant_world_model/`; `docs/locomotion_guide.md`.
- Updated `docs/statistical_power.md` with the 24-cluster empirical results, `docs/technical_report.md`, `docs/benchmark_baseline.md`, `docs/vla_guide.md`, `docs/safety_card.md`, `README.md`, `README_EN.md`, leaderboard and landing/showcase pages; bundled templates `vla_adaptive_iterative.yaml` and `vla_defense.yaml`; 86 pytest tests.

## [1.1.0] - 2026-12-21

### Added

- MuJoCo Hopper-v5 locomotion support (`embodied/locomotion_world_model.py`, `train-hopper-policy`, `train-hopper-world-model`, `eval-hopper`): mass-perturbable wrapper, SAC policy, dynamics-ensemble world model, rollout-error evaluation and survival/fall-rate/velocity/return/energy policy metrics; checkpoints `models/sac_hopper.zip` and `models/world_model_mujoco_hopper.pt`.
- Hopper guide and real report (`docs/hopper_guide.md`, `docs/showcase/hopper_world_model/`): 12,000 transitions, val_loss 0.00139867, 7-condition rollout + policy robustness tables.
- Holm-Bonferroni adjusted p-values (`adjust_pvalues_holm`) in paired aggregate CSVs and leaderboard; `docs/statistical_power.md` + `scripts/power_analysis.py`.
- `rlcb init-config` with bundled YAML templates in package data; package metadata URLs; `scripts/check_docs.py` and CI docs/JSON/link validation.
- `README_EN.md`, `docs/safety_card.md`; 81 pytest tests.

## [1.0.0] - 2026-12-21

### Added

- `action_steps` override (`VLARunConfig.action_steps`, `rlcb vla-eval --action-steps`) for fair cross-model action-chunking comparisons; scorecard records `action_steps`.
- Expanded Spatial/Goal cross-suite runs: 3 models × 2 suites × 3 tasks × 4 initial states × 5 conditions = 360 model-episodes (n=12 per condition), all with `action_steps=10`; unified scorecard/comparisons/paired reports under `docs/showcase/vla_unified/`.
- Compound perturbations and black-box adaptive visual patch pilot (`VLACondition.adaptive_patch*`, `configs/vla_compound_adaptive.yaml`) with 12-query action-shift patch selection and per-episode metadata logging; showcase under `docs/showcase/vla_compound_adaptive/`.
- Static leaderboard page `docs/leaderboard.html` combining unified protocol results, cross-suite matrix, compound/adaptive pilot, protocol notes and limitations.
- Tuned default CEM/MPC planner hyperparameters and `configs/mujoco_pendulum_world_model_mpc.yaml`; honest negative result (0/5 formal nominal success) keeps MPC experimental.
- Packaging metadata (`[project.urls]`), release wheel/sdist artifacts, `docs/publishing.md`; 77 pytest tests.

## [0.9.0] - 2026-12-21

### Added

- Paired VLA statistical comparison (`embodied/vla_stats.py`, `rlcb vla-paired`): strict matched-key validation, paired success differences, cluster bootstrap 95% CIs over `(task_suite, task_id, episode, seed)`, two-sided cluster sign-flip permutation p-values, discordant-pair counts, per-condition statistics, forest plot and self-contained HTML report.
- 13 real paired comparisons across Spatial / Object / Goal / Long-10 (3 models plus HuggingFace SmolVLA spatial comparisons), with showcase under `docs/showcase/vla_paired_stats/`.
- `docs/benchmark_baseline.md`: consolidated reproducible baseline tables, commands, artifact links and limitations.
- `docs/index.html`: offline self-contained project landing page ready for GitHub Pages.
- Pairwise statistical comparison tests (76 total tests at this release).

## [0.8.0] - 2026-12-21

### Added

- VLA robustness scorecard (`embodied/vla_scorecard.py`, `rlcb vla-scorecard`) with nominal success, unweighted mean perturbed success, worst shifted condition, performance drop, robustness retention, and worst clean task; outputs CSV, PNG, self-contained HTML, and manifest.
- Cross-suite LIBERO evaluation via `rlcb vla-eval --task-suite --max-steps --name --model-path`; verified on `libero_spatial`, `libero_object`, `libero_goal`, and `libero_10`.
- Generic camera key remapping for LeRobot checkpoints using `camera1/camera2` (validated with SmolVLA-Plus); `scripts/prepare_smolvla_offline.py`.
- New configs `configs/vla_libero_plus.yaml` and `configs/vla_crosssuite_smolvla.yaml`; SmolVLA-Plus (`lerobot/smolvla_libero_plus`, LIBERO-Plus fine-tune) added to comparisons.
- Real 4-suite × 3-model cross-suite benchmark (30 episodes/model/suite, 360 model-episodes total) and showcase under `docs/showcase/vla_crosssuite/` (scorecard, per-suite comparisons, per-run reports); 74 pytest tests.

## [0.7.0] - 2026-12-20

### Added

- Generic LeRobot policy loading in `vla_eval`: policy type is read from checkpoint `config.json` (`smolvla`, `pi0`, ...), replacing the SmolVLA-only loader.
- Unified image input normalization to `[0,1]` float tensors and action clipping to the LIBERO action space; fixes pi0 receiving 0–255 pixels and adds a regression test.
- Per-task VLA aggregation (`summarize_vla_by_task`), `vla_task_summary.csv`, and condition × task success heatmap `plots/vla_success_by_task.png` embedded in `report.html`.
- `rlcb vla-eval --task-ids ... --episodes ...` shard overrides, `rlcb vla-merge` for deduplicated sharded runs, and `rlcb vla-compare` for cross-model comparison reports.
- `scripts/prepare_pi0_offline.py` for local PaliGemma tokenizer paths and legacy pi0 normalization-buffer extraction; pi0 uses `strict=False` only when those legacy buffers are present.
- Real 4090 results: 10-task LIBERO Spatial full benchmark (`vla_libero_full.yaml`, 210 episodes), second SmolVLA checkpoint (`vla_libero_smolvla_hf.yaml`, 30 episodes), pi0 fine-tuned checkpoint (`vla_libero_pi0.yaml`, 30 episodes), and a matched 3-model × 30-episode comparison.
- Showcase reports under `docs/showcase/vla_full`, `vla_smolvla_hf`, `vla_smolvla_subset`, `vla_pi0`, and `vla_model_comparison`; 73 pytest tests.

## [0.6.0] - 2026-12-20

### Added

- `WorldModelPolicy` (`embodied/world_model_policy.py`): neural policy trained inside the learned dynamics model via differentiable rollouts (model-based policy optimization) and evaluated on the real MuJoCo cart-pole.
- `rlcb train-world-model-policy` CLI; included checkpoint `models/world_model_policy_mujoco_pendulum.pt` (800 iterations, 38.7 s on RTX 4090, final loss 15.05).
- `configs/mujoco_pendulum_world_model.yaml` comparing LQR default/conservative with the world-model policy under delay, observation/action noise and mass perturbation (195 episodes); 100% nominal success for world-model policy (RMSE 0.045, control energy 96.2), 100% success at 1-step delay and 0.9–1.1 mass scale.
- Real comparison report under `docs/showcase/mujoco_world_model` and updated world-model guide.
- World-model policy tests (70 total tests at this release).

## [0.5.0] - 2026-12-20

### Added

- Self-contained world-model baseline for the MuJoCo cart-pole: 5-model MLP dynamics ensemble (`embodied/world_model.py`), data collection with LQR+exploration, training/saving/loading, and `WorldModelMPCPolicy` (experimental CEM/MPC planner).
- World-model rollout robustness evaluation (`embodied/world_model_eval.py`) measuring normalized multi-step prediction MSE/RMSE under observation noise, action noise, action delay and mass shifts; `rlcb eval-world-model` CLI with CSV/HTML/PNG outputs.
- `rlcb train-world-model` CLI and included checkpoint `models/world_model_mujoco_pendulum.pt` (val loss 0.00139, 7680 transitions, trained on RTX 4090).
- Real evaluation report under `docs/showcase/world_model_eval` and guide `docs/world_model_guide.md`.
- World-model training/evaluation tests (68 total tests at this release).

## [0.4.0] - 2026-12-20

### Added

- Image perturbation fields `shift_x`, `shift_y` (camera calibration offset simulation) and `rotate_deg` (in-plane camera rotation) for VLA robustness testing.
- Language mode `irrelevant` that replaces the task instruction with an unrelated instruction.
- `configs/vla_libero_multitask.yaml`: three LIBERO Spatial tasks (0, 4, 7) × two initial states × six conditions (36 episodes) with real 4090 results and showcase report.
- `configs/vla_libero_attacks.yaml`: camera shift/rotation, irrelevant instruction and combined shift+blur stress tests with real 4090 results and showcase report.
- Showcase artifacts under `docs/showcase/vla_stress`, `docs/showcase/vla_multitask`, `docs/showcase/vla_attacks`.
- Embodied perturbation tests for camera geometry and irrelevant instruction (62 total tests at this release).

## [0.3.0] - 2026-12-19

### Added

- `embodied` module with deterministic perturbations for embodied/VLA policies:
  - image: brightness, contrast, Gaussian noise, box blur, random black occlusion, camera blackout;
  - language: paraphrase, typo, distractor suffix, instruction override, truncation;
  - action: FIFO vector-action delay buffer and clipped Gaussian action noise.
- `rlcb vla-eval` command and `run_vla_benchmark` harness for closed-loop SmolVLA evaluation on LIBERO (`libero_spatial`) with optional `[vla]` extra (`lerobot[smolvla,libero]`).
- Optional per-episode torch seeding for deterministic flow-matching action sampling; outputs `vla_episodes.csv`, `vla_summary.csv`, `vla_success_by_condition.png` and a self-contained `report.html`.
- Example configs `configs/vla_libero_smoke.yaml` and `configs/vla_libero_stress.yaml`; real RTX 4090 + LIBERO closed-loop verification.
- Embodied perturbation/config tests (60 total tests at this release).

## [0.2.0] - 2026-12-19

### Added

- MuJoCo `InvertedPendulum-v5` cart-pole adapter (`mujoco_inverted_pendulum`) with four-channel observations `[cart_error, cart_velocity, pole_angle, pole_velocity]`, normalized force input, fixed-horizon fall recording, analytic linearization for LQR, and mass/damping/actuator-limit perturbation.
- Optional `[mujoco]` extra and `configs/mujoco_pendulum.yaml` / `configs/mujoco_pendulum_rl.yaml` examples.
- Stochastic action delay via `delay_jitter`: per-step integer delay sampled uniformly from `[delay_steps - delay_jitter, delay_steps + delay_jitter]`, clipped at zero, with deterministic per-episode stream and `delay_jitter` metadata in results.
- `configs/stochastic_delay.yaml` example and MuJoCo/jitter tests.
- Generalized LQR controller to arbitrary state dimension `n` (A is `n x n`, B is `n x 1`, q has length `n`).
- SB3 training/loading now supports `device` selection (`auto` by default, or `cpu`/`cuda`/`cuda:N`); `[mujoco]` extra now includes `imageio` for Gymnasium MuJoCo imports.

### Changed

- The demo run, CLI, reports and docs now expose the MuJoCo adapter and stochastic delay; optional dependencies remain lazily imported.
- Optional CI job now installs `[rl,web,mujoco,dev]` so MuJoCo integration is exercised in CI.

## [0.1.0] - 2026-12-19

### Added

- Three Gymnasium-compatible plants: double integrator, mass-spring-damper, nonlinear inverted pendulum.
- Classical controllers PID (anti-windup) and LQR (continuous CARE with equilibrium feedforward).
- Lightweight CEM-trained tanh policy and adapters for Stable-Baselines3 PPO/SAC/TD3/DDPG.
- Robustness wrapper supporting action delay, observation/action Gaussian noise, relative parameter perturbation, and constant/sine/impulse input disturbance.
- Metrics: RMSE, IAE, overshoot, settling time, control energy, control variation, peak control, final error, success, settled, fell, diverged.
- Deterministic multi-seed experiment runner with common random numbers and Student-t 95% confidence intervals.
- OFAT and grid sweep expansion from YAML, resolved configuration, manifest with config SHA-256 and reproducible trajectory archive.
- Publication-style Matplotlib figures (PNG + PDF), RMSE/control-energy Pareto plot, trajectory confidence bands, and self-contained Plotly interactive view.
- Reports in PDF, Excel, LaTeX and self-contained HTML.
- `rlcb` CLI, FastAPI dashboard/API, built-in demo preset, SB3 and CEM training helpers.
- Test suite, documentation, examples, CI workflow and citation metadata.
