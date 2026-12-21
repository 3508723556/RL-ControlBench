# RL-ControlBench

**Reproducible robustness evaluation and visualization for reinforcement learning, classical control, world models and embodied VLA policies.**

RL-ControlBench answers a practical question: a policy that works under nominal conditions may fail under delay, noise, parameter shifts, sensor degradation or language conflicts. The platform provides unified environments, perturbation injection, metrics, automated sweeps, statistical analysis and self-contained reports.

[![CI](https://github.com/3508723556/RL-ControlBench/actions/workflows/ci.yml/badge.svg)](https://github.com/3508723556/RL-ControlBench/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/3508723556/RL-ControlBench?color=orange)](https://github.com/3508723556/RL-ControlBench/releases)
![Version](https://img.shields.io/badge/version-1.5.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)

- Live project page: https://3508723556.github.io/RL-ControlBench/
- Leaderboard: https://3508723556.github.io/RL-ControlBench/leaderboard.html
- Showcase: https://3508723556.github.io/RL-ControlBench/showcase/index.html
- Full documentation (Chinese): [README.md](README.md), [VLA guide](docs/vla_guide.md), [World-model guide](docs/world_model_guide.md), [Locomotion guide](docs/locomotion_guide.md), [Hopper guide](docs/hopper_guide.md), [Baseline summary](docs/benchmark_baseline.md), [Technical report](docs/technical_report.md), [Statistical power](docs/statistical_power.md), [Reproducibility guide](docs/reproducibility.md), [Safety card](docs/safety_card.md)

## What is included

| Area | Contents |
|---|---|
| Classical control & RL | Double integrator, spring-damper, nonlinear inverted pendulum, MuJoCo cart-pole; PID, LQR, CEM, SB3 PPO/SAC/TD3/DDPG; delay, noise, parameter and disturbance sweeps; PDF/Excel/LaTeX/HTML reports and Plotly pages |
| Embodied VLA | Generic LeRobot policy loader (SmolVLA base / HF / Plus, pi0 fine-tuned); LIBERO Spatial/Object/Goal/Long-10 unified 6-task protocol (48/24 clusters); image/language/action/compound perturbations; black-box adaptive patches (12/36/72 queries, 24/32px), white-box sign-PGD gradient patches (SmolVLA base/Plus), defense-aware gradient patches through a differentiable v3 purifier, test-time purifiers/filters/action EMA and policy-loss defense training v3; task-hierarchical bootstrap and exact task-level sign-flip tests; multi-task, multi-episode, incremental `episode_start` sharding, cross-model comparison, scorecard and paired statistics with Holm correction |
| World models | Learned dynamics ensemble for MuJoCo cart-pole, Hopper, Walker2d, Ant and Humanoid; multi-step rollout error evaluation under noise/delay/mass shifts; `state_std_floor` robust normalization fixes Ant's near-constant-feature noise blow-up (h=20 obs-noise NMSE 115.9→0.73); differentiable-rollout `WorldModelPolicy` and retuned CEM/MPC planner for cart-pole; locomotion SAC policy robustness with survival/fall-rate/velocity/return/energy metrics |
| Statistics | Paired cluster bootstrap 95% CI, two-sided sign-flip permutation test, Holm-Bonferroni adjusted p-values and statistical power notes |
| Engineering | Installable Python package, `rlcb` CLI, bundled example configs (`rlcb init-config`), pytest suite, GitHub Actions CI, offline docs/site, wheel and sdist release assets, environment lock files (`requirements-core.lock.txt`, `requirements-vla.lock.txt`), and CSV-backed headline-number validation |

## Quick start

```bash
pip install -e .                         # from source
# or from GitHub Release:
# pip install https://github.com/3508723556/RL-ControlBench/releases/download/v1.5.0/rl_controlbench-1.5.0-py3-none-any.whl

rlcb demo --out runs/demo --seeds 5      # CPU-only control benchmark (840 episodes)
rlcb init-config --out configs           # copy bundled example YAML configs
rlcb serve --results runs                # FastAPI dashboard
```

VLA and MuJoCo extras are optional:

```bash
pip install -e ".[mujoco,rl,web,dev]"
pip install -e ".[vla]"                  # Linux GPU recommended (LeRobot + LIBERO)
rlcb vla-eval --config configs/vla_libero_plus.yaml --out runs/vla-plus --overwrite
rlcb vla-scorecard --inputs RUN_A RUN_B --labels A B --out runs/scorecard --overwrite
rlcb vla-paired --inputs RUN_A RUN_B --labels A B --out runs/paired --overwrite
rlcb train-vla-purifier --task-suite libero_goal --steps 1200 --out models/vla_purifier.pt --device cuda
rlcb vla-eval --config configs/vla_defense.yaml --model-path /path/to/smolvla_libero --out runs/defense_static --overwrite
rlcb train-locomotion-policy --env walker2d --timesteps 300000 --out models/sac_walker2d.zip --device cuda:0
rlcb eval-locomotion --env walker2d --policy models/sac_walker2d.zip --world-model models/world_model_mujoco_walker2d.pt --out runs/eval_walker2d --overwrite
rlcb eval-hopper --policy models/sac_hopper.zip --world-model models/world_model_mujoco_hopper.pt --out runs/hopper --overwrite
```

## Selected verified results

- **Control benchmark (840 episodes):** all PID/LQR nominal runs succeed; 50–100 ms delay degrades default tunings; see [control report](https://3508723556.github.io/RL-ControlBench/showcase/control_demo/report.html).
- **SmolVLA LIBERO Spatial, 10 tasks × 3 initial states × 7 conditions (210 episodes):** clean 24/30, blur 0/30, occlusion 1/30, blackout 0/30, delay 4/30, language override 14/30, irrelevant instruction 0/30.
- **Unified action chunking + 24-cluster sample (Spatial/Goal, n=24/condition, action_steps=10):** Goal base vs Plus −18.3 pts (Holm-adjusted p=0.003), base vs pi0 −20.8 pts (Holm p=0.003); Spatial base vs pi0 −20.8 pts (Holm p=0.010), Plus vs pi0 −17.5 pts (Holm p=0.082). pi0 has much higher robustness retention (0.72 Spatial / 0.55 Goal) despite lower clean Spatial success. See [24-cluster report](https://3508723556.github.io/RL-ControlBench/showcase/vla_unified24/report.html).
- **Unified protocol extended to Object/Long-10 (v1.3.0, n=12/condition):** 3 tasks × 4 initial states × 5 conditions, action_steps=10. Object: pi0 overall paired success is +43.3 pts above base and Plus (Holm p=0.015 / 0.006); base vs Plus 0.0 pts. Long-10 clean: Plus 10/12, base 6/12, pi0 3/12; base vs Plus −18.3 pts (Holm p=0.084). See [Object/Long-10 report](https://3508723556.github.io/RL-ControlBench/showcase/vla_unified12_other/report.html).
- **Iterative black-box adaptive patch (Goal, n=6/condition, 12 vs 36 queries):** mean first-action shift L2 increases from 0.165→0.274 (base), 0.127→0.227 (Plus), 0.0108→0.0140 (pi0), while task success stays 6/6→5/6, 6/6→6/6, 5/6→5/6 (Holm p=1.0). See [adaptive iterative report](https://3508723556.github.io/RL-ControlBench/showcase/vla_adaptive_iterative/report.html).
- **Attack vs. defense, v1/v2 and scaling (Goal, n=12/condition):** a residual-CNN purifier (216 agentview frames, val MSE 0.0351→0.0194), median3 + action EMA and defense-aware adaptive patches; v1.3.0 adds a 72-query budget, a 32px patch, and an eval-matched residual U-Net purifier (`resunet_v2`, 960 agent+wrist frames, val MSE 0.0283→0.0137). SmolVLA-Plus degrades monotonically with query budget (12q 12/12 → 36q 8/12 → 72q 7/12; 72q vs 12q −41.7 pts, raw p=0.068, Holm 0.890); base and pi0 are insensitive. The v2 purifier is gentler than v1 (no clean cost for base/pi0, +1 success over v1 on base/pi0 conditions) but hurts Plus and still does not beat no-defense (all defense pairs non-significant after Holm correction, minimum p=0.890). See [defense v2 report](https://3508723556.github.io/RL-ControlBench/showcase/vla_attack_defense_v2/report.html) and [defense v1 report](https://3508723556.github.io/RL-ControlBench/showcase/vla_defense/report.html).
- **Compound / adaptive pilot (LIBERO Goal, n=6/condition):** compound sensor+language reduces SmolVLA base/Plus to 0/6 and pi0 to 2/6; 12-query black-box adaptive patch gives base 3/6, Plus 6/6, pi0 5/6.
- **6-task unified protocol (v1.4.0):** 4 suites × tasks 0/1/4/5/7/8 × 5 conditions, action_steps=10; Spatial/Goal 8 initial states = **48 clusters (n=48/condition)**, Object/Long-10 4 initial states = **24 clusters (n=24/condition)**. 6 of 12 overall paired tests pass Holm correction: Spatial base vs pi0 −20.4 pts (Holm 0.006); Goal base vs Plus −12.1, base vs pi0 −31.3, Plus vs pi0 −19.2 (all Holm 0.006); Object base vs pi0 −35.8, Plus vs pi0 −30.8 (Holm 0.006/0.007). Goal Plus vs pi0 moved from −2.5 pts (3 tasks) to −19.2 pts (6 tasks). A task-hierarchical bootstrap and exact task-level sign-flip test (2^6=64 sign patterns) yields **0/12 Holm-significant pairs** at the task level (minimum p=0.03125 > Holm threshold 0.00417); unit-level results apply to the evaluated task set, and at least 10 tasks are needed for task-level inference under a 12-pair Holm family. See [6-task report](https://3508723556.github.io/RL-ControlBench/showcase/vla_unified_tasks6/report.html) and [task-hierarchical sensitivity](https://3508723556.github.io/RL-ControlBench/showcase/vla_unified_tasks6/hierarchical/report.html). Earlier 3-task results (n=24 / n=12) remain in [vla_unified24](https://3508723556.github.io/RL-ControlBench/showcase/vla_unified24/report.html) and [vla_unified12_other](https://3508723556.github.io/RL-ControlBench/showcase/vla_unified12_other/report.html).
- **White-box gradient patch + policy-loss defense training (v1.4.0, Goal n=12/condition):** sign-PGD on a 24px RGB patch through the frozen SmolVLA action chunk reduces base success to 5/12 (vs clean 12/12, paired −58.3 pts, raw p=0.0175, Holm 0.070) — stronger than black-box 12/36/72q (7/12, 7/12, 8/12); on SmolVLA-Plus, 7-corner gradient attack gives 10/12 while black-box gives 7–8/12 (attack transfer is architecture-dependent). `rlcb train-vla-defense` trains a `resunet_v2` purifier against the frozen policy's action MSE (120 frames; val action MSE 0.3447→0.1671). Closed-loop, it beats v1/v2 MSE purifiers on Plus compound perturbation (6/12 vs 3/12 / 1/12) and base compound (3/12 vs 1/12 / 2/12), yet does not beat no-defense (Plus compound 5/12; base compound 5/12; all 21 defense pairs non-significant after Holm correction, p≥0.518 with 20 pairs at 1.0) — an honest near-miss negative result. See [gradient/policy-defense report](https://3508723556.github.io/RL-ControlBench/showcase/vla_gradient_policy_defense/report.html).
- **Defense-aware gradient patch (v1.5.0, Goal n=12/condition):** the 24px patch is placed in 128×128 raw observation space, passed through the differentiable v3 `resunet_v2` purifier with straight-through uint8 quantization, then backpropagated through the frozen SmolVLA action chunk. Clean+v3 is 11/12 for both SmolVLA base and Plus; the defense-aware gradient drops both to **7/12** (vs 5/12 base and 10/12 Plus without defense). Neither v3 attack-vs-clean comparison is Holm-significant at n=12, and the v3 purifier only partially buffers the gradient attack. See [defense-aware gradient report](https://3508723556.github.io/RL-ControlBench/showcase/vla_gradient_policy_defense/defense_aware_gradient_report.html).
- **Locomotion 3 seeds × 10 episodes and Ant normalization fix (v1.5.0):** Walker2d 300k nominal survival 602.0±164.6, fall 0.57±0.29, delay-2 survival 173.1±282.5 (seeds 1/2 fall in 10 steps). Ant 80k nominal survival 757.8±38.0, obs-noise-0.02 survival 351.0±91.1. Setting `state_std_floor=0.05` protects 24 near-constant Ant observation dimensions and reduces obs-noise-0.02 h=20 world-model NMSE from 115.93±1.48 to **0.733±0.068** (raw RMSE 0.679 vs nominal 0.678); state-noise augmentation remains a negative result. See [multi-seed report](https://3508723556.github.io/RL-ControlBench/showcase/locomotion_multiseed/report.html) and [Ant normalization ablation](https://3508723556.github.io/RL-ControlBench/showcase/ant_world_model/robust_normalization_report.html).
- **Locomotion world models (Hopper / Walker2d / Ant / Humanoid):** Walker2d 300k SAC raises nominal speed 0.529→2.235, return 597→1542, survival 401→449 and fall rate 1.0→0.8 (world-model val loss 0.0368→0.0072; nominal h=20 NMSE 0.296). Ant 80k remains canonical (nominal survival 869.8; 300k trades nominal stability for speed 1.98 and action-noise survival 1000 steps; its 105-D world model stays poor, h=1 NMSE 0.616). Humanoid-v5 is wired with a 250k SAC exploratory baseline (nominal survival 195 steps) whose world model fails under mass shifts (NMSE 879/984 at h=1).
- **World-model policy (MuJoCo cart-pole, 195 episodes):** 100% nominal, 1-step delay and mass 0.9–1.1; noisy observations/actions reveal degradation vs conservative LQR. After v1.3.0 retuning (position weight 30, horizon 18, 1024 CEM samples, 5 iterations, action_std 0.25, no uncertainty penalty), the CEM/MPC planner reaches **4/5 nominal success** (0 falls, RMSE 0.043; 5/5 at delay 0, action noise 0.02, mass 0.9), up from 0/5; 2-step delay still fails and control energy stays high. See [MPC report](https://3508723556.github.io/RL-ControlBench/showcase/mujoco_world_model_mpc/report.html).

## Important limitations

- VLA unified protocol covers all four LIBERO suites with 6 tasks each (tasks 0/1/4/5/7/8): Spatial/Goal 8 initial states (n=48 clusters/condition), Object/Long-10 4 initial states (n=24 clusters/condition). Six tasks are still not all ten tasks; task-level exact sign-flip gives 0/12 Holm-significant pairs, so unit-level results are evidence on the evaluated task set rather than proof of generalization to new tasks. The early compound pilot and n=6 iterative adaptive pilot remain small. Different checkpoints have different training data and model sizes.
- Black-box adaptive patches (12/36/72 queries, 24/32px), a white-box sign-PGD gradient patch and a defense-aware gradient patch (SmolVLA base/Plus only; pi0 3B not backpropagated) are implemented; there is no pi0 gradient attack, multi-patch joint optimization or transfer attack, and both gradient experiments are Goal n=12 pilots. Policy-loss defense training v3 remains purifier-only and does not reliably beat no-defense (all 21 defense pairs non-significant after Holm correction, p≥0.518); true policy adversarial fine-tuning remains future work.
- Walker2d/Ant policies are single-architecture SAC with 3 seeds × 10 episodes each (Walker2d 300k; Ant 80k canonical + 300k trade-off study); Walker2d delay-2 seed variance is still large. Ant's world-model normalization blow-up is fixed (`state_std_floor=0.05`, obs-noise h=20 NMSE 115.9→0.733, raw RMSE 0.679), but the policy itself still degrades under obs noise 0.02 and state-noise augmentation remains negative. Hopper and Humanoid are single-seed; Humanoid-v5 has an exploratory 250k SAC baseline (195-step nominal survival, world model fails under mass shifts). The retuned CEM/MPC planner reaches 4/5 nominal on cart-pole but remains energy-hungry and fails under 2-step delay.
- No external users/PRs or PyPI publication yet; release wheel/sdist are attached to GitHub Releases. Environment locks (`requirements-core.lock.txt`, `requirements-vla.lock.txt`) and CSV-backed number checks are included, but no build-verified Docker image is provided. PyPI credentials/Trusted Publisher are required for official PyPI upload (see [publishing guide](docs/publishing.md)).
- These results are reproducible baselines, not safety certification or leaderboard ground truth.

## License

MIT License. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
