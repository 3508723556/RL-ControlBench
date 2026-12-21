# RL-ControlBench

**Reproducible robustness evaluation and visualization for reinforcement learning, classical control, world models and embodied VLA policies.**

RL-ControlBench answers a practical question: a policy that works under nominal conditions may fail under delay, noise, parameter shifts, sensor degradation or language conflicts. The platform provides unified environments, perturbation injection, metrics, automated sweeps, statistical analysis and self-contained reports.

[![CI](https://github.com/3508723556/RL-ControlBench/actions/workflows/ci.yml/badge.svg)](https://github.com/3508723556/RL-ControlBench/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/3508723556/RL-ControlBench?color=orange)](https://github.com/3508723556/RL-ControlBench/releases)
![Version](https://img.shields.io/badge/version-1.2.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)

- Live project page: https://3508723556.github.io/RL-ControlBench/
- Leaderboard: https://3508723556.github.io/RL-ControlBench/leaderboard.html
- Showcase: https://3508723556.github.io/RL-ControlBench/showcase/index.html
- Full documentation (Chinese): [README.md](README.md), [VLA guide](docs/vla_guide.md), [World-model guide](docs/world_model_guide.md), [Locomotion guide](docs/locomotion_guide.md), [Hopper guide](docs/hopper_guide.md), [Baseline summary](docs/benchmark_baseline.md), [Technical report](docs/technical_report.md), [Statistical power](docs/statistical_power.md), [Safety card](docs/safety_card.md)

## What is included

| Area | Contents |
|---|---|
| Classical control & RL | Double integrator, spring-damper, nonlinear inverted pendulum, MuJoCo cart-pole; PID, LQR, CEM, SB3 PPO/SAC/TD3/DDPG; delay, noise, parameter and disturbance sweeps; PDF/Excel/LaTeX/HTML reports and Plotly pages |
| Embodied VLA | Generic LeRobot policy loader (SmolVLA base / HF / Plus, pi0 fine-tuned); LIBERO Spatial/Object/Goal/Long-10; image/language/action perturbations, compound perturbations, defense-aware iterative black-box adaptive patches, CNN image purifier / median filter / action-EMA defenses; multi-task, multi-episode, incremental `episode_start` sharding, cross-model comparison, scorecard, paired statistics with Holm correction |
| World models | Learned dynamics ensemble for MuJoCo cart-pole, Hopper, Walker2d and Ant; multi-step rollout error evaluation under noise/delay/mass shifts; differentiable-rollout `WorldModelPolicy` for cart-pole; locomotion SAC policy robustness with survival/fall-rate/velocity/return/energy metrics |
| Statistics | Paired cluster bootstrap 95% CI, two-sided sign-flip permutation test, Holm-Bonferroni adjusted p-values and statistical power notes |
| Engineering | Installable Python package, `rlcb` CLI, bundled example configs (`rlcb init-config`), pytest suite, GitHub Actions CI, offline docs/site, wheel and sdist release assets |

## Quick start

```bash
pip install -e .                         # from source
# or from GitHub Release:
# pip install https://github.com/3508723556/RL-ControlBench/releases/download/v1.2.0/rl_controlbench-1.2.0-py3-none-any.whl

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
rlcb train-locomotion-policy --env walker2d --timesteps 80000 --out models/sac_walker2d.zip --device cuda:0
rlcb eval-locomotion --env walker2d --policy models/sac_walker2d.zip --world-model models/world_model_mujoco_walker2d.pt --out runs/eval_walker2d --overwrite
rlcb eval-hopper --policy models/sac_hopper.zip --world-model models/world_model_mujoco_hopper.pt --out runs/hopper --overwrite
```

## Selected verified results

- **Control benchmark (840 episodes):** all PID/LQR nominal runs succeed; 50–100 ms delay degrades default tunings; see [control report](https://3508723556.github.io/RL-ControlBench/showcase/control_demo/report.html).
- **SmolVLA LIBERO Spatial, 10 tasks × 3 initial states × 7 conditions (210 episodes):** clean 24/30, blur 0/30, occlusion 1/30, blackout 0/30, delay 4/30, language override 14/30, irrelevant instruction 0/30.
- **Unified action chunking + 24-cluster sample (Spatial/Goal, n=24/condition, action_steps=10):** Goal base vs Plus −18.3 pts (Holm-adjusted p=0.003), base vs pi0 −20.8 pts (Holm p=0.003); Spatial base vs pi0 −20.8 pts (Holm p=0.010), Plus vs pi0 −17.5 pts (Holm p=0.082). pi0 has much higher robustness retention (0.72 Spatial / 0.55 Goal) despite lower clean Spatial success. See [24-cluster report](https://3508723556.github.io/RL-ControlBench/showcase/vla_unified24/report.html).
- **Iterative black-box adaptive patch (Goal, n=6/condition, 12 vs 36 queries):** mean first-action shift L2 increases from 0.165→0.274 (base), 0.127→0.227 (Plus), 0.0108→0.0140 (pi0), while task success stays 6/6→5/6, 6/6→6/6, 5/6→5/6 (Holm p=1.0). See [adaptive iterative report](https://3508723556.github.io/RL-ControlBench/showcase/vla_adaptive_iterative/report.html).
- **Attack vs. defense (Goal, n=12/condition):** a trained residual-CNN image purifier (216 clean frames, synthetic corruptions, val MSE 0.0351→0.0194), median3 + action EMA and defense-aware adaptive patches. Compound perturbation gives 5–6/12 without defense vs. 1–5/12 with the purifier and 4–5/12 with median3+EMA; 36-query patches drop SmolVLA-Plus from 12/12 to 8/12 (9/12 with purifier) while base stays at 7/12. All defense-vs-attack pairs have Holm p=1.0: simple test-time purification does not provide a stable gain. See [defense report](https://3508723556.github.io/RL-ControlBench/showcase/vla_defense/report.html).
- **Compound / adaptive pilot (LIBERO Goal, n=6/condition):** compound sensor+language reduces SmolVLA base/Plus to 0/6 and pi0 to 2/6; 12-query black-box adaptive patch gives base 3/6, Plus 6/6, pi0 5/6.
- **Locomotion world models (Hopper / Walker2d / Ant):** Hopper nominal h=20 NMSE 0.122 (delay-2 1.405); Walker2d 0.301 (delay-2 1.006), policy survival drops 401.0→163.6 steps under 2-step delay; Ant nominal survival 869.8 steps but its 105-D world model stays poor (h=1 NMSE 0.616, exploratory only).
- **World-model policy (MuJoCo cart-pole, 195 episodes):** 100% nominal, 1-step delay and mass 0.9–1.1; noisy observations/actions reveal degradation vs conservative LQR. CEM/MPC remains experimental (0/5 nominal in the formal run).

## Important limitations

- VLA confirmation window is 3 tasks × 8 initial states (n=24 clusters/condition) on Spatial and Goal only; Object/Long-10 and the iterative adaptive pilot remain n=6. Different checkpoints have different training data, model sizes and native action chunking (unified `action_steps=10` is covered on Spatial and Goal).
- Adaptive patches maximize first-action shift with black-box queries (not gradient attacks); defenses cover test-time image purification, median filtering and action EMA, not adversarial policy fine-tuning.
- Walker2d/Ant policies are single-seed 80k-step SAC; the Ant world model is inaccurate and highly noise-sensitive. There is no humanoid robot task, and the CEM/MPC planner remains experimental (0/5 nominal).
- No external users/PRs or PyPI publication yet; release wheel/sdist are attached to GitHub Releases. PyPI credentials/Trusted Publisher are required for official PyPI upload (see [publishing guide](docs/publishing.md)).
- These results are reproducible baselines, not safety certification or leaderboard ground truth.

## License

MIT License. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
