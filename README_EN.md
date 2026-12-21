# RL-ControlBench

**Reproducible robustness evaluation and visualization for reinforcement learning, classical control, world models and embodied VLA policies.**

RL-ControlBench answers a practical question: a policy that works under nominal conditions may fail under delay, noise, parameter shifts, sensor degradation or language conflicts. The platform provides unified environments, perturbation injection, metrics, automated sweeps, statistical analysis and self-contained reports.

[![CI](https://github.com/3508723556/RL-ControlBench/actions/workflows/ci.yml/badge.svg)](https://github.com/3508723556/RL-ControlBench/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/3508723556/RL-ControlBench?color=orange)](https://github.com/3508723556/RL-ControlBench/releases)
![Version](https://img.shields.io/badge/version-1.1.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)

- Live project page: https://3508723556.github.io/RL-ControlBench/
- Leaderboard: https://3508723556.github.io/RL-ControlBench/leaderboard.html
- Showcase: https://3508723556.github.io/RL-ControlBench/showcase/index.html
- Full documentation (Chinese): [README.md](README.md), [VLA guide](docs/vla_guide.md), [World-model guide](docs/world_model_guide.md), [Hopper guide](docs/hopper_guide.md), [Baseline summary](docs/benchmark_baseline.md), [Technical report](docs/technical_report.md), [Statistical power](docs/statistical_power.md), [Safety card](docs/safety_card.md)

## What is included

| Area | Contents |
|---|---|
| Classical control & RL | Double integrator, spring-damper, nonlinear inverted pendulum, MuJoCo cart-pole; PID, LQR, CEM, SB3 PPO/SAC/TD3/DDPG; delay, noise, parameter and disturbance sweeps; PDF/Excel/LaTeX/HTML reports and Plotly pages |
| Embodied VLA | Generic LeRobot policy loader (SmolVLA base / HF / Plus, pi0 fine-tuned); LIBERO Spatial/Object/Goal/Long-10; image/language/action perturbations; multi-task, multi-episode, sharded runs, cross-model comparison, scorecard and paired statistics |
| World models | Learned dynamics ensemble for MuJoCo cart-pole and Hopper; multi-step rollout error evaluation under noise/delay/mass shifts; differentiable-rollout `WorldModelPolicy` for cart-pole; Hopper SAC policy robustness with survival/velocity/return/energy metrics |
| Statistics | Paired cluster bootstrap 95% CI, two-sided sign-flip permutation test, Holm-Bonferroni adjusted p-values and statistical power notes |
| Engineering | Installable Python package, `rlcb` CLI, bundled example configs (`rlcb init-config`), pytest suite, GitHub Actions CI, offline docs/site, wheel and sdist release assets |

## Quick start

```bash
pip install -e .                         # from source
# or from GitHub Release:
# pip install https://github.com/3508723556/RL-ControlBench/releases/download/v1.1.0/rl_controlbench-1.1.0-py3-none-any.whl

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
rlcb eval-hopper --policy models/sac_hopper.zip --world-model models/world_model_mujoco_hopper.pt --out runs/hopper --overwrite
```

## Selected verified results

- **Control benchmark (840 episodes):** all PID/LQR nominal runs succeed; 50–100 ms delay degrades default tunings; see [control report](https://3508723556.github.io/RL-ControlBench/showcase/control_demo/report.html).
- **SmolVLA LIBERO Spatial, 10 tasks × 3 initial states × 7 conditions (210 episodes):** clean 24/30, blur 0/30, occlusion 1/30, blackout 0/30, delay 4/30, language override 14/30, irrelevant instruction 0/30.
- **Unified action chunking + expanded sample (Spatial/Goal, n=12/condition, action_steps=10):** Goal base vs Plus −18.3 pts (Holm-adjusted p=0.045), base vs pi0 −20.0 pts (Holm p=0.070); Spatial differences not significant. See [leaderboard](https://3508723556.github.io/RL-ControlBench/leaderboard.html).
- **Compound / adaptive pilot (LIBERO Goal, n=6/condition):** compound sensor+language reduces SmolVLA base/Plus to 0/6 and pi0 to 2/6; 12-query black-box adaptive patch gives base 3/6, Plus 6/6, pi0 5/6.
- **World-model policy (MuJoCo cart-pole, 195 episodes):** 100% nominal, 1-step delay and mass 0.9–1.1; noisy observations/actions reveal degradation vs conservative LQR. CEM/MPC remains experimental (0/5 nominal in the formal run).

## Important limitations

- VLA results are simulation-only (LIBERO) and mostly 3 tasks × 2–4 initial states per suite; small samples produce wide intervals. Object/Long-10 still use n=6 per condition.
- Different checkpoints have different training data, model sizes and native action chunking; unified `action_steps=10` is covered on Spatial and Goal.
- Adaptive visual patch and compound perturbations are pilot-level with limited query budgets/parameter settings, not strongest-case adversarial attacks.
- The world model covers cart-pole and Hopper prediction; there is no humanoid/quadruped world-model control policy yet.
- No external users/PRs or PyPI publication yet; release wheel/sdist are attached to GitHub Releases. PyPI credentials/Trusted Publisher are required for official PyPI upload (see [publishing guide](docs/publishing.md)).
- These results are reproducible baselines, not safety certification or leaderboard ground truth.

## License

MIT License. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
