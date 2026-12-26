# 可复现环境与结果重建指南

本文档说明如何复现核心评测、VLA/运动实验结果，以及如何仅依赖仓库内已提交的 CSV 重建排行榜和统计报告。目标是把“结果可追溯”落实到版本锁定、生成脚本和自动校验三层。

## 1. 环境分层

| 环境 | 用途 | 锁定文件 | 验证情况 |
|---|---|---|---|
| 核心环境 | 低维控制、报告、CLI、Web API、单元测试 | `pyproject.toml` + `requirements-core.lock.txt` | GitHub Actions Python 3.10 / 3.12 已通过 |
| 可选 RL/MuJoCo 环境 | 世界模型、SAC、Walker2d / Ant / Hopper / Humanoid | `pip install -e ".[rl,mujoco,dev]"`（CI 使用最新兼容版本） | GitHub Actions `optional-rl-web-tests` 已通过 |
| 完整 VLA 环境 | SmolVLA / SmolVLA-Plus / pi0 + LIBERO | `requirements-vla.lock.txt`（150 个精确版本） | RTX 4090 服务器 Python 3.12 实测通过 |
| 纯 CPU 查看环境 | 读取展示页、重建排行榜与数值一致性检查 | 核心环境即可 | 本地与 CI 已验证 |

### 关键 VLA 版本快照

- Python 3.12；`torch==2.11.0+cu128`、`torchvision==0.26.0+cu128`
- `lerobot==0.7.1`、`hf_libero==0.1.6`、`robosuite==1.4.0`、`mujoco==3.3.7`
- `numpy==2.5.5`、`scipy==1.18.1`、`pandas==3.1.2`、`gymnasium==1.4.0`
- 完整列表见仓库根目录 `requirements-vla.lock.txt`；其中项目本身以 `-e .` 安装，不绑定远端旧提交。

```bash
# 在一台 Linux GPU 机器上，用 Python 3.12 创建独立环境
python3.12 -m venv .venv-vla
source .venv-vla/bin/activate
pip install --upgrade pip wheel
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-vla.lock.txt
rlcb --version
```

说明：lock 文件是 RTX 4090 服务器的实测快照；CUDA 驱动、Python 小版本或操作系统不同可能要求调整 `torch` 构建标签。模型权重不随仓库分发，准备步骤见 [vla_guide.md](vla_guide.md) 与 `scripts/prepare_smolvla_offline.py`。

## 2. 核心验证与文档一致性

```bash
pip install -e ".[dev]"
pytest -q                              # 核心测试（可选依赖测试按环境跳过）
python scripts/check_docs.py           # 链接、JSON、隐私泄漏
python scripts/check_docs_numbers.py   # README/技术报告/基线中的关键数字 vs CSV
python scripts/build_leaderboard.py    # 仅从 docs/showcase/ 已提交 CSV 重建排行榜
python scripts/analyze_vla_hierarchy.py  # 6 任务层级 bootstrap 与精确任务级检验
python scripts/analyze_vla_mixed_effects.py  # 任务随机截距 Logistic 混合模型（需 statsmodels）
python scripts/analyze_vla_continuous.py  # time-to-success / timeout / wall-time 连续指标
python scripts/power_analysis.py       # 单元级与任务级功效表
python scripts/build_showcase_multiseed.py          # 运动多种子汇总（有 runs/ 原始目录则重算，否则读已提交 per-seed CSV）
python scripts/build_showcase_attack_seeds.py       # 梯度/防御感知攻击 3 种子聚合
python scripts/build_showcase_compound_strength.py  # 复合扰动强度对照与配对检验
python scripts/build_showcase_official_alignment.py # 官方 LeRobot clean 对齐（优先读 runs/ 日志，否则读已提交 JSON）
python scripts/evaluate_world_model_uncertainty.py   # 4 环境深度集成不确定性 + h=1–100 长时域评测
python scripts/analyze_vla_operational.py            # VLA 延迟/动作平滑度/饱和率/显存与运行描述符汇总
python scripts/build_showcase_tasks10.py             # 合并 6 任务 + 新任务 2/3/6/9，生成完整 10 任务统一协议展示
python scripts/analyze_vla_hierarchy.py --showcase vla_unified_tasks10       # 10 任务层级 bootstrap + 精确符号翻转
python scripts/analyze_vla_mixed_effects.py --showcase vla_unified_tasks10  # 10 任务随机截距混合模型
python scripts/analyze_vla_continuous.py --showcase vla_unified_tasks10     # 10 任务连续/运行指标
python scripts/build_showcase_lora_defense.py        # v1–v5 策略权重级 LoRA 3 任务试点报告、CSV 与对比图（优先读 runs/，否则读已提交 experiments）
python scripts/build_showcase_lora_pgd.py            # 全图 l_inf PGD 评估汇总/配对与 pgd_linf_report.html
python scripts/build_showcase_lora_tasks10.py        # v3 LoRA 全 10 任务 Goal n=40 配对/任务层级/多种子/遥测报告
```

`scripts/check_docs_numbers.py` 会检查：

- 版本徽章与 `pyproject.toml` 一致；
- 6 任务评分卡/配对差是否与 `docs/showcase/vla_unified_tasks6/*.csv` 一致；
- 10 任务评分卡、单元级/任务级显著数（9/12、4/12）、Goal mixed-effects OR 与超时率是否与 `docs/showcase/vla_unified_tasks10/*.csv` 一致；
- 任务层级、混合模型、连续指标、官方对齐、3 种子攻击、复合强度、运动多种子关键数值是否与 CSV 一致；
- Walker2d / Ant / Hopper / Humanoid 多种子数值与 VLA lock 关键版本；
- LoRA v1–v5 训练验证 MSE、检查点 best_step、3 任务闭环成功数与组内 Holm 是否与 `docs/showcase/vla_lora_policy_defense/*.csv` 一致；
- 全图 l_inf PGD（`gradient_linf`）评估的 baseline/v3/v5 成功数（base baseline 10/12；Plus baseline/v3/v5 均 9/12）、delta ≤8 像素与配对结果是否一致；
- 全 10 任务 Goal n=40 LoRA v3 配对、任务级精确检验（0/12）、留出/已见拆分、遥测与 3 seed 敏感性是否与 `docs/showcase/vla_lora_tasks10/*.csv` 一致。

## 3. 仅用仓库文件重建展示页

展示报告和所有聚合 CSV 已放在 `docs/showcase/`（含 150+ 份自包含 HTML 报告）。排行榜生成脚本 `scripts/build_leaderboard.py` 只读取这些已提交 CSV，不依赖本地 `runs/` 目录：

```bash
python scripts/build_leaderboard.py
```

逐回合实验配置与 CSV 位于 `docs/showcase/vla_unified_tasks6/experiments/`、`docs/showcase/vla_gradient_policy_defense/experiments/`、`docs/showcase/vla_compound_strength/experiments/` 等目录，可直接审计或重新做配对统计。`scripts/build_showcase_*.py` 生成 v1.6.0 的聚合 CSV、PNG 与 HTML；运动多种子和梯度攻击脚本优先读取本地 `runs/` 原始运行，缺失时回退到已提交的 per-seed CSV/experiments 目录。`docs/showcase/` 中的报告为自包含 HTML，不加载外部脚本、样式或字体。

## 4. 新实验的最小复现命令

```bash
# 6 任务 VLA 协议（示例：SmolVLA base Goal 新增任务 1/5/8，再与旧任务合并）
rlcb vla-eval --config configs/vla_crosssuite_smolvla.yaml --task-suite libero_goal \
  --max-steps 300 --task-ids 1,5,8 --episodes 8 --action-steps 10 \
  --name tasks6-base-goal --out runs/tasks6_base_goal --overwrite
rlcb vla-merge --inputs runs/unified24_base_goal runs/tasks6_base_goal \
  --out runs/unified_tasks6_base_goal --overwrite

# 白盒梯度补丁与防御感知梯度补丁
rlcb vla-eval --config configs/vla_gradient_attack.yaml \
  --model-path ~/vla_env/models/smolvla_libero --out runs/gradient_patch_base --overwrite
rlcb vla-eval --config configs/vla_gradient_attack_v3_defended.yaml \
  --out ~/vla_env/vla_runs/gradient_patch_v3_defended --overwrite

# Ant 世界模型鲁棒归一化（防止常量特征把 0.02 噪声放大为 20σ）
rlcb train-locomotion-world-model --env ant --policy models/sac_ant.zip \
  --state-std-floor 0.05 --out models/world_model_mujoco_ant_robust.pt --device cuda:0
rlcb eval-locomotion --env ant --policy models/sac_ant.zip \
  --world-model models/world_model_mujoco_ant_robust.pt --out runs/eval_ant_robust --overwrite

# 策略权重级 LoRA 防御（v3/v4/v5 配方：训练任务 1/2/3/5/6/8/9；默认单视图，--corrupt-views 2 --corruption-aggregation max 为 v4，--adversarial-steps 2 等为 v5）
rlcb train-vla-lora --model-path ~/vla_env/models/smolvla_libero \
  --task-suite libero_goal --task-ids 1,2,3,5,6,8,9 --frames-per-task 24 \
  --steps 100 --batch-size 2 --rank 4 --alpha 8 --lr 5e-5 \
  --corrupt-fraction 1.0 --random-patch-prob 0.35 --clean-weight 0.1 \
  --clean-penalty-weight 500.0 --grad-clip-norm 1.0 --val-every 10 \
  --max-clean-ratio 4.0 --clean-tol 5e-5 \
  --adversarial-steps 2 --adversarial-epsilon 0.03137255 --adversarial-lr 0.00784314 \
  --out models/vla_lora_adapter.pt --device cuda
rlcb vla-eval --config configs/vla_lora_pgd_linf.yaml \
  --model-path ~/vla_env/models/smolvla_libero \
  --lora-path models/vla_lora_adapter.pt --out runs/lora_pgd_linf --overwrite
# 全 10 任务 Goal 评测（n=40/条件）：LoRA 与无 LoRA baseline 均使用相同 task-ids/episodes
rlcb vla-eval --config configs/vla_lora_eval.yaml --task-ids 0,1,2,3,4,5,6,7,8,9 --episodes 4 \
  --model-path ~/vla_env/models/smolvla_libero \
  --lora-path models/vla_lora_adapter.pt --out runs/lora_t10_eval_base --overwrite
rlcb vla-eval --config configs/vla_lora_baseline_extra.yaml --task-ids 0,1,2,3,4,5,6,7,8,9 --episodes 4 \
  --model-path ~/vla_env/models/smolvla_libero --out runs/lora_t10_base_extra --overwrite
rlcb vla-eval --config configs/vla_gradient_attack.yaml \
  --model-path ~/vla_env/models/smolvla_libero \
  --lora-path models/vla_lora_adapter.pt --out runs/lora_grad --overwrite

# 官方 LeRobot/LIBERO clean 流程对齐（示例：SmolVLA base Goal）
# 配置模板见 docs/showcase/vla_official_alignment/config_goal_base.yaml
lerobot-eval --config_path=docs/showcase/vla_official_alignment/config_goal_base.yaml
```

## 5. Docker 与当前未提供的可复现能力

- 提供核心 CPU 镜像 `Dockerfile`（安装核心包与 `[web,interactive]` 依赖，不含 PyTorch/MuJoCo/VLA GPU 栈）；`.github/workflows/docker.yml` 在每次 push/PR 构建镜像并运行 `rlcb --version`、`init-config` 与 `validate` 冒烟测试；版本 tag 触发 GHCR 发布（`ghcr.io/3508723556/rl-controlbench:<tag>`）。完整 VLA/GPU 环境仍由 `requirements-vla.lock.txt` 与 RTX 4090 服务器记录承担，不包含在 CPU Docker 镜像中。
- 完整 VLA 评测仍需要 Linux GPU、本地模型权重和 LIBERO 资源，未纳入普通 GitHub hosted CI；CI 覆盖核心、可选 RL/Web、Docker CPU 镜像构建与轻量单元测试。
- [PyPI v1.12.0](https://pypi.org/project/rl-controlbench/1.12.0/) 的 wheel 和源码包不含原始模型权重。复现配对初态实验可用[中文试用包](publishing.md)中的 CEM 权重、配置与示例脚本。
- VLA 运行遥测（动作平滑度、饱和率、分位延迟、峰值显存）只存在于 v1.7.0 之后新运行的 `vla_operational_audit` 实验；旧的 6 任务 CSV 没有这些列。共享 4090 上的延迟不是纯推理基准。
