# RL-ControlBench 可复现基线汇总

本文档汇总截至 v1.1.0 的核心实测基线，便于审稿、评审和二次开发时快速核对实验规模、协议与来源文件。所有数字来自仓库代码的实际运行；完整逐回合记录、配置与图见文中链接的 `docs/showcase/` 报告。小样本结果仅用于展示评测能力和建立可复现基线，不构成排行榜或显著性结论。

## 1. 运行环境

- 控制基准：本地 Windows + Python 3.10/3.12（核心路径纯 NumPy/SciPy，不需要 GPU）；服务器 Linux + Python 3.12。
- GPU 实验：Linux 服务器，8×NVIDIA RTX 4090 24GB；VLA 环境为 PyTorch 2.11.0+cu128、LeRobot 0.7.1、hf-libero 0.1.6、robosuite 1.4.0、MuJoCo 3.3.7；核心环境另含 Stable-Baselines3。
- 判定原则：优先使用仓库代码与原始 CSV；不同版本的实验协议变化均在发布说明和 `docs/vla_guide.md` 中披露。

## 2. 低维控制基准（840 回合）

命令：`rlcb demo --out runs/demo --seeds 5`。3 个对象 × PID/LQR × 28 工况 × 5 种子；控制周期 50 ms，动作空间归一化到 `[-1, 1]`。

标称工况（固定初值、无随机扰动，5 个种子指标相同）：

| 对象 | 策略 | 成功率 | RMSE | 超调 (%) | 调节时间 (s) | 控制能耗 |
|---|---|---:|---:|---:|---:|---:|
| `double_integrator` | PID | 100% | 0.2858 | 0.47 | 1.65 | 15.15 |
| `double_integrator` | LQR | 100% | 0.2801 | 0.00 | 1.45 | 16.03 |
| `spring_damper` | PID | 100% | 0.1948 | 1.66 | 0.55 | 68.74 |
| `spring_damper` | LQR | 100% | 0.2193 | 0.00 | 1.30 | 54.26 |
| `inverted_pendulum` | PID | 100% | 0.0364 | 4.25 | 0.30 | 19.25 |
| `inverted_pendulum` | LQR | 100% | 0.0455 | 0.00 | 0.55 | 0.25 |

动作延迟成功率：

| 对象 | 策略 | 0 步 | 1 步 (50 ms) | 2 步 (100 ms) |
|---|---|---:|---:|---:|
| `double_integrator` | PID / LQR | 100% | 100% | 0% |
| `spring_damper` | PID | 100% | 100% | 0% |
| `spring_damper` | LQR | 100% | 0% | 0% |
| `inverted_pendulum` | PID / LQR | 100% | 0% | 0% |

原始报告：[control_demo/report.html](showcase/control_demo/report.html)、[summary.csv](showcase/control_demo/summary.csv)；详细解读见 [demo_results.md](demo_results.md)。

## 3. MuJoCo 倒立摆与世界模型（195 回合闭环 + 2240 条 rollout）

- 动力学集成：7680 条转移，5 个 MLP 集成，验证损失 0.00139；多步开环 rollout 评测 2240 条样本。
- 闭环对比：2 种 LQR + `WorldModelPolicy` × 13 工况 × 5 种子；命令 `rlcb run --config configs/mujoco_pendulum_world_model.yaml --out runs/mujoco-world-model --overwrite`。

| 策略 | 标称成功率 | 标称 RMSE | 标称能耗 | 1 步延迟 | 观测噪声 0.05 | 动作噪声 0.05 | 质量 0.9–1.1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lqr-default` | 100% | 0.038 | 226.5 | 0% | 60% | 100% | 100% |
| `lqr-conservative` | 100% | 0.044 | 86.6 | 100% | 40% | 100% | 100% |
| `world_model` | 100% | 0.045 | 96.2 | 100% | 40% | 80% | 100% |

> v1.0.0 另对 CEM/MPC 规划器默认参数做了小规模调参（`configs/mujoco_pendulum_world_model_mpc.yaml`）：5 种子快速扫参中轨迹误差下降、多数情况不再跌倒，但正式 13 工况 × 5 种子对比标称成功率仍为 0/5、控制能耗偏高，因此 MPC 继续作为实验性规划器保留，不纳入正式基线；世界模型目前仍只覆盖 MuJoCo 倒立摆。

世界模型 rollout 误差（h=1/5/10/20 NMSE）与完整说明见 [world_model_guide.md](world_model_guide.md)、[world_model_eval/report.html](showcase/world_model_eval/report.html)、[mujoco_world_model/report.html](showcase/mujoco_world_model/report.html)。

## 4. VLA 全量 Spatial 基准（SmolVLA，210 回合）

`configs/vla_libero_full.yaml`：LIBERO Spatial 全 10 任务 × 3 初始状态 × 7 工况；5 个任务分片在 4090 上并行后由 `rlcb vla-merge` 合并。

| 条件 | 成功/回合 | 成功率 | 95% Wilson 区间 |
|---|---:|---:|---|
| clean | 24/30 | 80.0% | 62.7%–90.5% |
| blur_r8 | 0/30 | 0.0% | 0%–11.4% |
| occlusion_50pct | 1/30 | 3.3% | 0.6%–16.7% |
| both_cameras_blackout | 0/30 | 0.0% | 0%–11.4% |
| action_delay_5 | 4/30 | 13.3% | 5.3%–29.7% |
| language_override | 14/30 | 46.7% | 30.2%–63.9% |
| irrelevant_instruction | 0/30 | 0.0% | 0%–11.4% |

原始报告：[vla_full/report.html](showcase/vla_full/report.html)、[vla_task_summary.csv](showcase/vla_full/vla_task_summary.csv)。

## 5. 跨 LIBERO 四套件评分卡（每模型每套件 30 回合）

协议：`libero_spatial` / `libero_object` / `libero_goal` / `libero_10`，各取任务 0/4/7 × 2 初始状态 × 5 条件（每条件 n=6）；最大步数 280/280/300/520。模型：SmolVLA base（`n_action_steps=10`）、SmolVLA-Plus（LIBERO-Plus 微调，`n_action_steps=50`）、pi0 微调（`pi0_libero_finetuned_v044`，`n_action_steps=50`）。

| 模型 | 套件 | clean | 平均扰动 | 最差扰动条件 | 性能下降 | 保持率 |
|---|---|---:|---:|---|---:|---:|
| SmolVLA (lerobot) | Spatial | 100.0% | 25.0% | blur_r8 (0.0%) | 75.0 pts | 0.250 |
| SmolVLA (lerobot) | Object | 100.0% | 8.3% | blur_r8 (0.0%) | 91.7 pts | 0.083 |
| SmolVLA (lerobot) | Goal | 100.0% | 20.8% | blur_r8 (0.0%) | 79.2 pts | 0.208 |
| SmolVLA (lerobot) | Long-10 | 66.7% | 4.2% | blur_r8 (0.0%) | 62.5 pts | 0.063 |
| SmolVLA (Plus) | Spatial | 100.0% | 16.7% | blur_r8 (0.0%) | 83.3 pts | 0.167 |
| SmolVLA (Plus) | Object | 66.7% | 12.5% | blur_r8 (0.0%) | 54.2 pts | 0.188 |
| SmolVLA (Plus) | Goal | 100.0% | 45.8% | both_cameras_blackout (0.0%) | 54.2 pts | 0.458 |
| SmolVLA (Plus) | Long-10 | 83.3% | 8.3% | blur_r8 (0.0%) | 75.0 pts | 0.100 |
| pi0 (finetuned) | Spatial | 50.0% | 41.7% | both_cameras_blackout (33.3%) | 8.3 pts | 0.833 |
| pi0 (finetuned) | Object | 66.7% | 70.8% | blur_r8 (50.0%) | -4.2 pts | 1.063 |
| pi0 (finetuned) | Goal | 100.0% | 75.0% | both_cameras_blackout (50.0%) | 25.0 pts | 0.750 |
| pi0 (finetuned) | Long-10 | 16.7% | 8.3% | action_delay_5 (0.0%) | 8.3 pts | 0.500 |

定义与逐条件表见 [vla_guide.md](vla_guide.md) 第 7 节；原始评分卡见 [vla_crosssuite/scorecard/report.html](showcase/vla_crosssuite/scorecard/report.html)、[vla_scorecard.csv](showcase/vla_crosssuite/scorecard/vla_scorecard.csv)。

## 6. 配对统计检验（匹配种子）

命令：`rlcb vla-paired --inputs RUN_A RUN_B --labels A B --out DIR --resamples 2000 --seed 0 --overwrite`。每个对比严格匹配 `(task_suite, task_id, episode, seed, condition)` 键；置信区间为按 `(task_suite, task_id, episode, seed)` 聚类的 percentile bootstrap 95% CI，p 值为同聚类层级的双侧符号翻转置换检验。

总体配对差（model A − model B；均为未校正的探索性检验，每套件仅 6 个匹配单元，最小可达双侧 p ≈ 0.031）：

| 套件 | 对比 | A 成功 | B 成功 | 配对差 | 95% CI | p |
|---|---|---:|---:|---:|---|---:|
| Goal | SmolVLA base vs Plus | 36.7% | 56.7% | -20.0 pts | [-20.0, -20.0] | 0.034 |
| Goal | SmolVLA base vs pi0 | 36.7% | 80.0% | -43.3 pts | [-53.3, -33.3] | 0.034 |
| Goal | SmolVLA Plus vs pi0 | 56.7% | 80.0% | -23.3 pts | [-33.3, -13.3] | 0.050 |
| Object | SmolVLA Plus vs pi0 | 23.3% | 70.0% | -46.7 pts | [-63.3, -30.0] | 0.034 |
| Spatial | SmolVLA base vs HuggingFace SmolVLA | 40.0% | 20.0% | +20.0 pts | [+6.7, +33.3] | 0.117 |
| Spatial | SmolVLA base vs Plus | 40.0% | 33.3% | +6.7 pts | [-6.7, +23.3] | 0.741 |
| Long-10 | SmolVLA base vs Plus | 16.7% | 23.3% | -6.7 pts | [-13.3, 0.0] | 0.491 |

完整 13 组对比与逐条件结果见 [vla_paired_stats/report.html](showcase/vla_paired_stats/report.html) 和 [summary.csv](showcase/vla_paired_stats/summary.csv)。汇总表现在同时提供原始 p 与 13 组 family 的 Holm 校正 p（`p_holm`）；Holm 校正后全部不显著，因此 p≈0.03–0.05 只能视作探索性信号。功效与样本量说明见 [statistical_power.md](statistical_power.md)。

### 6.1 统一动作分块与扩展样本（v1.0.0）

为消除动作分块长度差异，三个模型统一设置 `action_steps=10`；Spatial 与 Goal 各取任务 0/4/7 × 4 个初始状态 × 5 条件 = 60 回合/模型（每条件 n=12）。分数为 `clean / 平均扰动 / 保持率`：

| 模型 | Spatial (n=12/条件) | Goal (n=12/条件) |
|---|---|---|
| SmolVLA (base) | 100.0% / 18.8% / 0.188 | 100.0% / 18.8% / 0.188 |
| SmolVLA (Plus) | 91.7% / 27.1% / 0.295 | 100.0% / 41.7% / 0.417 |
| pi0 (finetuned) | 66.7% / 47.9% / 0.719 | 83.3% / 47.9% / 0.575 |

12 个聚类单元的配对检验：Goal 上 SmolVLA base vs Plus 配对差 -18.3 pts（95% CI [-26.7, -10.0], 原始 p=0.0075, Holm p=0.045），base vs pi0 -20.0 pts（[-31.7, -8.3], 原始 p=0.014, Holm p=0.070），Plus vs pi0 -1.7 pts（p=1.000）；Spatial 上三组配对原始 p 值分别为 0.545 / 0.079 / 0.283，均未达 0.05。完整结果见 [vla_unified/scorecard/report.html](showcase/vla_unified/scorecard/report.html)、[paired_summary.csv](showcase/vla_unified/paired_summary.csv)。

### 6.2 复合扰动与黑盒自适应补丁试点（v1.0.0）

LIBERO Goal，任务 0/4/7 × 2 初始状态，统一 `action_steps=10`，每条件 n=6：

| 模型 | clean | 复合视觉+动作 | 复合传感器+语言 | 自适应视觉补丁 |
|---|---:|---:|---:|---:|
| SmolVLA (base) | 6/6 | 3/6 | 0/6 | 3/6 |
| SmolVLA (Plus) | 6/6 | 3/6 | 0/6 | 6/6 |
| pi0 (finetuned) | 5/6 | 4/6 | 2/6 | 5/6 |

自适应补丁为每回合 12 次查询的黑盒动作偏移最大化试点，不代表最强攻击。完整结果见 [vla_compound_adaptive/report.html](showcase/vla_compound_adaptive/report.html)。

### 6.3 Hopper 足式运动世界模型与策略鲁棒性（v1.1.0）

MuJoCo `Hopper-v5`（11 维观测、3 维动作）；SAC 策略 120k 步；世界模型由 60 episode × 200 步 = 12,000 条转移训练（5 模型集成，val_loss 0.00139867）。世界模型每条件 8 episode × 10 起点（每步长 n=80）；策略每条件 5 种子、最多 1000 步：

| 条件 | h=1 NMSE | h=20 NMSE | 策略生存步数 | 平均前进速度 | 平均回报 | 平均能耗 |
|---|---:|---:|---:|---:|---:|---:|
| nominal | 0.0015 | 0.1222 | 191.8 | 1.843 | 544.1 | 146.1 |
| obs_noise_0.05 | 0.0537 | 0.3498 | 187.4 | 1.875 | 537.6 | 229.8 |
| action_noise_0.2 | 0.0081 | 0.5886 | 183.8 | 1.866 | 525.7 | 179.7 |
| action_delay_2 | 0.0637 | 1.4052 | 151.2 | 1.855 | 431.4 | 285.4 |
| mass_0.9 | 0.0014 | 0.1240 | 195.2 | 1.883 | 561.7 | 155.6 |
| mass_1.1 | 0.0018 | 0.2520 | 193.4 | 1.796 | 539.5 | 149.6 |

策略在所有条件下最终都会在 1000 步上限前因 Hopper 健康终止，因此 `fall_rate=1.0`，平均生存步数更有区分度；动作延迟 2 步影响最大。完整报告见 [hopper_world_model/report.html](showcase/hopper_world_model/report.html) 与 [hopper_guide.md](hopper_guide.md)。

## 7. 复现与产物索引

```bash
# 核心控制基线
rlcb demo --out runs/demo --seeds 5

# 世界模型策略对比
rlcb run --config configs/mujoco_pendulum_world_model.yaml --out runs/mujoco-world-model --overwrite

# VLA 评测（需 [vla] 与 CUDA）
rlcb vla-eval --config configs/vla_libero_full.yaml --out runs/vla-full --overwrite
rlcb vla-scorecard --inputs RUN_A RUN_B --labels A B --out runs/scorecard --overwrite
rlcb vla-paired --inputs RUN_A RUN_B --labels A B --out runs/paired --overwrite
```

- 全部展示报告与 CSV：[docs/showcase/index.html](showcase/index.html)
- VLA 方法学、评分卡与跨套件讨论：[docs/vla_guide.md](vla_guide.md)
- 世界模型指南：[docs/world_model_guide.md](world_model_guide.md)
- 版本记录：[CHANGELOG.md](../CHANGELOG.md)

## 8. 基线使用限制

- VLA 每个跨套件条件只有 n=6，Wilson/bootstrap 区间均较宽；配对置换检验在 6 个聚类下分辨率有限，且未做多重比较校正。
- 不同模型的动作分块长度、训练数据与本地推理配置不同，比较混合了模型与配置差异。
- 所有扰动均为确定性规则扰动，不含优化对抗补丁、自适应攻击、复合多扰动或世界模型策略。
- 世界模型目前覆盖 MuJoCo 倒立摆与 Hopper 预测；Hopper 上尚未训练模型内策略或 MPC 控制器，也未接入人形/四足控制策略。
- 基线用于可复现对比与回归测试；论文引用时需按实际实验协议、样本量和版本号报告。
