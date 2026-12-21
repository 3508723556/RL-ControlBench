# RL-ControlBench 可复现基线汇总

本文档汇总截至 v1.2.0 的核心实测基线，便于审稿、评审和二次开发时快速核对实验规模、协议与来源文件。所有数字来自仓库代码的实际运行；完整逐回合记录、配置与图见文中链接的 `docs/showcase/` 报告。VLA 确认性结果为 Spatial/Goal 的 24 聚类样本（n=24/条件）；Object/Long-10 与部分攻击/防御试点仍为小样本，应结合置信区间与局限阅读。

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

## 3. MuJoCo 倒立摆与世界模型（195 回合闭环 + 2240 条 rollout + 运动世界模型）

- 动力学集成：7680 条转移，5 个 MLP 集成，验证损失 0.00139；多步开环 rollout 评测 2240 条样本。
- 闭环对比：2 种 LQR + `WorldModelPolicy` × 13 工况 × 5 种子；命令 `rlcb run --config configs/mujoco_pendulum_world_model.yaml --out runs/mujoco-world-model --overwrite`。

| 策略 | 标称成功率 | 标称 RMSE | 标称能耗 | 1 步延迟 | 观测噪声 0.05 | 动作噪声 0.05 | 质量 0.9–1.1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lqr-default` | 100% | 0.038 | 226.5 | 0% | 60% | 100% | 100% |
| `lqr-conservative` | 100% | 0.044 | 86.6 | 100% | 40% | 100% | 100% |
| `world_model` | 100% | 0.045 | 96.2 | 100% | 40% | 80% | 100% |

> CEM/MPC 规划器在 v1.3.0 重新调参后，正式 13 工况 × 5 种子对比标称成功率为 4/5（跌倒 0、RMSE 0.043），延迟 0 步 / 动作噪声 0.02 / 质量 0.9 倍为 5/5，但延迟 2 步仍 0/5，且每步 1024 样本重规划导致控制能耗很高（3424，LQR 为 226），报告见 [mujoco_world_model_mpc/report.html](showcase/mujoco_world_model_mpc/report.html)。运动环境（Hopper / Walker2d / Ant / Humanoid）的世界模型与策略结果见 6.6。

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

## 5. 跨 LIBERO 四套件评分卡（每模型每套件 30 回合，探索性）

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

定义与逐条件表见 [vla_guide.md](vla_guide.md) 第 7 节；原始评分卡见 [vla_crosssuite/scorecard/report.html](showcase/vla_crosssuite/scorecard/report.html)、[vla_scorecard.csv](showcase/vla_crosssuite/scorecard/vla_scorecard.csv)。该矩阵与 v1.2.0 的统一协议（n=24）不可直接混比。

## 6. 配对统计检验与 v1.2.0 扩展实验

命令：`rlcb vla-paired --inputs RUN_A RUN_B --labels A B --out DIR --resamples 2000 --seed 0 --overwrite`。每个对比严格匹配 `(task_suite, task_id, episode, seed, condition)` 键；置信区间为按 `(task_suite, task_id, episode, seed)` 聚类的 percentile bootstrap 95% CI，p 值为同聚类层级的双侧符号翻转置换检验。

历史探索性对比（v0.9.0，每套件 6 个匹配单元）：Goal 上 base vs Plus -20.0 pts（p=0.034）、base vs pi0 -43.3 pts（p=0.034）；13 组经 Holm 校正后全部不显著。完整见 [vla_paired_stats/report.html](showcase/vla_paired_stats/report.html)。

### 6.1 统一动作分块 + 24 聚类（v1.2.0，Spatial/Goal，n=24/条件）

协议：`action_steps=10`；任务 0/4/7 × 8 个初始状态（episode 0–7，在原有 0–3 基础上用 `--episode-start 4` 增量扩样并由 `rlcb vla-merge` 合并）× 5 条件 = 120 回合/模型/套件，**24 个聚类单元**。评分卡：

| 模型 | 套件 | clean | 平均扰动 | 最差扰动条件 | 性能下降 | 保持率 |
|---|---|---:|---:|---|---:|---:|
| SmolVLA (base) | Spatial | 95.8% | 18.8% | blur_r8 (0.0%) | 77.1 pts | 0.196 |
| SmolVLA (Plus) | Spatial | 95.8% | 22.9% | blur_r8 (0.0%) | 72.9 pts | 0.239 |
| pi0 (finetuned) | Spatial | 70.8% | 51.0% | action_delay_5 (8.3%) | 19.8 pts | 0.721 |
| SmolVLA (base) | Goal | 100.0% | 18.8% | blur_r8 (0.0%) | 81.2 pts | 0.188 |
| SmolVLA (Plus) | Goal | 100.0% | 41.7% | both_cameras_blackout (0.0%) | 58.3 pts | 0.417 |
| pi0 (finetuned) | Goal | 87.5% | 47.9% | both_cameras_blackout (29.2%) | 39.6 pts | 0.548 |

24 聚类配对检验（6 组 family，含 Holm 校正）：

| 套件 | 配对（A − B） | A 成功 | B 成功 | 配对差 | 95% CI | 原始 p | Holm p |
|---|---|---:|---:|---:|---|---:|---:|
| Spatial | base − Plus | 34.2% | 37.5% | -3.3 pts | [-10.0, +2.5] | 0.481 | 0.962 |
| Spatial | base − pi0 | 34.2% | 55.0% | -20.8 pts | [-30.8, -10.0] | 0.0025 | **0.010** |
| Spatial | Plus − pi0 | 37.5% | 55.0% | -17.5 pts | [-29.2, -5.0] | 0.0275 | 0.082 |
| Goal | base − Plus | 35.0% | 53.3% | -18.3 pts | [-22.5, -13.3] | 0.0005 | **0.003** |
| Goal | base − pi0 | 35.0% | 55.8% | -20.8 pts | [-28.3, -12.5] | 0.0005 | **0.003** |
| Goal | Plus − pi0 | 53.3% | 55.8% | -2.5 pts | [-12.5, +7.5] | 0.774 | 0.962 |

完整结果见 [vla_unified24/report.html](showcase/vla_unified24/report.html)、[paired_summary.csv](showcase/vla_unified24/paired_summary.csv)；样本量与功效讨论见 [statistical_power.md](statistical_power.md)。

**Object / Long-10 统一协议扩展（v1.3.0，n=12/条件）**：任务 0/4/7 × 4 个初始状态（episode 0–3，12 个聚类）× 5 条件 = 60 回合/模型/套件，`action_steps=10`。

| 模型 | Object（clean / 平均扰动 / 保持率） | Long-10（clean / 平均扰动 / 保持率） |
|---|---|---|
| SmolVLA base | 91.7% / 12.5% / 0.136 | 50.0% / 6.3% / 0.125 |
| SmolVLA-Plus | 91.7% / 12.5% / 0.136 | 83.3% / 20.8% / 0.250 |
| pi0 微调 | 91.7% / 66.7% / 0.727 | 25.0% / 16.7% / 0.667 |

配对检验（6 组 family，Holm 校正）：Object 上 base − pi0 = -43.3 pts（95% CI [-56.7, -28.3], 原始 p=0.003, Holm **0.015**），Plus − pi0 = -43.3 pts（[-53.3, -30.0], p=0.001, Holm **0.006**），base − Plus = 0.0 pts（p=1.000）；Long-10 上 base − Plus = -18.3 pts（[-28.3, -8.3], 原始 p=0.021, Holm 0.084），base − pi0 = -3.3 pts（p=0.909），Plus − pi0 = +15.0 pts（原始 p=0.154, Holm 0.463）。逐条件看，pi0 在 Object 的 blur 11/12、blackout 10/12、语言劫持 10/12，但 5 步延迟仅 1/12；Long-10 clean 为 Plus 10/12、base 6/12、pi0 3/12。完整结果见 [vla_unified12_other/report.html](showcase/vla_unified12_other/report.html)。

### 6.2 迭代式黑盒自适应视觉补丁（v1.2.0，Goal，n=6/条件）

12 次查询 = 5 位置 × 颜色粗搜索；36 次查询 = 粗搜索 + 24 次局部变异（位置 ±12px、颜色 ±80），目标为最大化首个动作块偏移 L2。每条件 n=6，聚类配对（12q − 36q）：

| 模型 | 12q 偏移 L2 | 36q 偏移 L2 | 12q 成功 | 36q 成功 | 配对差 | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| SmolVLA base | 0.165 | 0.274 | 6/6 | 5/6 | +16.7 pts | 1.000 |
| SmolVLA (Plus) | 0.127 | 0.227 | 6/6 | 6/6 | 0.0 pts | 1.000 |
| pi0 (finetuned) | 0.0108 | 0.0140 | 5/6 | 5/6 | 0.0 pts | 1.000 |

完整结果见 [vla_adaptive_iterative/report.html](showcase/vla_adaptive_iterative/report.html)。

### 6.3 攻击缩放与防御 v1/v2（Goal，n=12/条件，v1.2.0 + v1.3.0）

协议：任务 0/4/7 × 4 个初始状态（episode 0–3，12 个聚类），`action_steps=10`。v1 净化器（3 层残差卷积，216 帧 agentview + 通用合成扰动，验证 MSE 0.0351→0.0194）；v2 净化器（两级残差 U-Net `resunet_v2`，960 帧双相机、`eval_matched` 评估同分布扰动，1800 步，验证 MSE 0.0283→0.0137）；median3+EMA 为 3×3 中值滤波 + 动作 EMA（0.5）；自适应补丁为防御感知攻击；v1.3.0 另测无防御的 72 查询与 32px 补丁。`clean` 参考取同一 episodes 0–3 的 unified24 Goal 结果。

| 条件 | SmolVLA base | SmolVLA-Plus | pi0 微调 |
|---|---:|---:|---:|
| clean（参考） | 12/12 | 12/12 | 10/12 |
| clean + purify v1 | 10/12 | 12/12 | 9/12 |
| clean + purify v2 | 12/12 | 11/12 | 10/12 |
| 复合扰动（无防御） | 5/12 | 5/12 | 6/12 |
| 复合 + purify v1 | 1/12 | 3/12 | 5/12 |
| 复合 + purify v2 | 2/12 | 1/12 | 6/12 |
| 复合 + median3 + EMA | 4/12 | 4/12 | 5/12 |
| 自适应 12q（24px） | 7/12 | 12/12 | 11/12 |
| 自适应 12q + purify v1 | 5/12 | 12/12 | 10/12 |
| 自适应 36q（24px） | 7/12 | 8/12 | 11/12 |
| 自适应 36q + purify v1 | 5/12 | 9/12 | 10/12 |
| 自适应 36q + purify v2 | 6/12 | 7/12 | 11/12 |
| 自适应 72q（24px） | 8/12 | 7/12 | 10/12 |
| 自适应 36q（32px） | 8/12 | 8/12 | 11/12 |

关键配对（每个模型内部 13 组比较做 Holm 校正）：

| 模型 | 比较（A − B） | 配对差 | 95% CI | 原始 p | Holm p |
|---|---|---:|---|---:|---:|
| Plus | 查询预算 36q − 12q（无防御） | -33.3 pts | [-58.3, -8.3] | 0.125 | 1.000 |
| Plus | 查询预算 72q − 12q（无防御） | -41.7 pts | [-66.7, -16.7] | 0.068 | 0.890 |
| base | 36q 下 32px − 24px 补丁 | +8.3 pts | [-16.7, +33.3] | 1.000 | 1.000 |
| base | 复合：purify v1 − 无防御 | -33.3 pts | [-58.3, -8.3] | 0.122 | 1.000 |
| base | 复合：purify v2 − 无防御 | -25.0 pts | [-50.0, 0.0] | 0.246 | 1.000 |
| Plus | 复合：purify v2 − 无防御 | -33.3 pts | [-66.7, 0.0] | 0.222 | 1.000 |
| base | 复合：purify v2 − v1 | +8.3 pts | [-16.7, +33.3] | 1.000 | 1.000 |
| pi0 | 复合：purify v2 − v1 | +8.3 pts | [0.0, +25.0] | 1.000 | 1.000 |
| Plus | 自适应 36q：purify v2 − v1 | -16.7 pts | [-41.7, 0.0] | 0.518 | 1.000 |

结论：Plus 对查询预算最敏感（12/12→8/12→7/12），但 72q vs 12q 经 Holm 校正后仍不显著（0.890）；32px 补丁与 24px 无显著差异。防御 v2 相比 v1 在 clean 与 base/pi0 上更少损害（并略有改善），但对 Plus 更差，且 v2 相对无防御在复合扰动/自适应补丁下仍无收益；所有防御配对 Holm p=1.0。完整结果见 [vla_attack_defense_v2/report.html](showcase/vla_attack_defense_v2/report.html) 与 [vla_defense/report.html](showcase/vla_defense/report.html)。

### 6.4 复合扰动与 12 查询自适应补丁早期试点（v1.0.0，Goal，n=6/条件）

| 模型 | clean | 复合视觉+动作 | 复合传感器+语言 | 自适应视觉补丁（12q） |
|---|---:|---:|---:|---:|
| SmolVLA (base) | 6/6 | 3/6 | 0/6 | 3/6 |
| SmolVLA (Plus) | 6/6 | 3/6 | 0/6 | 6/6 |
| pi0 (finetuned) | 5/6 | 4/6 | 2/6 | 5/6 |

完整结果见 [vla_compound_adaptive/report.html](showcase/vla_compound_adaptive/report.html)。

### 6.5 历史版本 n=12 统一协议（v1.0.0）

Spatial/Goal 任务 0/4/7 × 4 个初始状态 × 5 条件 = 60 回合/模型（每条件 n=12，12 聚类）；Goal 上 base vs Plus -18.3 pts（原始 p=0.0075，Holm p=0.045），base vs pi0 -20.0 pts（p=0.014，Holm p=0.070），Spatial 三组均不显著。完整见 [vla_unified/scorecard/report.html](showcase/vla_unified/scorecard/report.html)。

### 6.6 足式/四足/人形运动：Hopper / Walker2d / Ant / Humanoid（v1.1.0–v1.3.0）

- Hopper：120k 步 SAC，12,000 条转移世界模型。
- Walker2d：**300k 步** SAC（v1.3.0 由 80k 升级），24,000 条转移、hidden 320 世界模型（val_loss 0.007236）；80k 基线见 v1.2.0 发布说明。
- Ant：正式为 **80k 步** SAC，12,000 条转移世界模型；另完成 300k 策略对照（`models/sac_ant_300k.zip`）与 40k 转移/hidden 384 世界模型消融。
- Humanoid（探索性）：250k 步 SAC、24,000 条转移、hidden 256 世界模型；rollout 为 4 回合 × 6 起点。

世界模型每条件 8 回合 × 10 起点（每步长 n=80；Humanoid 为 4×6、n=24）；策略每条件 5 种子、最多 1000 步：

| 环境（策略） | 条件 | h=1 NMSE | h=20 NMSE | 策略生存步数 | 平均回报 |
|---|---|---:|---:|---:|---:|
| Hopper（120k） | nominal | 0.0015 | 0.1222 | 191.8 | 544.1 |
| Hopper（120k） | action_delay_2 | 0.0637 | 1.4052 | 151.2 | 431.4 |
| Walker2d（300k） | nominal | 0.0181 | 0.2962 | 449.4 | 1541.6 |
| Walker2d（300k） | action_delay_2 | 0.3386 | 1.4531 | 430.4 | 1414.9 |
| Ant（80k） | nominal | 0.6157 | 0.7714 | 869.8 | 738.5 |
| Ant（80k） | action_delay_2 | 0.7969 | 0.9045 | 330.0 | 169.2 |
| Humanoid（250k，探索） | nominal | 0.1349 | 0.9727 | 195.0 | 987.7 |
| Humanoid（250k，探索） | action_delay_2 | 0.3259 | 1.1594 | 190.4 | 909.4 |

补充：Walker2d 300k 相对 80k 把标称速度 0.529→2.235、回报 597→1542、生存 401→449（跌倒率 1.0→0.8），观测/动作噪声与质量摄动下生存 837–875 步；Ant 300k 更快（1.975 m/s、回报 887、动作噪声 0.2 下 1000 步全存活）但标称生存降至 370.2（跌倒率 1.0），因此正式基线保留 80k；Ant 世界模型扩到 40k 转移/hidden 384 后 val_loss 0.5249→0.5196、标称 h=1 NMSE 0.6157→0.6141，说明瓶颈不在数据量；Humanoid 标称仅 195 步且世界模型质量摄动 NMSE 达 879/984（h=1），仅作探索性基线。完整 7 条件与解读见 [locomotion_guide.md](locomotion_guide.md) 及 [Hopper](showcase/hopper_world_model/report.html)、[Walker2d](showcase/walker2d_world_model/report.html)、[Ant](showcase/ant_world_model/report.html)、[Humanoid](showcase/humanoid_world_model/report.html) 报告。

## 7. 复现与产物索引

```bash
# 核心控制基线
rlcb demo --out runs/demo --seeds 5

# 世界模型策略对比
rlcb run --config configs/mujoco_pendulum_world_model.yaml --out runs/mujoco-world-model --overwrite

# VLA 评测（需 [vla] 与 CUDA）
rlcb vla-eval --config configs/vla_libero_full.yaml --out runs/vla-full --overwrite
rlcb vla-eval --config configs/vla_adaptive_iterative.yaml --out runs/adaptive_iter_base --overwrite
rlcb train-vla-purifier --task-suite libero_goal --steps 1200 --out models/vla_purifier.pt --device cuda
rlcb vla-eval --config configs/vla_defense.yaml --model-path /path/to/smolvla_libero --out runs/defense_static --overwrite
rlcb vla-scorecard --inputs RUN_A RUN_B --labels A B --out runs/scorecard --overwrite
rlcb vla-paired --inputs RUN_A RUN_B --labels A B --out runs/paired --overwrite

# 足式/四足运动（需 [rl,mujoco]）
rlcb train-locomotion-policy --env walker2d --timesteps 80000 --out models/sac_walker2d.zip --device cuda:0
rlcb train-locomotion-world-model --env walker2d --policy models/sac_walker2d.zip --out models/world_model_mujoco_walker2d.pt --device cuda:0
rlcb eval-locomotion --env walker2d --policy models/sac_walker2d.zip --world-model models/world_model_mujoco_walker2d.pt --out runs/eval_walker2d --overwrite
```

- 全部展示报告与 CSV：[docs/showcase/index.html](showcase/index.html)
- VLA 方法学、评分卡与跨套件讨论：[docs/vla_guide.md](vla_guide.md)
- 世界模型指南：[docs/world_model_guide.md](world_model_guide.md) · 运动指南：[docs/locomotion_guide.md](locomotion_guide.md) · Hopper 指南：[docs/hopper_guide.md](hopper_guide.md)
- 版本记录：[CHANGELOG.md](../CHANGELOG.md)

## 8. 基线使用限制

- VLA 统一协议已覆盖四个 LIBERO 套件：Spatial/Goal 为 3 个任务 × 8 个初始状态（n=24 聚类/条件），Object/Long-10 为 3 个任务 × 4 个初始状态（n=12 聚类/条件）；每套件仍只有 3 个任务，早期复合扰动试点与迭代自适应补丁试点仍为 n=6。
- 不同模型的训练数据、规模与本地推理配置不同；统一 `action_steps=10` 已覆盖 Spatial/Goal（v1.2.0）与 Object/Long-10（v1.3.0）统一协议，v0.8–0.9 跨套件矩阵保留原生 10/50 动作分块，仅作历史探索。
- 攻击为无梯度、动作偏移最大化的黑盒方法（12/36/72 查询，24/32px 单一补丁），不是梯度或最强攻击；复合扰动只有一种参数组合。
- 防御只覆盖测试时图像净化（v1 残差卷积 / v2 `resunet_v2` + `eval_matched`、中值/盒式滤波）与动作 EMA，未做策略对抗微调；v2 比 v1 温和但对 Plus 更差，两代净化器相对无防御均无显著收益（Holm p=1.0），详见 6.3。
- 运动世界模型覆盖 Hopper / Walker2d / Ant / Humanoid，但均为单种子 SAC：Walker2d 300k 标称仍 4/5 跌倒；Ant 正式为 80k（标称生存 869.8 步），300k 对照更快但标称更易跌倒，Ant 105 维世界模型对观测噪声极敏感；Humanoid 250k 仅能行走约 195 步，其世界模型对质量摄动失效（NMSE 879/984）；尚未训练 locomotion 模型内策略或 MPC。倒立摆 CEM/MPC 调参后标称 4/5，但控制能耗远高于 LQR、延迟 2 步仍 0/5。
- 基线用于可复现对比与回归测试；论文引用时需按实际实验协议、样本量和版本号报告。
