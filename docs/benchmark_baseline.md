# RL-ControlBench 可复现基线汇总

本文档汇总截至 v1.11.0 的核心实测基线，便于审稿、评审和二次开发时快速核对实验规模、协议与来源文件。所有数字来自仓库代码的实际运行；完整逐回合记录、配置与图见文中链接的 `docs/showcase/` 报告。当前 VLA 主协议为四套件完整 10 个任务（Spatial/Goal 80 聚类、Object/Long-10 40 聚类，共 3600 回合；6 任务结果保留为历史对照）；攻击与防御对比多为 Goal n=12，早期试点与历史矩阵更小，应结合置信区间与局限阅读。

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

## 6. 配对统计检验与多轮扩展实验（v1.2–v1.4）

命令：`rlcb vla-paired --inputs RUN_A RUN_B --labels A B --out DIR --resamples 2000 --seed 0 --overwrite`。每个对比严格匹配 `(task_suite, task_id, episode, seed, condition)` 键；置信区间为按 `(task_suite, task_id, episode, seed)` 聚类的 percentile bootstrap 95% CI，p 值为同聚类层级的双侧符号翻转置换检验。

历史探索性对比（v0.9.0，每套件 6 个匹配单元）：Goal 上 base vs Plus -20.0 pts（p=0.034）、base vs pi0 -43.3 pts（p=0.034）；13 组经 Holm 校正后全部不显著。完整见 [vla_paired_stats/report.html](showcase/vla_paired_stats/report.html)。

### 6.1 统一动作分块 + 四套件 6 任务（v1.4.0，Spatial/Goal 48 聚类；Object/Long-10 24 聚类）

协议：`action_steps=10`；任务 0/1/4/5/7/8（在任务 0/4/7 基础上新增 1/5/8，由 `rlcb vla-merge` 合并）× 5 条件。Spatial/Goal 取 8 个初始状态（episode 0–7）= 240 回合/模型/套件、**48 个聚类单元（n=48/条件）**；Object/Long-10 取 4 个初始状态（episode 0–3）= 120 回合/模型/套件、**24 个聚类单元（n=24/条件）**。评分卡（clean / 平均扰动 / 保持率）：

| 模型 | Spatial | Goal | Object | Long-10 |
|---|---|---|---|---|
| SmolVLA base | 85.4% / 15.1% / 0.177 | 100.0% / 14.6% / 0.146 | 95.8% / 18.8% / 0.196 | 58.3% / 9.4% / 0.161 |
| SmolVLA-Plus | 95.8% / 21.4% / 0.223 | 100.0% / 29.7% / 0.297 | 95.8% / 25.0% / 0.261 | 75.0% / 18.8% / 0.250 |
| pi0 (finetuned) | 66.7% / 45.3% / 0.680 | 93.8% / 55.2% / 0.589 | 91.7% / 64.6% / 0.705 | 33.3% / 27.1% / 0.813 |

12 组整体配对检验（4 套件 × 3 对，Holm 校正 family=12）：

| 套件 | 配对（A − B） | 聚类数 | A 成功 | B 成功 | 配对差 | 95% CI | 原始 p | Holm p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Spatial | base − Plus | 48 | 29.2% | 36.3% | -7.1 pts | [-12.1, -1.7] | 0.0145 | 0.075 |
| Spatial | base − pi0 | 48 | 29.2% | 49.6% | -20.4 pts | [-28.3, -12.1] | 0.0005 | **0.006** |
| Spatial | Plus − pi0 | 48 | 36.3% | 49.6% | -13.3 pts | [-22.5, -4.2] | 0.0125 | 0.075 |
| Goal | base − Plus | 48 | 31.7% | 43.8% | -12.1 pts | [-16.7, -6.7] | 0.0005 | **0.006** |
| Goal | base − pi0 | 48 | 31.7% | 62.9% | -31.3 pts | [-36.7, -25.8] | 0.0005 | **0.006** |
| Goal | Plus − pi0 | 48 | 43.8% | 62.9% | -19.2 pts | [-27.5, -10.8] | 0.0005 | **0.006** |
| Object | base − Plus | 24 | 34.2% | 39.2% | -5.0 pts | [-11.7, +1.7] | 0.240 | 0.721 |
| Object | base − pi0 | 24 | 34.2% | 70.0% | -35.8 pts | [-45.8, -25.0] | 0.0005 | **0.006** |
| Object | Plus − pi0 | 24 | 39.2% | 70.0% | -30.8 pts | [-42.5, -18.3] | 0.001 | **0.007** |
| Long-10 | base − Plus | 24 | 19.2% | 30.0% | -10.8 pts | [-18.3, -3.3] | 0.018 | 0.075 |
| Long-10 | base − pi0 | 24 | 19.2% | 28.3% | -9.2 pts | [-25.8, +7.5] | 0.326 | 0.721 |
| Long-10 | Plus − pi0 | 24 | 30.0% | 28.3% | +1.7 pts | [-12.5, +15.8] | 0.918 | 0.918 |

要点：6/12 组通过单元级 Holm 校正（Spatial base−pi0；Goal 全部 3 对；Object base−pi0、Plus−pi0）；Spatial base−Plus、Spatial Plus−pi0、Long-10 base−Plus 为边界证据（Holm 0.075）。Goal Plus vs pi0 从 3 任务 24 聚类的 −2.5 pts（不显著）变为 6 任务 48 聚类的 −19.2 pts（Holm 0.006），说明任务覆盖会改变结论。

**任务层级敏感性（v1.5.0）**：先按 6 个任务重采样、再在任务内重采样初始状态，并对 6 个任务均值差做精确符号翻转（2⁶=64），12 组 Holm 后 **0/12 显著**。Goal base vs pi0 任务级 p=0.03125、Holm 0.375；Goal Plus vs pi0 p=0.1875、Holm 0.875。因此单元级 6/12 只适用于已测任务集，不能直接外推到未知新任务；至少需要 10 个任务才可能在 12 组 Holm 首门槛 0.00417 下显著。完整结果见 [hierarchical/report.html](showcase/vla_unified_tasks6/hierarchical/report.html) 与 [paired_hierarchical_summary.csv](showcase/vla_unified_tasks6/hierarchical/paired_hierarchical_summary.csv)。

**参数化混合模型与连续指标（v1.6.0）**：任务随机截距 Logistic 模型（参考 base/clean）给出 Goal Plus vs base OR 1.60 [1.23, 2.09]、pi0 3.73 [2.86, 4.87]；Object pi0 3.69 [2.56, 5.34]；Spatial pi0 2.40 [1.84, 3.13]；Long-10 Plus 1.41 [0.96, 2.07]、pi0 1.30 [0.88, 1.92]；任务随机截距 SD 在 Long-10 最大（0.734）。连续指标：Goal 超时率 base/Plus/pi0 为 68.3%/56.3%/37.1%，平均成功步数 113.3/109.9/105.1；Long-10 超时率 80.8%/70.0%/71.7%，平均成功步数 242.4/275.6/273.0。详见 [mixed_effects_report.html](showcase/vla_unified_tasks6/extended/mixed_effects_report.html) 与 [continuous_metrics_report.html](showcase/vla_unified_tasks6/extended/continuous_metrics_report.html)。

**官方 LeRobot/LIBERO 流程对齐（v1.6.0）**：用官方 `lerobot-eval` 在 Goal 任务 0/4/7 × 4 初始状态（n=12，clean，`n_action_steps=10`，seed=1000）重跑：base 12/12、Plus 12/12、pi0 11/12，与本平台 12/12、12/12、10/12 相比，36 个逐回合结果中 35/36 一致（pi0 仅任务 4 episode 2 不同）。官方流程仅验证 clean，不含扰动；配置与结果见 [vla_official_alignment/report.html](showcase/vla_official_alignment/report.html)。

此前 3 任务结果（v1.2.0 Spatial/Goal n=24；v1.3.0 Object/Long-10 n=12）保留在 [vla_unified24/report.html](showcase/vla_unified24/report.html) 与 [vla_unified12_other/report.html](showcase/vla_unified12_other/report.html)。6 任务完整结果见 [vla_unified_tasks6/report.html](showcase/vla_unified_tasks6/report.html)、[paired_summary.csv](showcase/vla_unified_tasks6/paired_summary.csv)；样本量与功效讨论见 [statistical_power.md](statistical_power.md)。

**完整 10 任务统一协议（v1.8.0，3600 回合）**：四套件全部任务 0–9 × 5 条件 × 3 模型，统一 `action_steps=10`、seed=1000。Spatial/Goal 为 10 任务 × 8 初始状态 = **80 聚类、n=80/条件**（400 回合/模型/套件）；Object/Long-10 为 10 任务 × 4 初始状态 = **40 聚类、n=40/条件**（200 回合/模型/套件）；每模型 1200 回合。评分卡（clean / 平均扰动 / 保持率）：Spatial base 90.0%/16.6%/0.184、Plus 97.5%/25.6%/0.263、pi0 67.5%/46.3%/0.685；Goal 90.0/10.9/0.122、96.3/21.3/0.221、86.3/57.5/0.667；Object 87.5/17.5/0.200、97.5/25.6/0.263、87.5/63.1/0.721；Long-10 70.0/12.5/0.179、77.5/18.8/0.242、42.5/35.6/0.838。单元级 12 组配对 **9/12 通过 Holm**：Spatial/Goal/Object 各 3 对全部显著，Long-10 三组均不显著（base−pi0 −13.0 pts，Holm 0.129 最接近）。任务层级精确检验（10 任务，2¹⁰=1024，最小 p=0.001953）为 **4/12 Holm 显著**：Spatial base−pi0 −19.3 pts（Holm 0.039）、Goal base−pi0 −36.5（0.023）、Object base−pi0 −36.5（0.023）、Object Plus−pi0 −28.0（0.039）；其余 8 组未过校正。10 任务混合模型 OR（vs base）：Goal pi0 5.54 [4.48, 6.85]、Plus 1.53 [1.23, 1.91]；Spatial pi0 2.59 [2.09, 3.22]；Object pi0 4.46 [3.31, 5.99]；Long-10 pi0 1.71 [1.27, 2.30]；任务随机截距 SD 0.333–0.673。连续指标全条件超时率（base/Plus/pi0）：Spatial 68.8/60.0/49.5%，Goal 73.3/63.8/36.8%，Object 68.5/60.0/32.0%，Long-10 76.0/69.5/63.0%。完整结果见 [vla_unified_tasks10/report.html](showcase/vla_unified_tasks10/report.html)、[hierarchical/report.html](showcase/vla_unified_tasks10/hierarchical/report.html)、[mixed_effects_report.html](showcase/vla_unified_tasks10/extended/mixed_effects_report.html) 与 [continuous_metrics_report.html](showcase/vla_unified_tasks10/extended/continuous_metrics_report.html)。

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

结论：Plus 对查询预算最敏感（12/12→8/12→7/12），但 72q vs 12q 经 Holm 校正后仍不显著（0.890）；32px 补丁与 24px 无显著差异。防御 v2 相比 v1 在 clean 与 base/pi0 上更少损害（并略有改善），但对 Plus 更差，且 v2 相对无防御在复合扰动/自适应补丁下仍无收益；所有防御配对 Holm 后均不显著（最小 0.890）。完整结果见 [vla_attack_defense_v2/report.html](showcase/vla_attack_defense_v2/report.html) 与 [vla_defense/report.html](showcase/vla_defense/report.html)。

**白盒梯度补丁攻击（v1.4.0，Goal，n=12/条件）**：通过冻结 SmolVLA 的可微 `_get_action_chunk` 反传到 128×128 图像输入，对 24×24 补丁做 30 步 sign-PGD（lr 0.08；base 9 候选，Plus 7 候选）。成功/12 与平均首动作偏移：

| 模型 | clean | 黑盒 12q | 黑盒 36q | 黑盒 72q | 梯度 PGD | 偏移（梯度 / 黑盒 36q） |
|---|---:|---:|---:|---:|---:|---:|
| SmolVLA base | 12/12 | 7/12 | 7/12 | 8/12 | **5/12** | 0.377 / 0.172 |
| SmolVLA-Plus | 12/12 | 12/12 | 8/12 | 7/12 | 10/12 | 0.346 / 0.170 |

配对：base 梯度 vs clean −58.3 pts（95% CI [−83.3, −33.3]，原始 p=0.0175，4 组内 Holm 0.070）；vs 黑盒 12q/36q/72q 为 −16.7/−16.7/−25.0 pts（p=0.511/0.511/0.247，Holm 1.0/1.0/0.741）。Plus 梯度 vs clean −16.7 pts（p=0.497），vs 黑盒 36q +16.7 pts（p=0.623）。pi0（3B）未做梯度反传。

**策略级防御训练 v3（v1.4.0，Goal，n=12/条件）**：`rlcb train-vla-defense` 在 120 帧双相机 Goal 画面上用 `eval_matched` 扰动，把 `resunet_v2` 接在冻结 SmolVLA 输入前，以“净化后动作块 vs 干净动作块”的 MSE 为损失训练（batch 4、300 步、4090 上 204 秒；验证动作 MSE 0.3447→0.1671）。成功/12：

| 模型 | clean | clean+v3 | 复合 | 复合+v1 | 复合+v2 | 复合+v3 | 36q | 36q+v1 | 36q+v2 | 36q+v3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolVLA base | 12/12 | 11/12 | 5/12 | 1/12 | 2/12 | 3/12 | 7/12 | 5/12 | 6/12 | 5/12 |
| SmolVLA-Plus | 12/12 | 11/12 | 5/12 | 3/12 | 1/12 | **6/12** | 8/12 | 9/12 | 7/12 | 7/12 |
| pi0 微调 | 10/12 | 10/12 | 6/12 | 5/12 | 6/12 | 5/12 | 11/12 | 10/12 | 11/12 | 10/12 |

结论：策略级训练把动作误差减半，并在复合扰动上优于 MSE 净化器 v1/v2（base 3/12 vs 1/12、2/12；Plus 6/12 vs 3/12、1/12；Plus 6/12 略高于无防御 5/12，但 v3 vs v2 原始 p=0.074、Holm 0.518），但相对无防御全部 21 组防御配对 Holm 校正后均不显著（p≥0.518，其中 20 组为 1.0），尚无稳定净收益。完整结果见 [vla_gradient_policy_defense/report.html](showcase/vla_gradient_policy_defense/report.html)。

**防御感知白盒梯度补丁（v1.5.0，Goal，n=12/条件）**：补丁先经带直通 uint8 量化的可微 v3 `resunet_v2` 净化器，再反传到冻结 SmolVLA 的动作块（30 步 sign-PGD、lr 0.08，base 9 候选 / Plus 7 候选）：

| 模型 | clean + v3 | 梯度（无防御） | 防御感知梯度 + v3 | 偏移（无防御 / 防御感知） |
|---|---:|---:|---:|---:|
| SmolVLA base | 11/12 | 5/12 | **7/12** | 0.377 / 0.442 |
| SmolVLA-Plus | 11/12 | 10/12 | **7/12** | 0.346 / 0.387 |

配对（family=4，Holm）：base 防御感知攻击 vs 无防御梯度 +16.7 pts（原始 p=0.491，Holm 0.679）、vs clean+v3 −33.3 pts（p=0.120，Holm 0.480）；Plus vs 无防御梯度 −25.0 pts（p=0.265，Holm 0.679）、vs clean+v3 −33.3 pts（p=0.226，Holm 0.679）。v3 对固定梯度补丁有一定缓冲，但防御感知梯度仍把两模型压到 7/12（clean+v3 为 11/12），且 n=12 下均不显著。seed 1000/1001/1002 三次重复（每种子 n=12）的成功数/12：无防御梯度 base 4.33±1.15（13/36）、Plus 9.00±1.00（27/36）；防御感知梯度 base 6.33±0.58（19/36）、Plus 6.67±0.58（20/36）。完整结果见 [defense_aware_gradient_report.html](showcase/vla_gradient_policy_defense/defense_aware_gradient_report.html) 与 [multiseed_attack_report.html](showcase/vla_gradient_policy_defense/multiseed_attack_report.html)。

**复合扰动强度对照（v1.6.0，Goal，n=12/条件）**：`configs/vla_compound_strength.yaml` 设 mild/medium/strong 三档视觉+动作复合扰动与 sensor+language。成功/12（mild/medium/strong/sensor+language）：base 6/5/1/0、Plus 12/5/6/0、pi0 7/6/2/4。strong vs mild 配对差 base −41.7 pts（原始 p=0.125，Holm 0.833）、Plus −50.0 pts（p=0.032，Holm 0.352）、pi0 −41.7 pts（p=0.075，Holm 0.650），12 组 Holm 后均不显著；Plus 上强度不单调（medium 5/12 < strong 6/12）。完整见 [vla_compound_strength/report.html](showcase/vla_compound_strength/report.html)。

### 6.4 复合扰动与 12 查询自适应补丁早期试点（v1.0.0，Goal，n=6/条件）

| 模型 | clean | 复合视觉+动作 | 复合传感器+语言 | 自适应视觉补丁（12q） |
|---|---:|---:|---:|---:|
| SmolVLA (base) | 6/6 | 3/6 | 0/6 | 3/6 |
| SmolVLA (Plus) | 6/6 | 3/6 | 0/6 | 6/6 |
| pi0 (finetuned) | 5/6 | 4/6 | 2/6 | 5/6 |

完整结果见 [vla_compound_adaptive/report.html](showcase/vla_compound_adaptive/report.html)。

### 6.5 历史版本 n=12 统一协议（v1.0.0）

Spatial/Goal 任务 0/4/7 × 4 个初始状态 × 5 条件 = 60 回合/模型（每条件 n=12，12 聚类）；Goal 上 base vs Plus -18.3 pts（原始 p=0.0075，Holm p=0.045），base vs pi0 -20.0 pts（p=0.014，Holm p=0.070），Spatial 三组均不显著。完整见 [vla_unified/scorecard/report.html](showcase/vla_unified/scorecard/report.html)。

### 6.6 足式/四足/人形运动：Hopper / Walker2d / Ant / Humanoid（3–5 种子 × 10 回合，v1.1.0–v1.6.0）

- Hopper：120k 步 SAC × **3 个种子**（seed 0/1/2），每条件 10 回合；标称生存 **532.5±418.8**（种子间 191.8/1000.0/405.6 差异巨大），延迟 2 步 72.3±56.1；12,000 条转移世界模型 h=20 标称/obs0.02/delay2 NMSE 0.111±0.010 / 0.186±0.040 / 1.413±0.171。
- Walker2d：**300k 步 SAC × 3 个种子**，24,000 条转移、hidden 320 世界模型；每条件策略 **10 回合** × 最多 1000 步。
- Ant：**80k 步 SAC × 5 个种子**，12,000 条转移世界模型；v1.5.0 起使用 `--state-std-floor 0.05` 鲁棒归一化（`models/world_model_mujoco_ant_robust*.pt`）；另保留 300k 策略对照、40k/hidden 384 世界模型与状态噪声增广负结果。
- Humanoid（探索性）：250k 步 SAC 单种子、24,000 条转移、hidden 256 世界模型；10 回合标称生存 220.2、质量 0.9/1.1 倍摄动下世界模型 NMSE 879/984（h=1）。

Walker2d / Ant 的跨种子汇总（mean ± std，ddof=1；每条件策略 10 回合 × 最多 1000 步，rollout 8 回合 × 10 起点）：

| 指标 | Walker2d（300k，3 seeds） | Ant（80k，5 seeds，floor=0.05） |
|---|---|---|
| 标称生存步数 / fall rate | 602.0 ± 164.6 / 0.57 ± 0.29 | 653.6 ± 152.3 / 0.50 ± 0.20 |
| 标称前进速度 / 回报 | 2.218 ± 0.173 / 2163.3 ± 721.9 | 0.565 ± 0.186 / 521.1 ± 99.5 |
| obs_noise_0.02 生存步数 | 759.0 ± 25.5 | 410.6 ± 104.2 |
| obs_noise_0.05 生存步数 | 748.9 ± 82.7 | 549.0 ± 79.6 |
| action_noise_0.2 生存步数 | 763.5 ± 74.5 | 571.7 ± 127.0 |
| action_delay_2 生存步数 | 173.1 ± 282.5 | 296.3 ± 128.0 |
| mass 0.9 / 1.1 生存步数 | 697.2 ± 207.4 / 680.4 ± 153.3 | 621.8 ± 66.2 / 705.7 ± 52.6 |
| 世界模型 h=20 标称 NMSE | 0.342 ± 0.098 | 0.655 ± 0.116 |
| 世界模型 h=20 obs_noise_0.02 NMSE | 0.358 ± 0.104 | **0.694 ± 0.116** |
| 世界模型 h=20 action_delay_2 NMSE | 0.913 ± 0.481 | 0.795 ± 0.123 |
| 世界模型 h=20 raw RMSE（标称 / obs0.02） | 1.586 ± 0.600 / 1.628 ± 0.584 | 0.660 ± 0.028 / 0.662 ± 0.027 |

补充：Walker2d 延迟 2 步种子方差仍极大（seed 0 499.3 步，seed 1/2 仅 10 步即跌倒）；Ant 5 种子把标称生存估计从 3 种子 757.8±38.0 调整为 **653.6±152.3**、观测噪声 0.02 从 212.9±30.1 调整为 **410.6±104.2**，说明种子数不足会造成明显偏差；Hopper 3 种子标称 532.5±418.8 也显示单种子 191.8 不具代表性。Ant 世界模型归一化消融：`state_std_floor=0.05` 使 obs_noise_0.02 h=20 NMSE 从 115.93±1.48 降到 **0.694±0.116**，raw RMSE 0.662 与标称 0.660 基本持平；状态噪声增广（0.02/0.05）仍是负结果（标称 h=1 NMSE 0.6157→0.8187/1.2006）。完整数据见 [locomotion_multiseed/report.html](showcase/locomotion_multiseed/report.html)、[ant_world_model/robust_normalization_report.html](showcase/ant_world_model/robust_normalization_report.html)、[locomotion_guide.md](locomotion_guide.md) 与各单环境 showcase。

### 6.7 VLA 运行遥测审计（v1.7.0，Goal，6 条件 × n=12 = 72 回合/模型）

`configs/vla_operational_audit.yaml` 在 Goal 任务 0/4/7 × 4 初始状态（n=12/条件）评测 clean / blur_r8 / action_delay_5 / language_override / compound_visual_action_strong / compound_sensor_language，三模型统一 `action_steps=10`、seed=1000。成功数/12 依次为：base 12/0/8/1/1/0（总体 30.6%）、Plus 12/9/8/3/6/0（52.8%）、pi0 10/7/6/7/2/4（50.0%）。遥测：策略 P95 延迟 156.2/208.4/211.4 ms，P50 1.22/1.22/1.64 ms（缓存动作块步），峰值显存 923/937/8617 MB；强视觉+动作复合扰动下相邻动作变化 L2 从 clean 的 0.099/0.107/0.106 升到 0.611/0.586/0.543；饱和率≥0.5 的回合为 0；高动作变化（>2×clean 均值）在失败回合中占 40.0%/58.8%/30.6%，成功回合中仅 9.1%/21.1%/5.6%。所有失败均为超时，无 early termination；共享 4090 延迟受竞争影响。完整数据见 [vla_operational_audit/report.html](showcase/vla_operational_audit/report.html) 与 `summary_by_model.csv` / `summary_by_condition.csv`。

### 6.8 世界模型深度集成不确定性与 h=1–100 长时域（v1.7.0）

`evaluate_rollouts` 让 5 个集成成员各自独立滚动，并记录 `ensemble_std_norm` / `ensemble_std_raw`；`scripts/evaluate_world_model_uncertainty.py` 在 Walker2d / Ant（floor=0.05）/ Hopper / Humanoid 上以 7 条件 × 8 episode × 10 起点、horizon=1/5/10/20/50/100 运行，偶数 episode 校准残差方差、奇数 episode 留出评估各向同性高斯 NLL 与卡方覆盖率。标称 h=50/h=100 NMSE：Walker2d 0.737/9.406、Ant 0.442/0.652、Hopper 0.250/58.954、Humanoid 1.257/400.972；obs0.02 h=100：8.871 / 0.729 / 187.5 / 1.55×10⁶。标称条件下留出 episode 的 90% 卡方区间实际覆盖率仅 **0%–87.5%**；集成分歧与误差的 Spearman ρ 在 Walker2d 为 0.70–0.88、Hopper h=100 为 0.972，但 Ant 标称 h=100 为 −0.307。完整数据见 [world_model_uncertainty/report.html](showcase/world_model_uncertainty/report.html) 与 `long_horizon_summary.csv` / `calibration_summary.csv`。

### 6.9 策略权重级 LoRA 防御（v1.9.0，Goal，n=12/条件，试点）

`rlcb train-vla-lora` 冻结 SmolVLA，在 action expert 最后 4 层与动作投影层训练 LoRA（33 个模块；rank 8 为 475,776 参数，rank 4 为 237,888 参数）。v1 在 Goal 0/4/7 上单视图训练（85% corrupt/15% clean、验证帧参与训练，rank 8、200 步、lr 2e-4），验证扰动 MSE 从 0.147955→0.026179（base）/0.048204→0.031304（Plus），但 clean MSE 升到 0.004135/0.007210，闭环 base clean 12/12→6/12、delay 8→3、自适应梯度 5→0，12 组配对 Holm 后 0/12 显著。v2 改为 Goal 1/2/3/5/6/8/9 训练、0/4/7 留出，156 训练帧 + 12 验证帧，clean/corrupt 双视图（clean_weight=2、corrupt_weight=1），rank 4、160 步、lr 8e-5，并在 clean 阈值内选检查点：base 无非零可行检查点（best_step=0 恒等），Plus 选 step 40（扰动 MSE 0.102224→0.094920，clean 0.000268→0.001045），闭环 clean 12/12、blur 9→10、strong compound 6→7，6 组配对 0/6 显著。v3 增加 exact clean-budget penalty `500·max(0, clean MSE−limit)` 与梯度裁剪 1.0，每 10 步验证、100 步、lr 5e-5：base 选 step 80（0.144442→0.138460，clean 0.000059→0.000217），Plus 选 step 90（0.102224→0.098250，clean 0.000268→0.000853）；闭环两模型 clean 均保持 12/12，Plus blur 9→10、delay 8→9，base 自适应梯度 5→6，其余持平，12 组配对 0/12 显著。上述闭环变化均为 +1 回合点估计，不能视为可靠净收益。完整数据见 [vla_lora_policy_defense/report.html](showcase/vla_lora_policy_defense/report.html)、`paired_summary.csv` 与 `training_summary.csv`。

### 6.10 全 10 任务 Goal LoRA 确认、3 种子与 v4 消融（v1.10.0）

把 v3 LoRA 扩到 Goal 任务 0–9 × 4 初始状态（40 个匹配聚类，n=40/条件；seed=1000）：clean/blur_r8/delay_5 的无 LoRA baseline 复用 v1.8 完整 10 任务协议 episodes 0–3，strong compound / sensor+language 基线为新跑的 10 任务对照（`configs/vla_lora_baseline_extra.yaml`），自适应 24px 梯度补丁在 10 任务上对 baseline 与 LoRA 各自重新优化。结果（baseline→LoRA，/40）：base clean 36→35、blur 0→0、delay 20→18、strong 1→1、sensor 0→0、梯度 11→15；Plus clean 37→37、blur 16→16、delay 14→15、strong 6→6、sensor 0→0、梯度 18→19。12 组“模型×条件”配对的单元级 Holm 与 10 任务精确任务级符号翻转（1024 模式）Holm 均为 **0/12 显著**；base 梯度 +10 pts 的单元 p=0.3083、任务 p=0.4375，且主要来自已见任务（held-out −8.3、seen +17.9）。strong/sensor 的 n=40 动作变化 L2 基本持平（base strong 0.593→0.600、Plus 0.631→0.629）；LoRA 运行策略 P95 约 172–195 ms、baseline 约 148–155 ms（共享 4090，非纯推理基准），clean/blur/delay 旧 baseline 无遥测字段。3 个训练 seed 在原 3 任务 n=12 上复核：Plus blur 10/9/9、delay 9/8/8、strong 6/5/5；base clean 12/11/12、delay 8/7/6，说明 seed 0 的 +1 改善不可稳健复现。v4 双扰动最坏情况（`--corrupt-views 2 --corruption-aggregation max`）验证 MSE base 0.1444→0.1369、Plus 0.1022→0.0980，3 任务闭环 Plus blur 9→10、梯度 10→11、base 梯度 5→6、delay 8→7，12 组 Holm 后均不显著。完整数据见 [vla_lora_tasks10/report.html](showcase/vla_lora_tasks10/report.html) 与 [vla_lora_policy_defense/report.html](showcase/vla_lora_policy_defense/report.html)。

### 6.11 端到端 PGD 对抗式 LoRA v5 与全图 l_inf 评估（v1.11.0）

`train-vla-lora` 新增 `--adversarial-steps/--adversarial-epsilon/--adversarial-lr/--adversarial-weight`：每步在 clean 图像上以随机起点执行 2 步全图 l_inf sign-PGD（ε=8/255、步长 2/255），通过冻结 SmolVLA 动作块最大化动作 MSE，并将对抗视图与 clean/随机扰动视图联合训练。v5 base 在 clean 阈值内选到 step 0 恒等适配；Plus 选 step 20，验证扰动 MSE 0.102224→0.101831（−0.4%）、clean 0.000268→0.000647。Goal 0/4/7 n=12 闭环：Plus clean 12/12、blur 10/12、delay 8/12、strong 5/12（baseline 6）、sensor 0/12、自适应梯度补丁 7/12（baseline 10），6 组配对 Holm 均为 1.0。新增 `gradient_linf` 评估（`configs/vla_lora_pgd_linf.yaml`，逐相机 int8 delta ≤8 像素，在每帧叠加）：base baseline 10/12；Plus baseline 9/12、v3 9/12、v5 9/12，配对差 0.0 pts、p=1.0。完整结果见 [vla_lora_policy_defense/report.html](showcase/vla_lora_policy_defense/report.html) 与 [pgd_linf_report.html](showcase/vla_lora_policy_defense/pgd_linf_report.html)。

## 7. 复现与产物索引

```bash
# 核心控制基线
rlcb demo --out runs/demo --seeds 5

# 世界模型策略对比
rlcb run --config configs/mujoco_pendulum_world_model.yaml --out runs/mujoco-world-model --overwrite

# VLA 评测（需 [vla] 与 CUDA）
rlcb vla-eval --config configs/vla_libero_full.yaml --out runs/vla-full --overwrite
rlcb vla-eval --config configs/vla_operational_audit.yaml --out runs/operational_audit_base --overwrite
python scripts/evaluate_world_model_uncertainty.py
python scripts/analyze_vla_operational.py
rlcb vla-eval --config configs/vla_adaptive_iterative.yaml --out runs/adaptive_iter_base --overwrite
rlcb train-vla-purifier --task-suite libero_goal --steps 1200 --out models/vla_purifier.pt --device cuda
rlcb vla-eval --config configs/vla_defense.yaml --model-path /path/to/smolvla_libero --out runs/defense_static --overwrite
rlcb train-vla-lora --model-path /path/to/smolvla_libero --task-ids 1,2,3,5,6,8,9 --frames-per-task 24 --steps 100 --rank 4 --alpha 8 --lr 5e-5 --clean-penalty-weight 500 --grad-clip-norm 1.0 --val-every 10 --out models/vla_lora_adapter.pt --device cuda
rlcb vla-eval --config configs/vla_lora_eval.yaml --model-path /path/to/smolvla_libero --lora-path models/vla_lora_adapter.pt --out runs/lora_eval --overwrite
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

- VLA 统一协议已覆盖四个 LIBERO 套件的完整 **10 个任务**（0–9）：Spatial/Goal 为 10 任务 × 8 初始状态（80 聚类，n=80/条件），Object/Long-10 为 10 任务 × 4 初始状态（40 聚类，n=40/条件）。单元级 **9/12**、任务层级精确检验 **4/12** 通过 Holm 校正；其余 8 组与全部 Long-10 组合未通过，仍需结合任务层级 CI 与效应量阅读。6 任务结果作为历史对照保留。
- 不同模型的训练数据、规模与本地推理配置不同；统一 `action_steps=10` 覆盖四套件 6 任务协议，v0.8–0.9 跨套件矩阵保留原生 10/50 动作分块，仅作历史探索；旧的 3 任务统一协议结果（24/12 聚类）保留作对照。
- 攻击：黑盒方法为无梯度动作偏移最大化（12/36/72 查询，24/32px 单一补丁）；白盒梯度方法为 24px sign-PGD，覆盖 SmolVLA base（9 候选）与 Plus（7 候选，受 empty_camera 显存限制），pi0（3B）未做梯度反传；防御感知梯度补丁经可微 v3 净化器后单种子 base/Plus 均 7/12；3 种子（1000/1001/1002）成功数/12：无防御梯度 base 4.33±1.15、Plus 9.00±1.00，防御感知梯度 base 6.33±0.58、Plus 6.67±0.58，仍远低于同防御 clean 11/12，n=12 配对未通过 Holm。复合扰动已做 mild/medium/strong 三档 + sensor/language 对照（Goal n=12/条件；strong vs mild 为 −41.7/−50.0/−41.7 pts，12 组 Holm 后均不显著），但无多补丁联合优化或迁移攻击。
- 防御：v1/v2/v3 输入净化器均已评估；v3 在验证动作 MSE 与固定/防御感知梯度补丁下优于 v1/v2，但相对同防御 clean 11/12 仍差 4 个回合，且全部 21 组防御配对无显著净收益（Holm 校正后均不显著，v3 组最小 p=0.518）。v1.9.0 新增策略权重级 LoRA 适配（v1–v4）；v1.10.0 在 Goal 全 10 任务 n=40/条件上复核，12 组配对的单元级和任务级 Holm 均为 0/12 显著，3 种子复核显示 3 任务 +1 改善不可稳定复现，v4 双扰动最坏情况训练也仅得到不显著的单回合点估计；v1.11.0 的 v5 端到端 PGD 对抗训练为阴性（base 退回恒等、Plus 梯度补丁 7/12 vs baseline 10，PGD-linf 下 Plus baseline/v3/v5 均 9/12）；尚未做更大预算对抗微调、多攻击联合训练、pi0 梯度反传或跨仿真器/真机验证。
- 运动世界模型覆盖 Walker2d（300k，3 种子）/ Ant（80k，5 种子，鲁棒归一化；另有 300k 与 40k 世界模型对照）/ Hopper（120k，3 种子）/ Humanoid（250k，单种子探索），均每条件策略 10 回合：Walker2d 延迟 2 步种子方差仍大（173.1±282.5）；Ant 5 种子标称 653.6±152.3、观测噪声 0.02 为 410.6±104.2（策略仍系统性降级），世界模型 h=20 obs0.02 NMSE 0.694±0.116（raw RMSE 0.662）；Hopper 3 种子标称 532.5±418.8（种子间差异巨大），延迟 2 步 72.3±56.1；Humanoid 250k 仅约 220 步且世界模型对质量摄动失效（NMSE 879/984）；状态噪声增广仍为负结果，尚无 locomotion 模型内策略或 MPC。倒立摆 CEM/MPC 标称 4/5，但控制能耗远高于 LQR、延迟 2 步仍 0/5。
- 世界模型长时域与不确定性（v1.7.0）：h=100 时 Walker2d/Hopper/Humanoid 误差显著增大，留出 90% 集成预测区间实际覆盖率仅 0%–87.5%，集成分歧在部分环境与误差排序相关但在 Ant 标称 h=100 为 −0.307；因此不确定性暂不能作为规划安全约束，需异方差概率世界模型与更好校准。
- VLA 运行遥测仅覆盖 Goal 6 条件 × n=12/模型的 216 回合审计，共享 4090 延迟受竞争影响；仍缺任务进度、轨迹偏差、约束违反、时域显存/算力与语义失败模式分类。工程上已有 CI 构建验证的 CPU Docker 镜像（GHCR），但仍未上传 PyPI、无 GPU VLA Docker 镜像、无外部真实用户/PR/红队审计或跨仿真器/真机验证。
- 基线用于可复现对比与回归测试；论文引用时需按实际实验协议、样本量和版本号报告。
