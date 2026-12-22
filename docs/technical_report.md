# RL-ControlBench 技术报告（v1.11.0）

**可复现的强化学习、经典控制、世界模型与具身 VLA 鲁棒性评测平台**

日期：2026-12-21 · 在线主页：https://3508723556.github.io/RL-ControlBench/ · 代码：https://github.com/3508723556/RL-ControlBench

## 摘要

RL-ControlBench 是一个面向控制科学与工程、强化学习与具身智能研究的开源鲁棒性评测平台。它把低维经典控制对象、MuJoCo 倒立摆与 Hopper / Walker2d / Ant / Humanoid 运动环境、学习动力学世界模型和 LIBERO 仿真中的视觉-语言-动作（VLA）策略放进同一套“配置—扰动注入—指标—批量实验—统计—报告”流程。平台强调三件事：**可复现**（配置、随机种子、manifest、逐回合 CSV）、**可审计**（评分卡、Wilson 区间、聚类 bootstrap、符号翻转置换检验与 Holm 校正）以及**可比较**（统一动作分块、跨模型/跨套件/跨任务分析）。v1.2.0 将 VLA 确认性样本从 12 扩到 **24 个聚类单元**（Spatial/Goal，n=24/条件），新增迭代式黑盒自适应补丁、CNN 图像净化/中值滤波/动作 EMA 防御基线，并把运动世界模型从 Hopper 扩展到 Walker2d 与 Ant；v1.3.0 把统一协议补齐到 **Object/Long-10（n=12/条件）**，将自适应补丁缩放到 72 查询与 32px 补丁、防御升级为在评估同分布扰动上训练的 `resunet_v2` 净化器，并把倒立摆 CEM/MPC 调参到标称 4/5 成功；v1.4.0 进一步把四套件统一协议扩展到 **各 6 个任务**（Spatial/Goal 48 聚类、Object/Long-10 24 聚类），新增**白盒梯度补丁攻击**（反传到图像输入）与**策略级防御训练**（用冻结 VLA 动作损失训练净化器），并给 Walker2d（300k）与 Ant（80k）补到 3 个随机种子；v1.5.0 进一步加入**任务层级 bootstrap 与精确任务级符号翻转检验**（6 任务下 0/12 通过 Holm）、**防御感知白盒梯度补丁**（补丁经可微 v3 净化器再反传）、Ant 世界模型 **`state_std_floor=0.05` 常量特征归一化修复**（观测噪声 h=20 NMSE 115.9→0.73），并把 Walker2d/Ant 每条件策略评测提高到 10 回合；v1.6.0 新增任务随机截距 Logistic 混合模型、连续/运行指标与官方 LeRobot/LIBERO clean 流程对齐（35/36 逐回合一致），补充防御感知梯度/复合扰动多种子与强度对照，并把 Ant 扩到 5 种子、Hopper 补到 3 种子；v1.7.0 增加 5 成员深度集成不确定性与 h=1–100 长时域校准审计（标称 h=100 NMSE 0.65–400.97，留出 90% 区间覆盖率仅 0%–87.5%）、VLA 动作平滑度/饱和率/分位延迟/峰值显存遥测（216 回合运行审计）以及 CI 构建验证的 CPU Docker 镜像与 GHCR 发布流程；v1.8.0 把 VLA 统一协议扩展到四套件完整 10 个任务（3600 回合），单元级 9/12、任务级精确检验 4/12 Holm 显著；v1.9.0 新增**策略权重级 LoRA 适配**（`train-vla-lora` / `--lora-path`）并完成 v1–v3 三轮 Goal n=12 试点：v1 无 clean 约束时出现 clean 崩溃，v2/v3 用留出任务、clean/corrupt 双视图、留出验证与 clean 预算惩罚把两模型 clean 保持到 12/12，但闭环仅得到 +1 回合量级、Holm 不显著的点估计；v1.10.0 把 v3 LoRA 扩到 Goal 全 10 任务 × 4 初始状态（n=40/条件）并补齐 seed 1/2 与 v4 双扰动最坏情况消融：全 10 任务 12 组配对的单元级和任务级 Holm 均为 **0/12 显著**，3 任务 +1 改善在 seed 1/2 上回落，v4 局部验证 MSE 略降但闭环仍不显著；v1.11.0 新增**端到端两步全图 l_inf PGD 对抗式 LoRA（v5）**与匹配的 `gradient_linf` 评估，结果为阴性：v5 base 选择 step 0 恒等适配，Plus 闭环无净收益（梯度补丁 7/12 vs baseline 10/12），PGD-linf 下 Plus baseline/v3/v5 均为 9/12。本文总结平台设计、评测协议、截至 v1.11.0 的实测结果与局限。

## 1. 问题与定位

一个控制策略或 VLA 策略在标称条件下表现良好，不代表它在延迟、噪声、参数摄动、传感器退化或语言冲突下仍然可靠。已有工作分别覆盖控制基准、LIBERO 任务评测和 VLA 模型发布，但研究者仍需要自己拼接环境、扰动、统计与报告脚本。RL-ControlBench 的贡献是工程化评测基础设施与可复现基线：

- 统一的策略接口与扰动封装，覆盖 PID/LQR/CEM/SB3 与 LeRobot VLA 检查点；
- 面向安全/可靠性的扰动集合：动作延迟/噪声、观测噪声、参数摄动、图像模糊/遮挡/黑屏/平移/旋转/亮度、语言劫持/无关指令、复合扰动、防御感知的迭代黑盒自适应视觉补丁；
- 防御基线：训练式 CNN 图像净化（`cnn_purify`）、3×3 中值/盒式滤波与动作 EMA 平滑；
- 统计与可视化：逐条件/逐任务成功率、Wilson 区间、鲁棒性评分卡、匹配种子配对检验（聚类 bootstrap + 置换检验 + Holm 校正）、功效/样本量说明；
- 论文级图与 PDF/Excel/LaTeX/HTML 报告，以及静态展示页和排行榜。

它不是新的控制算法或 VLA 模型，而是让不同模型在相同协议下可复现比较、并诚实暴露局限的评测平台。

## 2. 架构与实现

- **控制层**：`envs/` 提供双积分器、弹簧阻尼器、非线性倒立摆与 MuJoCo 倒立摆适配器；`controllers/` 提供 PID、任意维 LQR、CEM 训练的小型 tanh 策略与 Stable-Baselines3 适配器；`robustness/` 负责延迟、噪声、参数与扰动注入。
- **VLA 层**：`embodied/vla_eval.py` 通过 LeRobot 策略工厂加载本地检查点（SmolVLA base / HuggingFaceVLA / LIBERO-Plus 微调 Plus，以及 pi0 微调），自动将图像转为 `[0,1]` 浮点、重映射相机键、裁剪动作到动作空间，并在每回合重置策略与随机种子。支持 `--task-ids`、`--episodes`、`--episode-start`（增量扩样）、`--task-suite`、`--max-steps`、`--action-steps` 覆盖配置、分片合并（`vla-merge`）和跨模型对比（`vla-compare`）。
- **攻击与防御**：`VLACondition` 支持 `adaptive_patch_method`（`blackbox` / `gradient` / `gradient_linf`）、`image_defense`（`none`/`median3`/`boxblur1`/`cnn_purify`）、`defense_model_path` 与 `action_ema`；同一配置可加载多个净化器检查点。黑盒方法为粗搜索 + 局部变异（12/36/72 查询、24/32px）；白盒梯度方法通过冻结 VLA 的可微 `_get_action_chunk` 把梯度反传到 128×128 图像输入，对 24×24 RGB 补丁做 sign-PGD（9/7 候选位置并行）；v1.5.0 还支持防御感知梯度攻击（`vla_gradient_defense.py`：补丁经带直通 uint8 量化的可微净化器后再反传到冻结策略）。`vla_hierarchy.py` 实现先任务后初始状态的两阶段 bootstrap 与精确任务级符号翻转检验。启用防御时，自适应补丁在“先叠加补丁、再过防御”的管线上优化动作偏移（防御感知）。`embodied/vla_defense.py` 实现两种净化器（`residual_conv3_v1` 3 层残差卷积与 `resunet_v2` 两级残差 U-Net）、`TorchPurifier`、`ActionSmoother`、`corrupt_image_eval_matched`、`collect_libero_frames`（agent / both 双相机）与 `train_purifier_from_frames`（`generic` / `eval_matched`），对应 CLI `rlcb train-vla-purifier`；`embodied/vla_policy_defense.py` 实现策略级防御训练（冻结策略梯度下的动作块 MSE，`rlcb train-vla-defense`），模型文件 `models/vla_purifier.pt`（v1）、`models/vla_purifier_v2.pt`（v2）与 `models/vla_purifier_policy.pt`（v3）。`embodied/vla_lora_defense.py` 实现策略权重级 LoRA 适配（`rlcb train-vla-lora`），支持 clean/corrupt 双视图、clean 预算惩罚、梯度裁剪、`--corrupt-views` / `--corruption-aggregation {mean,max}` 多扰动最坏情况训练与 `--adversarial-steps` 端到端全图 l_inf PGD 对抗训练；`vla_eval.py` 的 `lora_path` / `--lora-path` 与 `gradient_linf` 评估负责闭环加载和全图扰动评估，模型文件 `models/vla_lora_smolvla_{base,plus}{,_v2,_v3,_v4,_v5}.pt` 及 `_v3_seed{1,2}.pt`；全 10 任务 Goal baseline 补配置 `configs/vla_lora_baseline_extra.yaml`，PGD-linf 配置 `configs/vla_lora_pgd_linf.yaml`。
- **评分卡与统计**：`embodied/vla_scorecard.py` 汇总标称成功率、平均扰动成功率、最差条件、性能下降、保持率和最差任务；`embodied/vla_stats.py` 严格匹配任务/回合/种子/条件键，执行聚类 bootstrap 与符号翻转置换检验，并提供 `adjust_pvalues_holm` 做 family 内多重比较校正。
- **世界模型层**：`embodied/world_model.py` 训练 5 模型 MLP 动力学集成，支持多步 rollout 误差、可微模型内策略优化（`WorldModelPolicy`）与重新调参的 CEM/MPC 规划器（`WorldModelMPCPolicy`，标称收敛 4/5），以及训练期输入噪声/状态噪声增广（`--input-noise-std`、`--state-noise-std`）；`embodied/locomotion_world_model.py` 泛化为 `Hopper-v5`、`Walker2d-v5`、`Ant-v5` 与 `Humanoid-v5`，提供 mass 摄动封装、SAC 行为策略、动力学集成、rollout 误差与 survival/fall-rate/velocity/return/energy 指标。
- **报告与发布**：`reporting/` 生成 PDF/Excel/LaTeX/HTML；`plotting/` 生成论文级 PNG/PDF 与 Plotly 页面；`web/` 提供 FastAPI 仪表盘；CLI 提供 `rlcb demo/run/vla-*/train-*/eval-*/init-config` 等命令。

## 3. 评测协议与统计方法

- **公共随机数**：同一 `(env, condition, seed)` 下不同策略共享参数摄动、观测/动作噪声与扰动序列；VLA 每回合种子为 `seed + task_id * 100000 + episode`。
- **VLA 条件**：`clean`、`blur_r8`、`occlusion_50pct`、`both_cameras_blackout`、`action_delay_5`、`action_noise`、`language_override`、`irrelevant_instruction`；复合条件叠加视觉+动作或传感器+语言扰动；自适应补丁在每个初始状态上用黑盒查询选使首个动作偏移 L2 最大的方形补丁，预算 > 12 时在粗搜索最优补丁上做局部变异迭代（`configs/vla_adaptive_iterative.yaml`、`configs/vla_attack_scaling.yaml` 覆盖 12/36/72 查询与 24/32px 尺寸）；防御条件在同一管线上先过防御再查询/执行（`configs/vla_defense.yaml`、`configs/vla_defense_v2.yaml`）。
- **评分卡**：`mean_perturbed_success` 为非 clean 条件成功率的等权平均；`performance_drop = nominal − mean_perturbed`；`robustness_retention = mean_perturbed / nominal`（标称成功率为 0 时无定义）；同时保留每条件 Wilson 区间。
- **配对检验**：以 `(task_suite, task_id, episode, seed)` 为聚类单元；2000 次 percentile cluster bootstrap 给出配对差 95% CI；同层级双侧符号翻转置换检验给出 p 值；多组比较使用 Holm-Bonferroni 校正。
- **统计功效**：`docs/statistical_power.md` 给出最小可达 p（k 个聚类为 `2/2^k`）及近似功效模拟。在保守独立回合假设下，6 个聚类几乎无法检出 25 个百分点内差异，12 个聚类对 20–25 个百分点差异有中等功效，24 个聚类对 15/20/25 个百分点差异的功效约为 57%/80%/95%，48 个聚类才足以稳定检出 10 个百分点差异。

## 4. 实测结果摘要

### 4.1 低维控制基准（840 回合）

3 个对象 × PID/LQR × 28 工况 × 5 种子，纯 CPU 可复现。标称工况全部成功；50–100 ms 动作延迟即可使默认整定失效（例如双积分器 PID/LQR 1 步延迟 100%，2 步延迟 0%）。完整见 `docs/showcase/control_demo/`。

### 4.2 世界模型：MuJoCo 倒立摆与 Hopper / Walker2d / Ant / Humanoid

- **倒立摆**：5 模型动力学集成（7680 条转移，val_loss 0.00139）；`WorldModelPolicy` 在学到的动力学模型内用 32 步可微 rollout 训练，标称 5/5 成功（RMSE 0.045、能耗 96.2），1 步延迟与质量 0.9–1.1 倍均 100%，但观测/动作噪声下不如 LQR。CEM/MPC 在 v1.3.0 重新调参（位置权重 30、horizon 18、samples 1024、iterations 5、action_std 0.25、uncertainty 0、terminal_scale 3.0）后，正式 13 工况对比标称成功 **4/5**、跌倒 0、RMSE 0.043；延迟 0 步、动作噪声 0.02、质量 0.9 倍均 5/5，延迟 1 步 3/5，观测噪声 0.05 为 1/5，但延迟 2 步仍 0/5 且控制能耗远高于 LQR（见 `docs/showcase/mujoco_world_model_mpc/`）。
- **Hopper**：SAC 策略（120k 步）；12,000 条转移训练 5 模型集成（val_loss 0.00139867）。世界模型标称 NMSE 从 h=1 的 0.0015 增至 h=20 的 0.1222；2 步动作延迟下 h=20 达 1.4052。策略平均生存步数由标称 191.8 降至延迟 2 步的 151.2，平均回报由 544.1 降至 431.4。
- **Walker2d / Ant**：v1.3.0 将 Walker2d 升级到 300k 步 SAC，Ant 保留 80k 为正式基线并增加 300k 权衡对照；v1.4.0 为 Walker2d 300k 与 Ant 80k 各补到 3 个训练种子，并做世界模型状态噪声增广消融；v1.6.0 将 Ant 扩到 5 种子、Hopper 补到 3 种子。多种子完整结果、种子方差与噪声增广负结果见 4.7 与 `docs/showcase/locomotion_multiseed/`；早期单种子报告保留在 `docs/showcase/walker2d_world_model/` 与 `ant_world_model/`。
- **深度集成不确定性与 h=1–100 长时域（v1.7.0）**：`evaluate_rollouts` 改为 5 个集成成员各自独立滚动，记录 `ensemble_std_norm` / `ensemble_std_raw`；`scripts/evaluate_world_model_uncertainty.py` 在 4 个运动环境的 7 个条件、8 episode × 10 起点上评测 horizon=1/5/10/20/50/100，并在偶数 episode 校准残差方差、奇数 episode 留出评估各向同性高斯 NLL 与卡方覆盖率。标称 h=100 NMSE 为 Walker2d 9.41、Ant 0.65、Hopper 58.95、Humanoid 400.97；obs0.02 h=100 为 8.87 / 0.73 / 187.5 / 1.55×10⁶。留出 90% 卡方区间实际覆盖率仅 0%–87.5%，明显欠覆盖跨轨迹难度差异；集成分歧与误差的 Spearman ρ 在 Walker2d 为 0.70–0.88、Hopper h=100 为 0.972，而 Ant 标称 h=100 为 −0.307。结论：成员方差对部分环境/时域有排序价值，但不足以直接构成可靠规划风险或安全区间；完整结果见 `docs/showcase/world_model_uncertainty/report.html`。

### 4.3 VLA 全量 Spatial（SmolVLA，210 回合）

LIBERO Spatial 全部 10 任务 × 3 初始状态 × 7 条件：clean 24/30（80.0%）；blur/双相机黑屏/无关指令均 0/30；50% 遮挡 1/30；5 步延迟 4/30；语言劫持 14/30。逐任务差异显著（clean 下任务 2/3/4/6/7 为 3/3，任务 9 为 1/3）。

### 4.4 统一动作分块 + 四套件 6 任务（Spatial/Goal 48 聚类；Object/Long-10 24 聚类，v1.4.0）

三个模型统一 `action_steps=10`；在任务 0/4/7 基础上新增任务 1/5/8：Spatial/Goal 取 6 任务 × 8 个初始状态 × 5 条件 = 240 回合/模型/套件（每条件 n=48，48 个聚类）；Object/Long-10 取 6 任务 × 4 个初始状态 × 5 条件 = 120 回合/模型/套件（每条件 n=24，24 个聚类）。评分卡（clean / 平均扰动 / 保持率）：

| 模型 | Spatial | Goal | Object | Long-10 |
|---|---|---|---|---|
| SmolVLA base | 85.4% / 15.1% / 0.177 | 100.0% / 14.6% / 0.146 | 95.8% / 18.8% / 0.196 | 58.3% / 9.4% / 0.161 |
| SmolVLA-Plus | 95.8% / 21.4% / 0.223 | 100.0% / 29.7% / 0.297 | 95.8% / 25.0% / 0.261 | 75.0% / 18.8% / 0.250 |
| pi0 微调 | 66.7% / 45.3% / 0.680 | 93.8% / 55.2% / 0.589 | 91.7% / 64.6% / 0.705 | 33.3% / 27.1% / 0.813 |

12 组整体配对检验（4 套件 × 3 对，Holm 校正 family=12）：

| 套件 | 配对（A − B） | 聚类数 | 配对差 | 95% CI | 原始 p | Holm p |
|---|---|---:|---:|---|---:|---:|
| Spatial | base − Plus | 48 | -7.1 pts | [-12.1, -1.7] | 0.0145 | 0.075 |
| Spatial | base − pi0 | 48 | -20.4 pts | [-28.3, -12.1] | 0.0005 | **0.006** |
| Spatial | Plus − pi0 | 48 | -13.3 pts | [-22.5, -4.2] | 0.0125 | 0.075 |
| Goal | base − Plus | 48 | -12.1 pts | [-16.7, -6.7] | 0.0005 | **0.006** |
| Goal | base − pi0 | 48 | -31.3 pts | [-36.7, -25.8] | 0.0005 | **0.006** |
| Goal | Plus − pi0 | 48 | -19.2 pts | [-27.5, -10.8] | 0.0005 | **0.006** |
| Object | base − Plus | 24 | -5.0 pts | [-11.7, +1.7] | 0.240 | 0.721 |
| Object | base − pi0 | 24 | -35.8 pts | [-45.8, -25.0] | 0.0005 | **0.006** |
| Object | Plus − pi0 | 24 | -30.8 pts | [-42.5, -18.3] | 0.001 | **0.007** |
| Long-10 | base − Plus | 24 | -10.8 pts | [-18.3, -3.3] | 0.018 | 0.075 |
| Long-10 | base − pi0 | 24 | -9.2 pts | [-25.8, +7.5] | 0.326 | 0.721 |
| Long-10 | Plus − pi0 | 24 | +1.7 pts | [-12.5, +15.8] | 0.918 | 0.918 |

要点：

- 扩到 6 任务后，12 组中有 **6 组通过 Holm 校正**：Spatial base vs pi0（−20.4 pts）、Goal 全部 3 对（base 弱于 Plus −12.1、弱于 pi0 −31.3；Plus 弱于 pi0 −19.2）、Object 上 pi0 强于 base（−35.8）与 Plus（−30.8）。
- 任务覆盖直接影响结论：Goal 的 Plus vs pi0 在 3 任务 24 聚类时为 −2.5 pts（不显著），扩到 6 任务 48 聚类后为 −19.2 pts（Holm 0.006）。Spatial base vs Plus（−7.1）、Spatial Plus vs pi0（−13.3）、Long-10 base vs Plus（−10.8）原始 p 约 0.012–0.018，Holm 校正后 0.075 为边界证据。
- 模型画像更清楚：pi0 视觉扰动保持率最高（Spatial 0.680、Object 0.705、Long-10 0.813）但延迟/长时域弱（Spatial 标称 66.7%、Long-10 33.3%）；Plus 在 Spatial/Long-10 标称最好（95.8%/75.0%）；base 在四个套件均弱于 pi0（Spatial/Goal/Object 显著）。
- 每套件仍只有 6 个任务（非全部 10 个任务）。此前 3 任务结果（Spatial/Goal n=24、Object/Long-10 n=12）保留在 `docs/showcase/vla_unified24/` 与 `vla_unified12_other/`；6 任务完整结果见 `docs/showcase/vla_unified_tasks6/`。

### 4.4a 完整 10 任务统一协议（v1.8.0）

v1.8.0 在原有 6 任务（0/1/4/5/7/8）基础上新增任务 2/3/6/9，覆盖四套件全部 10 个任务（0–9）× 5 条件 × 三模型，统一 `action_steps=10`、seed=1000。Spatial/Goal 每套件 10 任务 × 8 初始状态 = **80 聚类、n=80/条件**（400 回合/模型/套件）；Object/Long-10 10 任务 × 4 初始状态 = **40 聚类、n=40/条件**（200 回合/模型/套件）；每模型 1200 回合，三模型共 **3600 回合**。

评分卡（clean / 平均扰动 / 保持率）：

| 模型 | Spatial | Goal | Object | Long-10 |
|---|---|---|---|---|
| SmolVLA base | 90.0% / 16.6% / 0.184 | 90.0% / 10.9% / 0.122 | 87.5% / 17.5% / 0.200 | 70.0% / 12.5% / 0.179 |
| SmolVLA-Plus | 97.5% / 25.6% / 0.263 | 96.3% / 21.3% / 0.221 | 97.5% / 25.6% / 0.263 | 77.5% / 18.8% / 0.242 |
| pi0 微调 | 67.5% / 46.3% / 0.685 | 86.3% / 57.5% / 0.667 | 87.5% / 63.1% / 0.721 | 42.5% / 35.6% / 0.838 |

单元级 12 组配对中 **9/12 通过 Holm**：Spatial 三组均显著（base−Plus −8.8 pts，Holm 0.006；base−pi0 −19.3，0.006；Plus−pi0 −10.5，0.022）；Goal 三组均显著（−9.5 / −36.5 / −27.0，均 Holm 0.006）；Object 三组均显著（−8.5 / −36.5 / −28.0，Holm 0.032 / 0.006 / 0.006）；Long-10 三组均不显著（base−pi0 −13.0，Holm 0.129 为最接近）。

任务层级精确检验现覆盖 10 个任务（2¹⁰=1024 种符号模式，最小双侧 p=2/1024=0.001953 < 0.00417），首次得到 **4/12 组任务级 Holm 显著**：Spatial base−pi0 −19.3 pts（任务级 p=0.0039，Holm 0.039）、Goal base−pi0 −36.5（0.0020，0.023）、Object base−pi0 −36.5（0.0020，0.023）、Object Plus−pi0 −28.0（0.0039，0.039）。Goal base−Plus（p=0.039，Holm 0.125）、Goal Plus−pi0（p=0.016，Holm 0.109）、Spatial base−Plus（0.0098，0.078）等 8 组仍未过校正。结论：pi0 在 Spatial/Goal/Object 的总体扰动鲁棒性优于 base 具有跨任务证据；其余比较应结合效应量和任务层级 CI 谨慎解释。

10 任务随机截距混合模型的任务 SD 为 Spatial 0.508 [0.326, 0.790]、Goal 0.454 [0.291, 0.708]、Object 0.333 [0.212, 0.523]、Long-10 0.673 [0.435, 1.041]；相对 base 的跨条件平均 OR：Goal pi0 5.54 [4.48, 6.85]、Plus 1.53 [1.23, 1.91]；Spatial pi0 2.59 [2.09, 3.22]；Object pi0 4.46 [3.31, 5.99]；Long-10 pi0 1.71 [1.27, 2.30]。与 6 任务版本（Goal pi0 OR 3.73）相比，OR 明显增大，说明 6 任务估计对任务抽样较敏感。连续指标方面，全条件超时率（base/Plus/pi0）：Spatial 68.8/60.0/49.5%，Goal 73.3/63.8/36.8%，Object 68.5/60.0/32.0%，Long-10 76.0/69.5/63.0%；平均成功步数与 wall time 见 `docs/showcase/vla_unified_tasks10/extended/`。完整结果见 `docs/showcase/vla_unified_tasks10/`。

### 4.4b 任务层级敏感性分析（v1.5.0）

为区分“对已测任务集的单元级差异”与“对未知新任务的外推”，v1.5.0 对 12 组配对做两阶段任务层级分析：先按 6 个任务有放回重采样，再在抽中任务内重采样 `(episode, seed)` 单元；同时对 6 个任务均值差做精确任务级符号翻转检验（全部 2⁶=64 种符号模式），并在 12 组 family 内做 Holm 校正。

- **任务级 Holm 显著为 0/12**：例如 Goal base vs pi0 的单元级结果为 −31.3 pts（Holm 0.006），但任务级精确 p=0.03125，Holm 0.375；Goal Plus vs pi0 任务级 p=0.1875，Holm 0.875。
- 单模型总体成功率的任务层级 CI 明显更宽：Goal Plus 43.8%，单元级 95% CI [39.2%, 48.8%] vs 任务层级 [32.1%, 55.4%]；pi0 62.9%，[57.5%, 67.9%] vs [51.7%, 73.8%]。
- 功效模拟表明：6 个任务时精确双侧最小 p=0.03125，小于 12 组 Holm 首门槛 0.00417；至少需要 10 个任务才可能在 12 组校正下达到显著。因此 6 任务结果应表述为“当前任务样本上的较强单元级证据”，而非“跨任务普遍显著”。结果见 `docs/showcase/vla_unified_tasks6/hierarchical/report.html` 与 `docs/statistical_power.md` 3.3–3.4 节。

**参数化与连续指标补充（v1.6.0）**：

- `scripts/analyze_vla_mixed_effects.py` 每个套件拟合 `success ~ model + condition + (1 | task_id)` 的 Bernoulli-logit 混合模型（statsmodels `BinomialBayesMixedGLM`，参考为 base 与 clean）。任务随机截距 SD 为 Spatial 0.368、Goal 0.320、Object 0.323、Long-10 0.734；跨条件平均 OR（相对 base）为：Goal Plus 1.60 [1.23, 2.09]、pi0 3.73 [2.86, 4.87]；Object pi0 3.69 [2.56, 5.34]、Plus 1.06 [0.74, 1.53]；Spatial pi0 2.40 [1.84, 3.13]、Plus 1.31 [1.00, 1.73]；Long-10 Plus 1.41 [0.96, 2.07]、pi0 1.30 [0.88, 1.92]。6 个任务下随机效应方差不确定性大，该模型是精确任务级检验的参数化补充，不替代 0/12 Holm 的结论。
- `scripts/analyze_vla_continuous.py` 输出 `docs/showcase/vla_unified_tasks6/extended/continuous_*.csv`：Goal 超时率 base 68.3%、Plus 56.3%、pi0 37.1%，平均成功步数 113.3/109.9/105.1；Long-10 超时率 80.8%/70.0%/71.7%，平均成功步数 242.4/275.6/273.0；平均回合 wall time 8.6–19.3 秒；`max_abs_action` 几乎全部饱和到 1.0，区分度低。仍缺轨迹偏差、任务进度与约束违反遥测。v1.6.0 起新运行的 `vla_episodes.csv` 额外记录 `preprocess_time_s`、`policy_forward_time_s` 与 `policy_step_ms_mean`（纯策略前向延迟），但已提交的 6 任务实验在加入该遥测前已完成，因此旧 CSV 中这些列为空。

**官方 LeRobot/LIBERO 流程对齐（v1.6.0，Goal clean n=12）**：使用官方 `lerobot-eval`（LIBERO Goal 任务 0/4/7 × 4 初始状态，`n_action_steps=10`，seed=1000；SmolVLA 检查点用 `rename_map` 将 image/image2 映射到 camera1/camera2，pi0 无需映射）重跑 clean 条件。官方与本平台成功数：SmolVLA base 12/12 vs 12/12、SmolVLA-Plus 12/12 vs 12/12、pi0 11/12 vs 10/12；36 个逐回合结果中 35/36 一致（pi0 仅任务 4 episode 2 本平台失败/官方成功）。官方流程只覆盖 clean 条件，鲁棒性扰动仍为本平台扩展协议；配置与报告见 `docs/showcase/vla_official_alignment/`。

### 4.5 迭代式黑盒自适应补丁（Goal，n=6/条件）

`configs/vla_adaptive_iterative.yaml`：12 次查询为 5 位置 × 颜色粗搜索；36 次查询在最优粗搜索补丁上再做 24 次局部变异（位置 ±12px、颜色 ±80），目标为首个动作偏移 L2：

| 模型 | 12q 动作偏移 L2 | 36q 动作偏移 L2 | 12q 成功 | 36q 成功 | 配对差（12q−36q） | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| SmolVLA base | 0.165 | 0.274 | 6/6 | 5/6 | +16.7 pts | 1.000 |
| SmolVLA-Plus | 0.127 | 0.227 | 6/6 | 6/6 | 0.0 pts | 1.000 |
| pi0 微调 | 0.0108 | 0.0140 | 5/6 | 5/6 | 0.0 pts | 1.000 |

迭代预算把 base/Plus 的动作级偏移提高约 65–80%，但在 n=6 的聚类样本下未转化为成功率显著下降；pi0 对补丁的首动作响应比两个 SmolVLA 小一个量级。在 v1.2.0 的 n=12 防御实验中，36 查询补丁使 Plus 由 12/12 降至 8/12（原始 p=0.125，Holm p=0.875），提示更强预算确实可能影响任务成功率，但需要更大样本确认。报告见 `docs/showcase/vla_adaptive_iterative/` 与 `docs/showcase/vla_defense/`。

### 4.6 攻击缩放与防御（Goal，n=12/条件，v1.2.0 + v1.3.0）

协议：任务 0/4/7 × 4 个初始状态（episode 0–3，n=12，12 个聚类），三个模型统一 `action_steps=10`。两类防御：**v1** 为 3 层残差 CNN 净化器（`residual_conv3_v1`，216 帧 agentview 画面 + 通用合成扰动训练 1200 步，验证 MSE 0.0351→0.0194），以及 median3 + 动作 EMA（0.5）；**v2** 为带跳跃连接的残差 U-Net（`resunet_v2`，宽度 24，960 帧双相机画面、`eval_matched` 合成扰动——约 32% 评估同款复合扰动、35% 评估同款 blur+24px 补丁、25% 通用扰动、8% 干净样本——训练 1800 步，验证 MSE 0.0283→0.0137）。自适应补丁为防御感知攻击（先叠加补丁、再过防御）；v1.3.0 另测 72 查询预算与 32px 补丁尺寸（无防御）。`clean` 参考来自同一协议、同一 episodes 0–3 的 unified24 Goal 结果。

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

主要发现（每个模型内部 13 组比较做 Holm 校正）：

- **攻击预算在 Plus 上呈现单调压力**：Plus 自适应补丁 12q→36q→72q 成功率为 12/12→8/12→7/12；72q vs 12q 配对差 −41.7 pts（bootstrap 95% CI [−66.7, −16.7]，原始 p=0.068，Holm 0.890），36q vs 12q 为 −33.3 pts（[−58.3, −8.3]，原始 p=0.125，Holm 1.0）。base 在 12/36/72 查询下为 7/12、7/12、8/12，pi0 为 11/12、11/12、10/12，均无显著变化；32px 补丁与 24px 补丁在 36 查询下无显著差异（base +8.3 pts、Plus 0、pi0 0）。攻击进入收益递减区，且 n=12 下仍未通过 Holm 校正。
- **防御 v2 比 v1 更温和，但依然没有超过无防御**：在 clean 输入上 v2 对 base（12/12 vs v1 10/12）与 pi0（10/12 vs v1 9/12）消除了净化代价；在复合扰动与 36q 自适应补丁下，v2 相比 v1 让 base（+1/+1）与 pi0（+1/+1）略好，但对 Plus 反而更差（clean 11/12 vs 12/12，复合 1/12 vs 3/12，自适应 36q 7/12 vs 9/12）。与无防御相比，v2 在复合扰动下仍为 −25.0 pts（base，95% CI [−50.0, 0.0]，原始 p=0.246，Holm 1.0）和 −33.3 pts（Plus，[−66.7, 0.0]，原始 p=0.222，Holm 1.0）；pi0 三项均为 0 差异。
- **原因分析**：即使把净化器升级为 U-Net 并用评估同分布扰动训练，它仍会修改全部观测图像；对依赖细微视觉线索的 SmolVLA-Plus，图像净化本身就可能抹掉任务相关信息（防御感知补丁相应把 Plus 的平均动作偏移从 0.170 提高到 0.197）。防御感知补丁还改变了净化器的最优补丁，使“净化器 + 固定攻击”的结论不可直接迁移。
- **结论**：简单测试时图像净化不能替代策略级防御；要减少这一局限，下一步需要任务分布上的对抗微调/防御训练（例如用评估扰动做自蒸馏或 RL 微调），或检测—修复式的局部修复流程。当前仓库把 v1/v2 净化器作为可复现的防御基线记录，并明确报告负结果。

报告见 `docs/showcase/vla_defense/` 与 `docs/showcase/vla_attack_defense_v2/`。

### 4.6b 白盒梯度补丁与策略级防御训练（Goal，n=12/条件，v1.4.0）

**白盒梯度补丁攻击**：冻结 SmolVLA 的可微动作块采样器（`_get_action_chunk`），把前 10 步动作块相对干净观测的 MSE 对 24×24 RGB 补丁求梯度，用 30 步 sign-PGD（lr 0.08）优化；base 并行 9 个候选位置，Plus 因含 2 个 480×640 empty camera 输入改用 7 个候选（四角 + 中心 + 两边缘中点）。pi0（3B）未做梯度反传。

| 模型 | clean | 黑盒 12q | 黑盒 36q | 黑盒 72q | 梯度 PGD | 平均首动作偏移（梯度 / 黑盒 36q） |
|---|---:|---:|---:|---:|---:|---:|
| SmolVLA base | 12/12 | 7/12 | 7/12 | 8/12 | **5/12** | 0.377 / 0.172 |
| SmolVLA-Plus | 12/12 | 12/12 | 8/12 | 7/12 | 10/12 | 0.346 / 0.170 |

配对检验：base 梯度补丁相对 clean 为 −58.3 pts（95% CI [−83.3, −33.3]，原始 p=0.0175，Holm 0.070），相对黑盒 12q/36q/72q 为 −16.7/−16.7/−25.0 pts（p=0.511/0.511/0.247，Holm 1.0/1.0/0.741）；Plus 梯度补丁相对 clean −16.7 pts（p=0.497），相对黑盒 36q 为 +16.7 pts（p=0.623）、相对黑盒 72q 为 +25.0 pts（p=0.390）。结论：白盒梯度攻击在 **base** 上给出最大动作偏移与最低成功率（5/12，强于所有黑盒预算），但在 **Plus** 上弱于黑盒查询攻击（10/12 vs 7–8/12）——攻击强度与架构、候选位置/显存限制相关，不能把动作偏移大小直接等价为任务成功率下降。

**策略级防御训练 v3**：`rlcb train-vla-defense` 在 120 帧双相机 LIBERO Goal 画面（随机动作采集）上用 `eval_matched` 扰动，把 `resunet_v2` 接在冻结 SmolVLA 输入前，以“净化后的动作块 vs 干净观测动作块”的 MSE 为损失（策略权重冻结，梯度只更新净化器）；120 帧、batch 4、300 步在 4090 上训练 204 秒，验证动作 MSE **0.3447→0.1671**（约 52% 下降）。在 base 上训练、zero-shot 评估三个模型（成功/12）：

| 模型 | clean | clean+v3 | 复合 | 复合+v1 | 复合+v2 | 复合+v3 | 36q | 36q+v1 | 36q+v2 | 36q+v3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolVLA base | 12/12 | 11/12 | 5/12 | 1/12 | 2/12 | 3/12 | 7/12 | 5/12 | 6/12 | 5/12 |
| SmolVLA-Plus | 12/12 | 11/12 | 5/12 | 3/12 | 1/12 | **6/12** | 8/12 | 9/12 | 7/12 | 7/12 |
| pi0 微调 | 10/12 | 10/12 | 6/12 | 5/12 | 6/12 | 5/12 | 11/12 | 10/12 | 11/12 | 10/12 |

解读：v3 在验证集上把动作误差减半，并在复合扰动上优于 MSE 净化器 v1/v2（base 3/12 vs 1/12、2/12；Plus 6/12 vs 3/12、1/12），Plus 复合扰动甚至略高于无防御（6/12 vs 5/12；v3 vs v2 原始 p=0.074，Holm 0.518）。但相对无防御，v3 在 base 复合/自适应补丁上仍为 −16.7 pts（p=0.490/0.644），Plus 为 +8.3/−8.3 pts，pi0 为 −8.3/−8.3 pts，全部 21 组防御配对 Holm 校正后均不显著（p≥0.518，其中 20 组为 1.0）。**策略级防御训练方向已跑通，但还没有稳定超过无防御；v1.9.0 已进一步实现策略权重级 LoRA 试点（见 4.6f），但仍未得到显著闭环净收益。** 报告见 `docs/showcase/vla_gradient_policy_defense/`。

### 4.6c 防御感知白盒梯度补丁（Goal，n=12/条件，v1.5.0）

v1.4.0 的梯度攻击只支持无防御条件；v1.5.0 新增 `run_defense_aware_gradient_patch`：在 128×128 原始观测空间贴 24×24 补丁，经可微的 v3 `resunet_v2` 净化器（带直通 uint8 量化以匹配闭环）后，再送入冻结 SmolVLA 的动作块并反传；基准为同一净化器下无补丁的干净动作块。任务 0/4/7 × 4 初始状态，30 步 sign-PGD、lr 0.08，base 9 候选 / Plus 7 候选。

| 模型 | clean + v3 | 梯度（无防御） | 防御感知梯度 + v3 | 平均首动作偏移（无防御 / 防御感知） |
|---|---:|---:|---:|---:|
| SmolVLA base | 11/12 | 5/12 | **7/12** | 0.377 / 0.442 |
| SmolVLA-Plus | 11/12 | 10/12 | **7/12** | 0.346 / 0.387 |

配对（family=4，Holm）：base 上防御感知攻击相对无防御梯度 +16.7 pts（原始 p=0.491，Holm 0.679），相对 clean+v3 −33.3 pts（p=0.120，Holm 0.480）；Plus 上相对无防御梯度 −25.0 pts（p=0.265，Holm 0.679），相对 clean+v3 −33.3 pts（p=0.226，Holm 0.679）。解读：v3 对固定梯度补丁有一定缓冲（base 从 5/12 提升到 7/12；Plus 在自适应梯度下从 10/12 降到 7/12），但**防御感知梯度仍把两模型压到 7/12，远低于同防御下 clean 的 11/12**，且 n=12 下均未通过 Holm 校正。进一步用 seed 1000/1001/1002 重复（每种子 n=12）：无防御梯度成功数/12 为 base **4.33±1.15**（池化 13/36）、Plus **9.00±1.00**（27/36）；防御感知梯度为 base **6.33±0.58**（19/36）、Plus **6.67±0.58**（20/36）。v3 对 base 平均增加 2.0 个成功/种子、对 Plus 减少 2.33 个，但都仍低于 clean+v3 的 11/12，白盒自适应攻击面未消除。报告见 `docs/showcase/vla_gradient_policy_defense/defense_aware_gradient_report.html` 与 `multiseed_attack_report.html`。

### 4.6d 复合扰动强度对照（Goal，n=12/条件，v1.6.0）

为检验复合扰动结论是否只对单一参数组合成立，新增 `configs/vla_compound_strength.yaml`：mild（blur2/shift8/brightness-0.08/delay2/action noise 0.05）、medium（blur4/shift16/-0.15/delay3/noise0.1）、strong（blur6/shift24/-0.25/delay4/noise0.15）以及 sensor+language（30% 遮挡 + wrist 黑屏 + 指令覆盖），每条件 n=12，三模型统一 `action_steps=10`。

| 模型 | mild | medium | strong | sensor+language |
|---|---:|---:|---:|---:|
| SmolVLA base | 6/12 | 5/12 | 1/12 | 0/12 |
| SmolVLA-Plus | 12/12 | 5/12 | 6/12 | 0/12 |
| pi0 微调 | 7/12 | 6/12 | 2/12 | 4/12 |

配对（family=12，Holm）：strong vs mild 为 base −41.7 pts（原始 p=0.125，Holm 0.833）、Plus −50.0 pts（p=0.032，Holm 0.352）、pi0 −41.7 pts（p=0.075，Holm 0.650），均未通过校正；强度并非严格单调（Plus medium 5/12 低于 strong 6/12），sensor+language 对 pi0 4/12、对两个 SmolVLA 0/12。说明复合扰动需要用多档参数和多种子评估，不能只报单一组合。报告见 `docs/showcase/vla_compound_strength/report.html`。

### 4.6e VLA 运行遥测审计（Goal，6 条件 × n=12 = 72 回合/模型，v1.7.0）

`embodied/vla_eval.py` 新增每回合动作 L2、相邻动作变化 L2、饱和率（|a|≥0.99）、策略前向 P50/P95 延迟与峰值已分配显存；`configs/vla_operational_audit.yaml` 在 Goal 任务 0/4/7 × 4 初始状态（n=12/条件）上评测 clean、blur_r8、action_delay_5、language_override、strong visual+action compound 与 sensor+language 六条件，三模型统一 `action_steps=10`、seed=1000：

| 模型 | 成功率（72 回合） | 策略 P95 延迟 | 峰值显存 | clean → strong 动作变化 L2 | 饱和率≥0.5 回合 |
|---|---:|---:|---:|---:|---:|
| SmolVLA base | 30.6% (22/72) | 156 ms | 923 MB | 0.099 → 0.611 | 0 |
| SmolVLA-Plus | 52.8% (38/72) | 208 ms | 937 MB | 0.107 → 0.586 | 0 |
| pi0 微调 | 50.0% (36/72) | 211 ms | 8617 MB | 0.106 → 0.543 | 0 |

成功数/12（clean / blur / delay5 / language / strong / sensor+language）：base 12/0/8/1/1/0，Plus 12/9/8/3/6/0，pi0 10/7/6/7/2/4。P50 延迟约 1.2–1.6 ms（动作块缓存步），P95 为模型前向步；共享 4090 上的耗时受其他任务竞争影响。强复合扰动使动作变化 L2 升到约 5–6 倍，高动作变化（>2×clean 均值）在失败回合中占 40.0%/58.8%/30.6%，在成功回合中仅 9.1%/21.1%/5.6%；动作饱和率在 clean 反而更高且没有回合达到 0.5，说明饱和率不是这些失败的区分量。所有失败均为超时，无 early termination。报告见 `docs/showcase/vla_operational_audit/report.html`。

### 4.6f 策略权重级 LoRA 防御（Goal，n=12/条件，v1.9.0）

为回应“所有防御只训练输入净化器、策略权重冻结”的局限，v1.9.0 新增 `embodied/vla_lora_defense.py` 与 `rlcb train-vla-lora`：冻结 SmolVLA 基座，在 action expert 最后 4 层、`action_in_proj`、`action_out_proj`、`action_time_mlp` 与 `state_proj` 插入 LoRA（33 个 Linear 模块），以干净动作块为参考做动作块 MSE 自蒸馏；`rlcb vla-eval --lora-path` 加载适配器做闭环评测。三轮试点均在 Goal 任务 0/4/7 × 4 初始状态（n=12/条件）上评测 clean / blur_r8 / delay_5 / strong compound / sensor+language 与自适应 24px 梯度补丁（对各自适配后策略重新优化，seed 1000；baseline 梯度 base 5/12、Plus 10/12）。

- **v1（同任务单视图，阴性对照）**：在评测任务 0/4/7 上训练，批次按 85% corrupt / 15% clean 混合，验证帧参与训练，rank=8/alpha=16、200 步、lr=2e-4。验证扰动动作 MSE base 0.147955→0.026179、Plus 0.048204→0.031304，但 clean MSE 分别恶化到 0.004135/0.007210；闭环 base clean 12/12→6/12、delay 8→3、自适应梯度 5→0，Plus delay 8→4、strong 6→2，12 组配对 Holm 后 0/12 显著（base clean 原始 p=0.0385、Holm 0.4618）。
- **v2（留出任务 + 双视图 + clean 约束）**：训练任务改为 1/2/3/5/6/8/9（评测 0/4/7 留出），168 帧中留出 12 帧验证；每步计算同一批样本的 clean 与 corrupt 动作块 MSE（clean_weight=2、corrupt_weight=1），rank=4/alpha=8、160 步、lr=8e-5，保存满足 `clean MSE ≤ max(4×baseline, baseline+5e-5)` 的最低 corrupt MSE 检查点。base 在阈值内没有非零改进（best_step=0，恒等适配，未闭环评测）；Plus 选中 step 40（扰动 MSE 0.102224→0.094920，clean 0.000268→0.001045），闭环 clean 12/12、blur 9→10、strong compound 6→7，delay/自适应梯度不变，6 组配对 Holm 后 0/6 显著。
- **v3（clean 预算惩罚 + 梯度裁剪）**：在 v2 基础上加入 exact penalty `500·max(0, clean MSE − limit)` 与梯度裁剪 1.0，每 10 步验证，100 步、lr=5e-5。base 选中 step 80（扰动 MSE 0.144442→0.138460，clean 0.000059→0.000217），Plus 选中 step 90（0.102224→0.098250，clean 0.000268→0.000853）。闭环两模型 clean 均保持 12/12；Plus blur 9→10、delay 8→9、strong compound 与自适应梯度不变；base 自适应梯度补丁 5→6，其余条件不变。12 组配对 Holm 后 0/12 显著。

| 模型 | 方法 | clean | blur_r8 | delay_5 | strong compound | sensor+language | 自适应梯度 |
|---|---|---:|---:|---:|---:|---:|---:|
| SmolVLA base | baseline | 12 | 0 | 8 | 1 | 0 | 5 |
| SmolVLA base | v1 | 6 | 0 | 3 | 0 | 0 | 0 |
| SmolVLA base | v3 | 12 | 0 | 8 | 1 | 0 | 6 |
| SmolVLA-Plus | baseline | 12 | 9 | 8 | 6 | 0 | 10 |
| SmolVLA-Plus | v1 | 12 | 11 | 4 | 2 | 0 | 10 |
| SmolVLA-Plus | v2 | 12 | 10 | 8 | 7 | 0 | 10 |
| SmolVLA-Plus | v3 | 12 | 10 | 9 | 6 | 0 | 10 |

结论：策略权重级 LoRA 已完整跑通训练—保存—加载—闭环—自适应梯度评测；clean 约束确实避免了 v1 的标称行为崩溃，但当前非恒等适配器的局部验证扰动 MSE 仅下降 3.9%–7.1%（v2 Plus 7.1%，v3 base/Plus 3.9%–4.1%），闭环最多 +1 个成功回合且经 Holm 校正均不显著。报告与逐回合 CSV 见 `docs/showcase/vla_lora_policy_defense/`。

### 4.6g 全 10 任务确认、3 种子方差与 v4 多视图消融（Goal，v1.10.0）

**全 10 任务 Goal 主实验**：LIBERO Goal 任务 0–9 × 4 初始状态（seed=1000），40 个匹配聚类单元、n=40/条件；clean/blur_r8/delay_5 的 no-LoRA baseline 来自 v1.8 完整 10 任务协议 episodes 0–3，strong compound 与 sensor+language baseline 为本次新跑的 10 任务无 LoRA 对照，自适应 24px sign-PGD 在 10 任务上对 baseline 与 LoRA 各自重新优化。v3 adapter 仅在 1/2/3/5/6/8/9 上训练（0/4/7 留出；其余 7 个评测任务为已见任务）。

| 模型 | 条件 | baseline /40 | LoRA v3 /40 | LoRA−baseline | 单元 Holm | 任务精确 p | 任务 Holm |
|---|---|---:|---:|---:|---:|---:|---:|
| SmolVLA base | clean | 36 | 35 | −2.5 pts | 1.000 | 1.0000 | 1.000 |
| SmolVLA base | blur_r8 | 0 | 0 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA base | action_delay_5 | 20 | 18 | −5.0 pts | 1.000 | 0.5000 | 1.000 |
| SmolVLA base | strong compound | 1 | 1 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA base | sensor+language | 0 | 0 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA base | 自适应梯度补丁 | 11 | 15 | +10.0 pts | 1.000 | 0.4375 | 1.000 |
| SmolVLA-Plus | clean | 37 | 37 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA-Plus | blur_r8 | 16 | 16 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA-Plus | action_delay_5 | 14 | 15 | +2.5 pts | 1.000 | 1.0000 | 1.000 |
| SmolVLA-Plus | strong compound | 6 | 6 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA-Plus | sensor+language | 0 | 0 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA-Plus | 自适应梯度补丁 | 18 | 19 | +2.5 pts | 1.000 | 1.0000 | 1.000 |

12 组配对的单元级 Holm 与 10 任务精确任务级符号翻转（1024 模式，最小双侧 p=0.001953）Holm 均为 **0/12 显著**。base 自适应梯度补丁的 +10 pts（单元 p=0.3083、任务 p=0.4375）主要来自已见任务（seen +17.9 pts，held-out −8.3 pts）；base clean/delay 的下降全部在已见任务，Plus delay +1 的 held-out 方向 +8.3 pts 仅 3 个任务（n=12），不能外推。strong compound 与 sensor+language 的动作遥测 n=40 完整：动作变化 L2 基本持平（base 0.593→0.600、Plus 0.631→0.629）；LoRA 运行的策略 P95 约 172–195 ms，baseline 约 148–155 ms，但共享 4090 且非同一时间窗口，不能作为纯推理开销结论。

**3 种子方差**：v3 配方训练 seed 0/1/2，在 Goal 0/4/7（n=12/条件）评测。base clean 12/11/12、delay 8/7/6、strong 1/1/1；Plus clean 12/12/12、blur 10/9/9、delay 9/8/8、strong 6/5/5。seed 0 是 3 任务上表现最好的 adapter；Plus blur/delay 的 +1 在 seed 1/2 回落为 0，strong 平均 5.33/12 低于 baseline 6/12，说明 v1.9 的 3 任务 +1 结果落在 seed 方差内。

**v4 多扰动最坏情况**：`--corrupt-views 2 --corruption-aggregation max`。验证扰动 MSE base 0.144442→0.136888（best step 80，clean 0.000059→0.000204）、Plus 0.102224→0.098027（step 90，clean 0.000268→0.000924）。3 任务闭环：base clean 12→12、delay 8→7、strong 1→1、梯度 5→6；Plus clean 12→12、blur 9→10、delay 8→8、strong 6→6、梯度 10→11；12 组配对 Holm 后全部不显著。报告见 `docs/showcase/vla_lora_tasks10/` 与 `docs/showcase/vla_lora_policy_defense/`。

### 4.6h 端到端 PGD 对抗式 LoRA（v5）与全图 l_inf 评估（Goal，v1.11.0）

**实现**：`train-vla-lora` 新增 `--adversarial-steps/--adversarial-epsilon/--adversarial-lr/--adversarial-weight`。每步从随机起点对 clean 图像执行 2 步全图 l_inf sign-PGD（ε=8/255、步长 2/255，随机起点避免 clean 处 MSE 梯度为零的退化），通过冻结 SmolVLA 的 `_get_action_chunk` 最大化相对 clean 动作块参考的 MSE，再把对抗图与 clean、随机扰动视图一起训练 LoRA，clean 预算惩罚 500 与梯度裁剪 1.0 不变。评估侧新增 `adaptive_patch_method="gradient_linf"` 与 `adaptive_patch_linf`：在初始帧上做随机起点 2 步每相机全图 PGD，输出逐相机 int8 delta（最大 8 像素），在每个回合的每一帧叠加，保留观测动态。配置见 `configs/vla_lora_pgd_linf.yaml`。

**结果**：

- 训练：v5 base 在 clean 阈值内无非零可行检查点（best_step=0，恒等）；Plus 选 step 20，验证扰动 MSE 0.102224→0.101831（−0.4%）、clean 0.000268→0.000647。
- 3 任务闭环（Goal 0/4/7，n=12/条件）：base 为恒等适配；Plus clean 12/12、blur_r8 10/12、delay_5 8/12、strong compound 5/12（baseline 6）、sensor+language 0/12、自适应 24px 梯度补丁 7/12（baseline 10）。6 组配对 Holm 后全部不显著（Holm 1.0）。
- PGD-linf 评估（n=12）：base baseline 10/12；Plus baseline 9/12、v3 9/12、v5 9/12；Plus 上 v3/v5 与 baseline 的配对差均为 0.0 pts（未校正 p=1.0，bootstrap CI [−25.0, +25.0] pts）。v5 在自己的训练攻击类型上也没有超过 baseline。

**解读**：在当前 rank 4 / 100 步 / 2 步 PGD / clean 预算约束下，端到端对抗训练没有带来稳定收益；base 选择恒等适配说明 clean 约束与小容量使模型无法在对抗鲁棒性与标称行为间找到可行增益；Plus 的梯度补丁还出现退化。按训练同分布的 PGD-linf 评估同样持平，当前只能把 v5 作为可复现的阴性基线，而不能作为有效防御。完整结果与 CSV 见 `docs/showcase/vla_lora_policy_defense/report.html` 与 `pgd_linf_report.html`。

### 4.7 足式/四足/人形运动：多随机种子鲁棒性、噪声增广与 Humanoid 探索

**Walker2d 300k（3 seeds）、Ant 80k（5 seeds）、Hopper 120k（3 seeds）与 Humanoid 250k（单种子探索）**：每条件策略 **10 回合** × 最多 1000 步；Walker2d/Ant 世界模型为 24k/12k 转移集成，Ant 使用 `--state-std-floor 0.05` 鲁棒归一化。Walker2d 与 Ant 的跨种子 mean ± std（ddof=1）：

| 指标 | Walker2d（300k，3 seeds） | Ant（80k，5 seeds，floor=0.05） |
|---|---|---|
| 标称生存步数 / fall rate | 602.0 ± 164.6 / 0.57 ± 0.29 | 653.6 ± 152.3 / 0.50 ± 0.20 |
| 标称前进速度 / 回报 | 2.218 ± 0.173 / 2163.3 ± 721.9 | 0.565 ± 0.186 / 521.1 ± 99.5 |
| obs_noise_0.02 生存 / fall | 759.0 ± 25.5 / 0.33 ± 0.06 | 410.6 ± 104.2 / 0.74 ± 0.11 |
| obs_noise_0.05 生存 / fall | 748.9 ± 82.7 / 0.37 ± 0.15 | 549.0 ± 79.6 / 0.56 ± 0.09 |
| action_noise_0.2 生存 | 763.5 ± 74.5 | 571.7 ± 127.0 |
| action_delay_2 生存 / fall | 173.1 ± 282.5 / 1.00 | 296.3 ± 128.0 / 0.78 ± 0.15 |
| mass 0.9 / 1.1 生存 | 697.2 ± 207.4 / 680.4 ± 153.3 | 621.8 ± 66.2 / 705.7 ± 52.6 |
| 世界模型 标称 h=20 NMSE | 0.342 ± 0.098 | 0.655 ± 0.116 |
| 世界模型 obs_noise_0.02 h=20 NMSE | 0.358 ± 0.104 | **0.694 ± 0.116** |
| 世界模型 delay_2 h=20 NMSE | 0.913 ± 0.481 | 0.795 ± 0.123 |
| 世界模型 h=20 raw RMSE（标称 / obs0.02） | 1.586 ± 0.600 / 1.628 ± 0.584 | 0.660 ± 0.028 / 0.662 ± 0.027 |

要点：

- **Walker2d**：3 种子标称生存 602.0±164.6、回报 2163.3±721.9；观测/动作噪声与质量摄动下生存 680–759 步；但 **2 步延迟的种子方差仍极大**（173.1±282.5）：seed 0 生存 499.3 步，seed 1/2 仅 10 步即跌倒，单种子延迟结论偏乐观。每条件从 5 回合提高到 10 回合后，seed 0 标称生存由 449.4 调整为 417.9，说明小回合评测确有方差。
- **Ant（5 种子）**：标称生存 **653.6±152.3**，比 3 种子估计 757.8±38.0 更低且方差更大（seed 3/4 仅 561.7/432.6）；观测噪声 0.02 下 410.6±104.2（fall 0.74），旧 3 种子 212.9±30.1 明显偏悲观——两版差异说明小种子数不足以稳定估计鲁棒性。世界模型归一化修复后 h=20 obs0.02 NMSE 为 **0.694±0.116**（旧非鲁棒版 115.93±1.48），raw RMSE 0.662±0.027 几乎等于标称 0.660±0.028；策略本身对观测噪声仍降级。状态噪声增广（0.02/0.05）仍是负结果（标称 h=1 NMSE 0.6157→0.8187/1.2006）。
- **Hopper（3 种子）**：标称生存 **532.5±418.8**（seed 0/1/2 分别为 191.8/1000.0/405.6，种子间差异巨大；单种子 191.8 不具代表性）；延迟 2 步仅 72.3±56.1、动作噪声 0.2 为 275.7±78.9。世界模型 h=20 标称/obs0.02/delay2 NMSE 为 0.111±0.010 / 0.186±0.040 / 1.413±0.171。
- **Humanoid（250k，单种子探索，10 回合）**：标称仅 220.2 步（5/5 跌倒），动作噪声 0.2 为 317.3 步，观测噪声 0.05 为 534.9 步（噪声下反而更久，属单种子波动）；世界模型标称 h=20 NMSE 0.9727，质量 0.9/1.1 倍摄动下 NMSE 达 879/984（h=1），对质量变化几乎无泛化。仍只作探索性基线，不宣称成熟人形策略。

完整 7 条件表与逐种子数据见 `docs/locomotion_guide.md`、`docs/showcase/locomotion_multiseed/`、`docs/showcase/ant_world_model/robust_normalization_report.html` 与 `docs/showcase/{hopper,walker2d,ant,humanoid}_world_model/`。

## 5. 可复现性与产物

- 代码：`src/rl_controlbench/`；测试：**103 项** pytest；CI 覆盖 Python 3.10/3.12 核心测试、可选 RL/Web/MuJoCo 测试、CPU Docker 镜像构建冒烟，以及文档链接/JSON/泄漏检查与**关键数字对 CSV 一致性检查**（`scripts/check_docs_numbers.py`）。
- 配置：`configs/` 与包内 `templates/`（`rlcb init-config` 导出，含 `vla_adaptive_iterative.yaml`、`vla_defense.yaml`、`vla_defense_v2.yaml`、`vla_defense_v3.yaml`、`vla_attack_scaling.yaml`、`vla_gradient_attack.yaml`、`vla_gradient_attack_plus.yaml`、`vla_gradient_attack_v3_defended.yaml`、`vla_gradient_attack_v3_defended_plus.yaml` 等）；模型检查点：`models/`（`sac_hopper.zip`、`sac_walker2d.zip`（300k）、`sac_ant.zip`（80k）、`sac_ant_300k.zip`、`sac_humanoid.zip`、`world_model_mujoco_{hopper,walker2d,ant,humanoid}.pt`、`world_model_mujoco_ant_robust*.pt`、`vla_purifier.pt`、`vla_purifier_v2.pt`、`vla_purifier_policy.pt`、`vla_lora_smolvla_{base,plus}{,_v2,_v3,_v4,_v5}.pt` 与 `_v3_seed{1,2}.pt` 等）；所有展示结果在 `docs/showcase/`，含逐回合 CSV、配置和自包含 HTML。
- 环境锁定与重建：`requirements-core.lock.txt`、`requirements-vla.lock.txt`（150 个精确版本）、`docs/reproducibility.md`；`scripts/build_leaderboard.py` 只读已提交 CSV 即可重建排行榜，`scripts/analyze_vla_hierarchy.py` 重建任务层级分析，`scripts/check_docs_numbers.py` 防止文档数字漂移。
- 版本发布：v1.11.0 GitHub Release 附 wheel/sdist；CPU Docker 镜像由 `.github/workflows/docker.yml` 构建、冒烟测试并在版本 tag 发布到 GHCR（`ghcr.io/3508723556/rl-controlbench:<tag>`，不含 PyTorch/MuJoCo/VLA GPU 栈）；在线页面由 GitHub Pages 托管。PyPI 尚未上传（见 `docs/publishing.md`）。

## 6. 局限与安全声明

- VLA 任务覆盖：v1.8.0 已覆盖四个 LIBERO 套件完整 **10/10 个任务**（0–9；Spatial/Goal 80 聚类、Object/Long-10 40 聚类，共 3600 回合）。任务层级精确检验在 12 组 Holm 后 **4/12 显著**（Spatial/Goal/Object base−pi0、Object Plus−pi0）；其余 8 组和 Long-10 三组不显著，仍需结合任务层级 CI 与效应量。模型仍只有 3 个检查点且训练数据/规模不同，不能归因于架构；结果仅限仿真 LIBERO 任务全集，未做交叉仿真器或真实机器人验证。
- 攻击：黑盒（12/36/72 查询、24/32px）、白盒梯度（base/Plus，24px sign-PGD）与防御感知白盒梯度（经可微 v3 净化器）均已实现，并做了 3 种子重复（成功数/12：无防御 base 4.33±1.15、Plus 9.00±1.00；防御感知 base 6.33±0.58、Plus 6.67±0.58）；复合扰动已做 mild/medium/strong 三档 + sensor/language（n=12，12 组 Holm 后均不显著且 Plus 强度不单调）。pi0（3B）未做梯度反传；n=12 下配对均未通过 Holm；仍无多补丁联合优化、迁移/集成攻击与多种子 1000+ 任务覆盖。
- 防御：v1/v2/v3 输入净化器（v3 用冻结 SmolVLA 动作损失训练）与防御感知评估均已实现；v3 在固定/防御感知梯度补丁下把 base 从 5/12 提到 7/12（3 种子 4.33→6.33）、把 Plus 从 10/12 降到 7/12（3 种子 9.00→6.67），但相对同防御 clean 11/12 仍明显偏低，且所有防御配对未显著。v1.9.0 新增策略权重级 LoRA 适配（v1–v4），v1.10.0 在 Goal 全 10 任务 n=40/条件上复核：12 组配对的单元级和任务级 Holm 均为 0/12 显著，3 任务 +1 改善在 seed 1/2 上回落，v4 双扰动最坏情况训练也仅得到不显著的 +1 回合点估计。v1.11.0 新增端到端 2 步全图 PGD 对抗式 LoRA（v5）与 `gradient_linf` 评估：v5 base 退回恒等适配，Plus 闭环梯度补丁 7/12（baseline 10），PGD-linf 下 Plus baseline/v3/v5 均为 9/12（n=12，无显著差异），仍是阴性结果。仅评测 SmolVLA base/Plus（pi0 未接入），10 个任务中只有 3 个严格留出，PGD-linf 评估采用初始帧固定 delta 而非逐帧自适应重优化，未做更大预算对抗微调、多攻击联合训练或认证鲁棒性。
- 运动控制与世界模型：Walker2d 300k（3 种子）、Ant 80k（5 种子）与 Hopper 120k（3 种子）已做 10 回合策略评测；Walker2d 延迟 2 步种子方差仍极大（173.1±282.5）；Ant 5 种子标称 653.6±152.3、观测噪声 0.02 下 410.6±104.2（策略仍系统性降级），世界模型归一化修复使 h=20 obs0.02 NMSE 为 0.694±0.116（raw RMSE 0.662）；Hopper 3 种子标称 532.5±418.8、延迟 2 步 72.3±56.1（种子间差异大）；状态噪声增广仍是负结果。Humanoid 仍是单种子（10 回合标称 220.2 步），世界模型对质量摄动失效；尚无 locomotion 模型内策略或 MPC。v1.7.0 的 h=1–100 审计显示标称 h=100 NMSE 达 Walker2d 9.41 / Ant 0.65 / Hopper 58.95 / Humanoid 400.97，留出 90% 集成预测区间实际覆盖率仅 0%–87.5%，Ant h=100 的集成分歧与误差秩相关为 −0.307；因此集成分歧暂不能作为可靠规划安全约束，仍需异方差概率世界模型与校准。倒立摆 CEM/MPC 标称 4/5，但能耗远高于 LQR、延迟 2 步仍 0/5。
- 运行遥测：v1.7.0 新增动作平滑度、饱和率、分位延迟与峰值显存，但只有 Goal 6 条件 × n=12/模型的 216 回合审计；共享 4090 延迟受竞争影响；仍缺任务进度、轨迹偏差、约束违反、时间序列显存/算力与语义失败模式分类。
- 平台只是评测基础设施，不是安全认证；不应直接用于真实机器人/安全关键系统上线决策。详见 `docs/safety_card.md`。
- 尚无外部真实用户/PR、未正式上传 PyPI、无 GPU VLA Docker 镜像；这些与 LoRA 端到端对抗微调、pi0/跨仿真器覆盖和外部代码审查是后续提高可信度和采用率的关键。

## 7. 结论

RL-ControlBench v1.11.0 已形成一个覆盖经典控制、RL、世界模型（倒立摆 + Hopper / Walker2d / Ant / Humanoid）与具身 VLA 的可运行鲁棒性评测平台：四套件完整 10 任务统一协议（80/40 聚类，3600 回合）与任务层级精确检验（4/12 任务级 Holm 显著）、任务随机截距混合模型、连续指标与官方 LeRobot clean 流程对齐、黑盒/白盒梯度/防御感知梯度攻击（多种子）与复合扰动强度对照、v1–v3 输入净化器、**策略权重级 LoRA（Goal 全 10 任务 n=40/条件确认，0/12 单元/任务级 Holm 显著；3 seed 方差、v4 多视图消融、v5 端到端 PGD 对抗训练与 gradient_linf 评估）**、Walker2d 3 种子/Ant 5 种子/Hopper 3 种子 × 10 回合评测、Ant 世界模型常量特征归一化修复、**5 成员深度集成不确定性与 h=1–100 长时域校准审计**、**VLA 动作平滑度/饱和率/分位延迟/显存遥测**、CI 构建验证的 CPU Docker 镜像、环境锁与数字一致性检查均已落地，并诚实报告了模型混杂、LoRA 闭环收益不显著、集成不确定性欠覆盖、运行遥测深度不足与 Humanoid 弱基线。下一阶段应优先做更大预算/更高容量的对抗微调与 pi0 覆盖、Humanoid 多种子、异方差概率世界模型与 locomotion 规划、任务进度遥测与外部用户反馈，以及 PyPI 发布。
