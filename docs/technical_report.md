# RL-ControlBench 技术报告（v1.3.0）

**可复现的强化学习、经典控制、世界模型与具身 VLA 鲁棒性评测平台**

日期：2026-12-21 · 在线主页：https://3508723556.github.io/RL-ControlBench/ · 代码：https://github.com/3508723556/RL-ControlBench

## 摘要

RL-ControlBench 是一个面向控制科学与工程、强化学习与具身智能研究的开源鲁棒性评测平台。它把低维经典控制对象、MuJoCo 倒立摆与 Hopper / Walker2d / Ant 运动环境、学习动力学世界模型和 LIBERO 仿真中的视觉-语言-动作（VLA）策略放进同一套“配置—扰动注入—指标—批量实验—统计—报告”流程。平台强调三件事：**可复现**（配置、随机种子、manifest、逐回合 CSV）、**可审计**（评分卡、Wilson 区间、聚类 bootstrap、符号翻转置换检验与 Holm 校正）以及**可比较**（统一动作分块、跨模型/跨套件/跨任务分析）。v1.2.0 将 VLA 确认性样本从 12 扩到 **24 个聚类单元**（Spatial/Goal，n=24/条件），新增迭代式黑盒自适应补丁、CNN 图像净化/中值滤波/动作 EMA 防御基线，并把运动世界模型从 Hopper 扩展到 Walker2d 与 Ant；v1.3.0 把统一协议补齐到 **Object/Long-10（n=12/条件）**，将自适应补丁缩放到 72 查询与 32px 补丁、防御升级为在评估同分布扰动上训练的 `resunet_v2` 净化器，并把倒立摆 CEM/MPC 调参到标称 4/5 成功。本文总结平台设计、评测协议、截至 v1.3.0 的实测结果与局限。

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
- **攻击与防御**：`VLACondition` 支持 `image_defense`（`none`/`median3`/`boxblur1`/`cnn_purify`）、`defense_model_path` 与 `action_ema`；同一配置可加载多个净化器检查点。启用防御时，自适应补丁在“先叠加补丁、再过防御”的管线上优化动作偏移（防御感知）。`embodied/vla_defense.py` 实现两种净化器（`residual_conv3_v1` 3 层残差卷积与 `resunet_v2` 两级残差 U-Net）、`TorchPurifier`、`ActionSmoother`、`corrupt_image`、`corrupt_image_eval_matched`、`collect_libero_frames`（agent / both 双相机）与 `train_purifier_from_frames`（`generic` / `eval_matched` 扰动配置），对应 CLI `rlcb train-vla-purifier --architecture --profile --cameras`；模型文件 `models/vla_purifier.pt`（v1）与 `models/vla_purifier_v2.pt`（v2）。
- **评分卡与统计**：`embodied/vla_scorecard.py` 汇总标称成功率、平均扰动成功率、最差条件、性能下降、保持率和最差任务；`embodied/vla_stats.py` 严格匹配任务/回合/种子/条件键，执行聚类 bootstrap 与符号翻转置换检验，并提供 `adjust_pvalues_holm` 做 family 内多重比较校正。
- **世界模型层**：`embodied/world_model.py` 训练 5 模型 MLP 动力学集成，支持多步 rollout 误差、可微模型内策略优化（`WorldModelPolicy`）与重新调参的 CEM/MPC 规划器（`WorldModelMPCPolicy`，标称收敛 4/5）；`embodied/locomotion_world_model.py` 泛化为 `Hopper-v5`、`Walker2d-v5`、`Ant-v5`（并预留 `Humanoid-v5` 环境规格），提供 mass 摄动封装、SAC 行为策略、动力学集成、rollout 误差与 survival/fall-rate/velocity/return/energy 指标。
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

### 4.2 世界模型：MuJoCo 倒立摆与 Hopper / Walker2d / Ant

- **倒立摆**：5 模型动力学集成（7680 条转移，val_loss 0.00139）；`WorldModelPolicy` 在学到的动力学模型内用 32 步可微 rollout 训练，标称 5/5 成功（RMSE 0.045、能耗 96.2），1 步延迟与质量 0.9–1.1 倍均 100%，但观测/动作噪声下不如 LQR。CEM/MPC 在 v1.3.0 重新调参（位置权重 30、horizon 18、samples 1024、iterations 5、action_std 0.25、uncertainty 0、terminal_scale 3.0）后，正式 13 工况对比标称成功 **4/5**、跌倒 0、RMSE 0.043；延迟 0 步、动作噪声 0.02、质量 0.9 倍均 5/5，延迟 1 步 3/5，观测噪声 0.05 为 1/5，但延迟 2 步仍 0/5 且控制能耗远高于 LQR（见 `docs/showcase/mujoco_world_model_mpc/`）。
- **Hopper**：SAC 策略（120k 步）；12,000 条转移训练 5 模型集成（val_loss 0.00139867）。世界模型标称 NMSE 从 h=1 的 0.0015 增至 h=20 的 0.1222；2 步动作延迟下 h=20 达 1.4052。策略平均生存步数由标称 191.8 降至延迟 2 步的 151.2，平均回报由 544.1 降至 431.4。
- **Walker2d**（双足，v1.2.0）：SAC 80k 步（单种子），世界模型 val_loss 0.036811；标称 h=1/h=20 NMSE 0.0261/0.3007，延迟 2 步升至 0.3618/1.0064。策略标称平均生存 401.0 步（5/5 在 1000 步前终止），延迟 2 步降至 163.6 步、前进速度接近 0；`obs_noise_0.02` 生存 699.2 步，属单种子 5 回合的随机波动。
- **Ant**（四足，v1.2.0）：SAC 80k 步（单种子），世界模型 val_loss 0.524865；标称生存 869.8 步（4/5 达 1000 步），观测噪声 0.02 降至 193.4 步、延迟 2 步降至 330.0 步。但 105 维世界模型标称 h=1 NMSE 0.6157、观测噪声 0.02 下骤增至 96.13，明显拟合不足，只作为**探索性基线**。

### 4.3 VLA 全量 Spatial（SmolVLA，210 回合）

LIBERO Spatial 全部 10 任务 × 3 初始状态 × 7 条件：clean 24/30（80.0%）；blur/双相机黑屏/无关指令均 0/30；50% 遮挡 1/30；5 步延迟 4/30；语言劫持 14/30。逐任务差异显著（clean 下任务 2/3/4/6/7 为 3/3，任务 9 为 1/3）。

### 4.4 统一动作分块 + 四套件扩展（Spatial/Goal n=24；Object/Long-10 n=12，v1.3.0）

三个模型统一 `action_steps=10`；Spatial/Goal 取任务 0/4/7 × 8 个初始状态（episode 0–7）× 5 条件 = 120 回合/模型/套件（每条件 n=24，24 个聚类）；v1.3.0 将 Object/Long-10 扩展到 4 个初始状态（episode 0–3，每条件 n=12，12 个聚类），四个套件均纳入统一协议。评分卡：

| 模型 | Spatial（clean / 平均扰动 / 保持率） | Goal（clean / 平均扰动 / 保持率） |
|---|---|---|
| SmolVLA base | 95.8% / 18.8% / 0.196 | 100.0% / 18.8% / 0.188 |
| SmolVLA-Plus | 95.8% / 22.9% / 0.239 | 100.0% / 41.7% / 0.417 |
| pi0 微调 | 70.8% / 51.0% / 0.721 | 87.5% / 47.9% / 0.548 |

24 聚类配对检验（6 组 family，含 Holm 校正）：

| 套件 | 配对（A − B） | 配对差 | 95% CI | 原始 p | Holm p |
|---|---|---:|---|---:|---:|
| Spatial | base − Plus | -3.3 pts | [-10.0, +2.5] | 0.481 | 0.962 |
| Spatial | base − pi0 | -20.8 pts | [-30.8, -10.0] | 0.0025 | **0.010** |
| Spatial | Plus − pi0 | -17.5 pts | [-29.2, -5.0] | 0.0275 | 0.082 |
| Goal | base − Plus | -18.3 pts | [-22.5, -13.3] | 0.0005 | **0.003** |
| Goal | base − pi0 | -20.8 pts | [-28.3, -12.5] | 0.0005 | **0.003** |
| Goal | Plus − pi0 | -2.5 pts | [-12.5, +7.5] | 0.774 | 0.962 |

结果说明：Goal 上 base 明显弱于 Plus/pi0，Spatial 上 pi0 综合鲁棒性高于 base，均通过 Holm 校正；Plus 与 pi0 在两个套件上无法区分；Spatial 的 Plus vs pi0 为边界证据（Holm p=0.082）。pi0 在 Spatial 的标称成功率较低（70.8%），但其扰动保持率（0.72）远高于两个 SmolVLA 检查点（0.20/0.24），体现“标称性能”和“鲁棒性”并不等价。完整结果见 `docs/showcase/vla_unified24/`。

Object / Long-10 扩展（每条件 n=12，6 组 family Holm 校正）：

| 模型 | Object（clean / 平均扰动 / 保持率） | Long-10（clean / 平均扰动 / 保持率） |
|---|---|---|
| SmolVLA base | 91.7% / 12.5% / 0.136 | 50.0% / 6.3% / 0.125 |
| SmolVLA-Plus | 91.7% / 12.5% / 0.136 | 83.3% / 20.8% / 0.250 |
| pi0 微调 | 91.7% / 66.7% / 0.727 | 25.0% / 16.7% / 0.667 |

| 套件 | 配对（A − B） | 配对差 | 95% CI | 原始 p | Holm p |
|---|---|---:|---|---:|---:|
| Object | base − Plus | 0.0 pts | [-8.3, +8.3] | 1.000 | 1.000 |
| Object | base − pi0 | -43.3 pts | [-56.7, -28.3] | 0.003 | **0.015** |
| Object | Plus − pi0 | -43.3 pts | [-53.3, -30.0] | 0.001 | **0.006** |
| Long-10 | base − Plus | -18.3 pts | [-28.3, -8.3] | 0.021 | 0.084 |
| Long-10 | base − pi0 | -3.3 pts | [-25.0, +15.0] | 0.909 | 1.000 |
| Long-10 | Plus − pi0 | +15.0 pts | [-1.7, +28.3] | 0.154 | 0.463 |

要点：Object 上 pi0 的模糊 11/12、双相机黑屏 10/12、语言劫持 10/12，而两个 SmolVLA 在三项上多为 0/12 或 6/12；但 pi0 的 5 步延迟只有 1/12，Plus 延迟 6/12、base 0/12。Long-10 上 Plus 的标称成功率最高（10/12），pi0 的标称仅 3/12——pi0 对视觉扰动更不敏感，但在长时域任务与动作延迟上明显吃力。完整结果见 `docs/showcase/vla_unified12_other/`。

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

### 4.7 足式/四足/人形运动：Hopper / Walker2d / Ant / Humanoid 汇总

| 环境（策略） | 世界模型 标称 h=1 / h=20 NMSE | 世界模型 延迟 2 步 h=20 NMSE | 策略标称生存步数 | 策略延迟 2 步生存步数 | 策略标称回报 |
|---|---:|---:|---:|---:|---:|
| Hopper（120k） | 0.0015 / 0.1222 | 1.4052 | 191.8 | 151.2 | 544.1 |
| Walker2d（300k，v1.3.0） | 0.0181 / 0.2962 | 1.4531 | 449.4 | 430.4 | 1541.6 |
| Ant（80k，正式） | 0.6157 / 0.7714 | 0.9045 | 869.8 | 330.0 | 738.5 |
| Humanoid（250k，探索） | 0.1349 / 0.9727 | 1.1594 | 195.0 | 190.4 | 987.7 |

要点：

- **Walker2d**：与 v1.2.0 的 80k 策略相比，300k 策略把标称前进速度从 0.529 提到 2.235、回报 597→1542、平均生存 401→449，跌倒率 1.0→0.8；观测噪声/动作噪声/质量摄动下生存 837–875 步（跌倒率 0.2–0.4），延迟 2 步生存 164→430。世界模型（24k 转移、hidden 320）val_loss 0.0368→0.0072。
- **Ant**：300k 对照策略速度 0.54→1.98、回报 738→887，动作噪声 0.2 下 5/5 跑满 1000 步；但标称生存 869.8→370.2、跌倒率 0.2→1.0、延迟 2 步 330→247，因此正式基线保留 80k 检查点，300k 作为“更长训练不必然更鲁棒”的权衡记录。Ant 世界模型把数据从 12k 扩到 40k 转移、hidden 256→384 后 val_loss 0.5249→0.5196、标称 h=1 NMSE 0.6157→0.6141，说明 105 维动力学仍是瓶颈。
- **Humanoid**（v1.3.0 探索性基线）：`Humanoid-v5`（348 维观测、17 维动作）已接入训练/世界模型/评测链路；250k 步 SAC 标称仅生存 195 步（5/5 跌倒）、速度 0.309 m/s、回报 987.7，说明学到短暂行走但远未稳定。其世界模型标称 h=1 0.1349→h=20 0.9727，但质量 0.9/1.1 倍摄动下 NMSE 达 879/984（h=1），对质量变化几乎无泛化。

完整 7 条件表见 `docs/locomotion_guide.md` 与 `docs/showcase/{hopper,walker2d,ant,humanoid}_world_model/`。

## 5. 可复现性与产物

- 代码：`src/rl_controlbench/`；测试：**88 项** pytest；CI 覆盖 Python 3.10/3.12 核心测试、可选 RL/Web/MuJoCo 测试，以及文档链接/JSON/泄漏检查。
- 配置：`configs/` 与包内 `templates/`（`rlcb init-config` 导出，含 `vla_adaptive_iterative.yaml`、`vla_defense.yaml`、`vla_defense_v2.yaml`、`vla_attack_scaling.yaml` 等）；模型检查点：`models/`（`sac_hopper.zip`、`sac_walker2d.zip`（300k）、`sac_ant.zip`（80k）、`sac_ant_300k.zip`、`sac_humanoid.zip`、`world_model_mujoco_{hopper,walker2d,ant,humanoid}.pt`、`vla_purifier.pt`、`vla_purifier_v2.pt` 等）；所有展示结果在 `docs/showcase/`，含逐回合 CSV、配置和自包含 HTML。
- 版本发布：v1.3.0 GitHub Release 附 wheel/sdist；在线页面由 GitHub Pages 托管。PyPI 尚未上传（见 `docs/publishing.md`）。

## 6. 局限与安全声明

- VLA 统一协议覆盖四个 LIBERO 套件（Spatial/Goal 每套件 3 任务 × 8 初始状态、n=24；Object/Long-10 3 任务 × 4 初始状态、n=12），但每套件仍只有 3 个任务；早期复合扰动与 n=6 迭代自适应试点仍为小样本；未做交叉仿真器或真实机器人验证。
- 攻击为无梯度、动作偏移最大化的黑盒方法（12/36/72 查询、24/32px 单一补丁），不是梯度攻击或自适应最强攻击；复合扰动只有一种固定参数组合。
- 防御只覆盖测试时图像净化（v1 残差卷积 / v2 残差 U-Net）、中值滤波/动作 EMA，尚未做策略级对抗微调或防御训练；v2 比 v1 温和但仍未超过无防御，且对 SmolVLA-Plus 更差。
- 运动世界模型覆盖倒立摆与 Hopper/Walker2d/Ant/Humanoid，但均为单种子 SAC；Walker2d 标称仍 4/5 跌倒，Ant 正式策略仅 80k 且 105 维世界模型对观测噪声极敏感，Humanoid 250k 策略只走约 195 步、其世界模型对质量摄动失效；尚无 locomotion 模型内策略或 MPC 控制器。倒立摆 CEM/MPC 调参后标称 4/5，但控制能耗远高于 LQR、延迟 2 步仍 0/5。
- 平台只是评测基础设施，不是安全认证；不应直接用于真实机器人/安全关键系统上线决策。详见 `docs/safety_card.md`。
- 尚无外部真实用户/PR、未正式上传 PyPI；这两项与更大样本确认实验是后续提高可信度和采用率的关键。

## 7. 结论

RL-ControlBench v1.3.0 已形成一个覆盖经典控制、RL、世界模型（倒立摆 + Hopper / Walker2d / Ant / Humanoid）与具身 VLA 的可运行鲁棒性评测平台：四套件统一协议（24/12 聚类）、Holm 校正、攻击查询/尺寸缩放、两代测试时防御、修好的 CEM/MPC 规划器与更扎实的 Walker2d 策略都已落地，并诚实报告了防御负结果与 Ant/Humanoid 的不足。下一阶段应优先补充策略级防御训练/梯度攻击、更多任务覆盖、多随机种子 locomotion 与外部用户反馈，以及 PyPI/社区发布。
