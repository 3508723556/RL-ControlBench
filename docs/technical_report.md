# RL-ControlBench 技术报告（v1.1.0）

**可复现的强化学习、经典控制、世界模型与具身 VLA 鲁棒性评测平台**

日期：2026-12-21 · 在线主页：https://3508723556.github.io/RL-ControlBench/ · 代码：https://github.com/3508723556/RL-ControlBench

## 摘要

RL-ControlBench 是一个面向控制科学与工程、强化学习与具身智能研究的开源鲁棒性评测平台。它把低维经典控制对象、MuJoCo 倒立摆 / Hopper 足式运动、学习动力学世界模型和 LIBERO 仿真中的视觉-语言-动作（VLA）策略放进同一套“配置—扰动注入—指标—批量实验—统计—报告”流程。平台强调三件事：**可复现**（配置、随机种子、manifest、逐回合 CSV）、**可审计**（评分卡、Wilson 区间、聚类 bootstrap、符号翻转置换检验与 Holm 校正）以及**可比较**（统一动作分块、跨模型/跨套件/跨任务分析）。本文总结平台设计、评测协议、截至 v1.1.0 的实测结果与局限。

## 1. 问题与定位

一个控制策略或 VLA 策略在标称条件下表现良好，不代表它在延迟、噪声、参数摄动、传感器退化或语言冲突下仍然可靠。已有工作分别覆盖控制基准、LIBERO 任务评测和 VLA 模型发布，但研究者仍需要自己拼接环境、扰动、统计与报告脚本。RL-ControlBench 的贡献是工程化评测基础设施与可复现基线：

- 统一的策略接口与扰动封装，覆盖 PID/LQR/CEM/SB3 与 LeRobot VLA 检查点；
- 面向安全/可靠性的扰动集合：动作延迟/噪声、观测噪声、参数摄动、图像模糊/遮挡/黑屏/平移/旋转/亮度、语言劫持/无关指令、复合扰动与黑盒自适应视觉补丁试点；
- 统计与可视化：逐条件/逐任务成功率、Wilson 区间、鲁棒性评分卡、匹配种子配对检验（聚类 bootstrap + 置换检验 + Holm 校正）、功效/样本量说明；
- 论文级图与 PDF/Excel/LaTeX/HTML 报告，以及静态展示页和排行榜。

它不是新的控制算法或 VLA 模型，而是让不同模型在相同协议下可复现比较、并诚实暴露局限的评测平台。

## 2. 架构与实现

- **控制层**：`envs/` 提供双积分器、弹簧阻尼器、非线性倒立摆与 MuJoCo 倒立摆适配器；`controllers/` 提供 PID、任意维 LQR、CEM 训练的小型 tanh 策略与 Stable-Baselines3 适配器；`robustness/` 负责延迟、噪声、参数与扰动注入。
- **VLA 层**：`embodied/vla_eval.py` 通过 LeRobot 策略工厂加载本地检查点（SmolVLA base / HuggingFaceVLA / LIBERO-Plus 微调 Plus，以及 pi0 微调），自动将图像转为 `[0,1]` 浮点、重映射相机键、裁剪动作到动作空间，并在每回合重置策略与随机种子。支持 `--task-ids`、`--episodes`、`--task-suite`、`--max-steps`、`--action-steps` 覆盖配置、分片合并（`vla-merge`）和跨模型对比（`vla-compare`）。
- **评分卡与统计**：`embodied/vla_scorecard.py` 汇总标称成功率、平均扰动成功率、最差条件、性能下降、保持率和最差任务；`embodied/vla_stats.py` 严格匹配任务/回合/种子/条件键，执行聚类 bootstrap 与符号翻转置换检验，并提供 `adjust_pvalues_holm` 做 family 内多重比较校正。
- **世界模型层**：`embodied/world_model.py` 训练 5 模型 MLP 动力学集成，支持多步 rollout 误差与可微模型内策略优化（`WorldModelPolicy`）；`embodied/locomotion_world_model.py` 将链路扩展到 MuJoCo Hopper 足式运动（SAC 行为策略、11→3 动力学集成、rollout 误差与 survival/velocity/return/energy 指标）。
- **报告与发布**：`reporting/` 生成 PDF/Excel/LaTeX/HTML；`plotting/` 生成论文级 PNG/PDF 与 Plotly 页面；`web/` 提供 FastAPI 仪表盘；CLI 提供 `rlcb demo/run/vla-*/train-*/eval-*/init-config` 等命令。

## 3. 评测协议与统计方法

- **公共随机数**：同一 `(env, condition, seed)` 下不同策略共享参数摄动、观测/动作噪声与扰动序列；VLA 每回合种子为 `seed + task_id * 100000 + episode`。
- **VLA 条件**：`clean`、`blur_r8`、`occlusion_50pct`、`both_cameras_blackout`、`action_delay_5`、`action_noise`、`language_override`、`irrelevant_instruction`；复合条件叠加视觉+动作或传感器+语言扰动；自适应补丁在每个初始状态上用 12 次黑盒查询选动作偏移最大的 24×24 补丁。
- **评分卡**：`mean_perturbed_success` 为非 clean 条件成功率的等权平均；`performance_drop = nominal − mean_perturbed`；`robustness_retention = mean_perturbed / nominal`（标称成功率为 0 时无定义）；同时保留每条件 Wilson 区间。
- **配对检验**：以 `(task_suite, task_id, episode, seed)` 为聚类单元；2000 次 percentile cluster bootstrap 给出配对差 95% CI；同层级双侧符号翻转置换检验给出 p 值；多组比较使用 Holm-Bonferroni 校正。
- **统计功效**：`docs/statistical_power.md` 给出最小可达 p（k 个聚类为 `2/2^k`）及近似功效模拟。在保守独立回合假设下，6 个聚类几乎无法检出 25 个百分点内差异，12 个聚类对 20–25 个百分点差异有中等功效，24–48 个聚类才能以约 80% 功效稳定检出 15–20 个百分点差异。

## 4. 实测结果摘要

### 4.1 低维控制基准（840 回合）

3 个对象 × PID/LQR × 28 工况 × 5 种子，纯 CPU 可复现。标称工况全部成功；50–100 ms 动作延迟即可使默认整定失效（例如双积分器 PID/LQR 1 步延迟 100%，2 步延迟 0%）。完整见 `docs/showcase/control_demo/`。

### 4.2 世界模型：MuJoCo 倒立摆与 Hopper

- 倒立摆：5 模型动力学集成（7680 条转移，val_loss 0.00139）；`WorldModelPolicy` 在学到的动力学模型内用 32 步可微 rollout 训练，标称 5/5 成功（RMSE 0.045、能耗 96.2），1 步延迟与质量 0.9–1.1 倍均 100%，但观测/动作噪声下不如 LQR。CEM/MPC 调参后正式 13 工况对比仍为 0/5 标称成功，保留为实验性。
- Hopper：SAC 策略（120k 步，约 709 秒训练）；12,000 条转移训练 5 模型集成（val_loss 0.00139867，8.65 秒）。世界模型标称 NMSE 从 h=1 的 0.0015 增至 h=20 的 0.1222；2 步动作延迟下 h=20 达 1.4052。策略平均生存步数由标称 191.8 降至延迟 2 步的 151.2，平均回报由 544.1 降至 431.4；质量 0.9/1.1 倍影响较小。当前策略均在 1000 步内因健康条件终止（fall_rate=1.0），因此 survival steps 更有区分度。

### 4.3 VLA 全量 Spatial（SmolVLA，210 回合）

LIBERO Spatial 全部 10 任务 × 3 初始状态 × 7 条件：clean 24/30（80.0%）；blur/双相机黑屏/无关指令均 0/30；50% 遮挡 1/30；5 步延迟 4/30；语言劫持 14/30。逐任务差异显著（clean 下任务 2/3/4/6/7 为 3/3，任务 9 为 1/3）。

### 4.4 统一动作分块 + 扩展样本（Spatial/Goal，每条件 n=12）

三个模型统一 `action_steps=10`，每套件 3 任务 × 4 初始状态 × 5 条件 = 60 回合/模型：

| 模型 | Spatial（clean / 平均扰动 / 保持率） | Goal（clean / 平均扰动 / 保持率） |
|---|---|---|
| SmolVLA base | 100.0% / 18.8% / 0.188 | 100.0% / 18.8% / 0.188 |
| SmolVLA-Plus | 91.7% / 27.1% / 0.295 | 100.0% / 41.7% / 0.417 |
| pi0 微调 | 66.7% / 47.9% / 0.719 | 83.3% / 47.9% / 0.575 |

12 聚类配对检验（6 组 family，含 Holm 校正）：Goal base vs Plus −18.3 pts（原始 p=0.0075，Holm p=0.045）；base vs pi0 −20.0 pts（p=0.014，Holm p=0.070）；Plus vs pi0 −1.7 pts（p=1.000）。Spatial 三组原始 p=0.545/0.079/0.283，校正后均不显著。结果说明统一动作分块与扩大样本后 Goal 信号更稳定，但 Spatial 与 Object/Long-10 仍不足以支撑普适结论。

### 4.5 复合扰动与黑盒自适应补丁试点（Goal，n=6/条件）

| 模型 | clean | 复合视觉+动作 | 复合传感器+语言 | 自适应视觉补丁 |
|---|---:|---:|---:|---:|
| SmolVLA base | 6/6 | 3/6 | 0/6 | 3/6 |
| SmolVLA-Plus | 6/6 | 3/6 | 0/6 | 6/6 |
| pi0 微调 | 5/6 | 4/6 | 2/6 | 5/6 |

复合传感器+语言对两个 SmolVLA 检查点造成 0/6；12 查询黑盒自适应补丁在 base 上降到 3/6，但 Plus 6/6、π0 5/6，说明有限预算攻击效果依模型而异。

## 5. 可复现性与产物

- 代码：`src/rl_controlbench/`；测试：81 项 pytest；CI 覆盖 Python 3.10/3.12 核心测试、可选 RL/Web/MuJoCo 测试，以及文档链接/JSON/泄漏检查。
- 配置：`configs/` 与包内 `templates/`（`rlcb init-config` 导出）；模型检查点：`models/`；所有展示结果在 `docs/showcase/`，含逐回合 CSV、配置和自包含 HTML。
- 版本发布：v1.1.0 GitHub Release 附 wheel/sdist；在线页面由 GitHub Pages 托管。PyPI 尚未上传（见 `docs/publishing.md`）。

## 6. 局限与安全声明

- VLA 结果限于仿真 LIBERO，主要覆盖 3 个任务 × 2–4 个初始状态；Object/Long-10 仍 n=6；不同检查点的训练数据、规模与动作分块不同。
- 自适应补丁与复合扰动为有限预算/参数试点，不构成最强对抗攻击；未做防御训练对比。
- 世界模型覆盖倒立摆与 Hopper 预测，但 Hopper 尚无模型内策略/MPC，未接入人形或四足控制策略；CEM/MPC 仍为实验性。
- 平台只是评测基础设施，不是安全认证；不应直接用于真实机器人/安全关键系统上线决策。详见 `docs/safety_card.md`。
- 尚无外部真实用户/PR、未正式上传 PyPI；这两项与更大样本确认实验是后续提高可信度和采用率的关键。

## 7. 结论

RL-ControlBench v1.1.0 已形成一个覆盖经典控制、RL、世界模型与具身 VLA 的可运行鲁棒性评测平台，并通过评分卡、聚类配对统计、Holm 校正、功效分析与多套件评测把“模型是否鲁棒”转化为可审计的证据。下一阶段应优先扩大确认性样本、补充更强自适应攻击/防御与足式控制策略，同时获取真实用户反馈并完成 PyPI/社区发布。
