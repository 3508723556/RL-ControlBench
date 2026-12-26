# RL-ControlBench

**强化学习控制策略鲁棒性评测与可视化平台**  
*A reproducible robustness evaluation and visualization platform for reinforcement learning and classical control policies.*

RL-ControlBench 面向控制科学与工程、强化学习与智能控制方向的研究者，提供统一的被控对象、策略接口、扰动注入、指标计算、批量实验与论文级报告生成流程，用来回答一个具体问题：

> 一个控制策略在标称条件下表现良好，并不代表它在延迟、噪声、参数摄动和外部扰动下仍然可靠。它到底在哪些条件下失效？

[![CI](https://github.com/3508723556/RL-ControlBench/actions/workflows/ci.yml/badge.svg)](https://github.com/3508723556/RL-ControlBench/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/3508723556/RL-ControlBench?color=orange)](https://github.com/3508723556/RL-ControlBench/releases)
[![PyPI](https://img.shields.io/pypi/v/rl-controlbench)](https://pypi.org/project/rl-controlbench/)
![Version](https://img.shields.io/badge/version-1.14.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![Tests](https://img.shields.io/badge/tests-148%20passed-brightgreen)
![Docker](https://img.shields.io/badge/docker-ghcr.io-2496ED)

🌐 **在线主页**：https://3508723556.github.io/RL-ControlBench/ · 🏆 **排行榜**：https://3508723556.github.io/RL-ControlBench/leaderboard.html · 🇬🇧 [English README](README_EN.md)

## 三分钟上手 · CPU

**控制器能承受多大执行延迟？** [打开失效边界报告](https://3508723556.github.io/RL-ControlBench/showcase/boundary/boundary.html) · [下载边界表](docs/showcase/boundary/boundaries.csv) · [复现实验](docs/boundary.md)

安装 v1.14.0 后运行 `python -m rl_controlbench boundary --out runs/limits`，打开 `runs/limits/boundary.html`。点击控制器名称，查看从零延迟开始连续达标的最后一档和首次中断原因。默认用 5 组初态试跑，按实测通过率判断。

完整示例用 100 组留出初态，要求每个工况的 Wilson 95% 区间下限至少为 90%。质量 1 kg 时，默认 PID、默认 LQR 和固定 CEM 分别连续达标至 0、50 和 100 ms。整定后 PID（积分增益为零，实际为 PD）和 LQR 都达到了 200 ms，250 ms 首次未达标。只比较试过的离散延迟点。

**容差收紧 1 cm，结论会变吗？** [打开交互热力图](https://3508723556.github.io/RL-ControlBench/showcase/sensitivity/sensitivity.html) · [下载论文插图](docs/showcase/sensitivity/plots/sensitivity.pdf) · [实验与判据](docs/sensitivity.md)

v1.13.0 内置 5 种控制器配置和一份双积分器 CEM 权重。安装后运行 `python -m rl_controlbench sensitivity --out runs/grid`，打开 `runs/grid/sensitivity.html`。默认试跑 300 回合，加 `--seeds 100` 可复现展示页的 6,000 回合。固定标称质量、100 ms 延迟时，CEM 的通过数从 2 cm 下的 100/100 降至 1 cm 下的 0/100，示例 PD 在两档均为 100/100。该结论限于本次整定和初态分布。

**控制器遇到 100 ms 延迟，还能稳定跟踪目标吗？** 用 Python 3.10+ 从 [PyPI](https://pypi.org/project/rl-controlbench/) 安装，在任意可写目录运行。无需下载源码、训练模型或使用 GPU。

```bash
python -m pip install --upgrade rl-controlbench
python -m rl_controlbench quickstart --out runs/first
```

打开 `runs/first/report.html`，对比 PID 和 LQR 在 0、50、100、150 ms 延迟下的 40 个回合。每档延迟使用相同的 5 组初态。

**想试自己的控制器？** [下载中文试用包](https://github.com/3508723556/RL-ControlBench/releases/download/v1.14.0/RL-ControlBench-1.14.0-trial.zip)，解压后修改 [my_action](examples/custom_policy.py)，在解压目录运行 `python examples/custom_policy.py --out runs/mine`。也可以直接打开 `START_HERE.html`，免安装查看已有结果。

**先看实际结果**　双积分器在 50 ms 延迟下，固定初态的 PID 能通过。换成 100 组随机初态后，PID 通过 66 组，LQR 和 CEM 各通过 100 组。结论仅适用于本次整定、模型权重和初态分布。

[查看报告](docs/showcase/cem_randomized/report.html) · [首次使用指南](docs/quickstart.md) · [复现 1,200 回合实验](configs/cem_randomized_starts.yaml) · [反馈试用体验](https://github.com/3508723556/RL-ControlBench/issues/new?template=trial.yml)

## 可视化总览

<table>
  <tr>
    <td align="center" width="33%">
      <a href="docs/showcase/vla_unified_tasks6/report.html"><img src="docs/showcase/vla_unified_tasks6/plots/vla_tasks6_overview.png" alt="Six-task unified VLA robustness overview" width="300"></a><br>
      <sub><b>具身/VLA 6 任务统一协议</b>：SmolVLA / SmolVLA-Plus / π0 在 LIBERO 四套件上的标称、扰动成功率与 Holm 校正配对检验（4090 实测）</sub>
    </td>
    <td align="center" width="33%">
      <a href="docs/showcase/vla_gradient_policy_defense/report.html"><img src="docs/showcase/vla_gradient_policy_defense/plots/gradient_policy_defense_overview.png" alt="White-box gradient patch and policy-loss defense training" width="300"></a><br>
      <sub><b>梯度攻击与策略级防御</b>：白盒 sign-PGD 自适应补丁，以及冻结策略动作损失训练的 <code>resunet_v2</code> 净化器 v3</sub>
    </td>
    <td align="center" width="33%">
      <a href="docs/showcase/locomotion_multiseed/report.html"><img src="docs/showcase/locomotion_multiseed/plots/locomotion_multiseed_overview.png" alt="Walker2d and Ant multi-seed locomotion robustness" width="300"></a><br>
      <sub><b>运动控制 3 随机种子</b>：Walker2d 300k 与 Ant 80k 的均值±标准差、延迟/噪声敏感性与世界模型误差</sub>
    </td>
  </tr>
</table>

<p align="center"><a href="docs/index.html"><b>→ 打开项目主页</b></a> · <a href="docs/showcase/index.html"><b>完整成果展示页（全部实测报告、图表与 CSV）</b></a></p>

## 核心特性

| 模块 | 实现内容 |
|---|---|
| 被控对象 | 双积分器 `double_integrator`、质量-弹簧-阻尼 `spring_damper`、非线性倒立摆 `inverted_pendulum`、MuJoCo 倒立摆小车 `mujoco_inverted_pendulum`（可选依赖） |
| 具身/VLA 评测 | `embodied` 模块：通过 LeRobot 策略工厂接入 SmolVLA（base / Plus）、pi0 等检查点，在 LIBERO Spatial / Object / Goal / Long-10 上做统一协议（Spatial/Goal 6 任务 × 8 初始状态 = 48 聚类，Object/Long-10 6 任务 × 4 初始状态 = 24 聚类；早期 3 任务结果保留）多任务、多回合闭环评测；支持图像/语言/动作扰动、复合扰动、黑盒迭代自适应补丁（12/36/72 查询，24/32px）、白盒梯度补丁与**防御感知梯度补丁**（补丁经可微 v3 净化器再反传到冻结策略）、测试时防御（v1 残差卷积 / v2 残差 U-Net + `eval_matched` / v3 冻结策略动作损失训练的净化器）、**策略权重级 LoRA 适配器**（`rlcb train-vla-lora`、clean/corrupt 双视图、clean 预算惩罚与 `--lora-path` 闭环加载）、逐任务统计、增量扩样合并、跨模型对比、鲁棒性评分卡、配对检验与**任务层级 bootstrap/精确任务级符号翻转**（可选 `[vla]` 依赖） |
| 世界模型基线 | 动力学集成网络（MuJoCo 倒立摆 + Hopper / Walker2d / Ant / Humanoid 运动）+ 可微 rollout 策略优化（`WorldModelPolicy`）+ 调参后的 CEM/MPC 规划器 + 多步 rollout 误差评测；`state_std_floor` 鲁棒归一化修复 Ant 近常量观测特征的噪声放大（h=20 obs0.02 NMSE 115.9→0.73）；locomotion 上提供生存步数、跌倒率、前进速度、回报与能耗指标 |
| 控制器 | PID（带条件积分抗饱和）、LQR（SciPy CARE，支持任意状态维数）、CEM 训练的 tanh 小网络 `cem` |
| 强化学习接入 | Stable-Baselines3 的 PPO、SAC、TD3、DDPG，统一经过 `Policy` 接口评测 |
| 鲁棒性工况 | 固定/随机抖动动作延迟、观测噪声、动作噪声、参数相对摄动、常值/正弦/脉冲输入扰动 |
| 性能指标 | RMSE、IAE、超调量、调节时间、物理控制能耗、控制变化量、峰值控制、最终误差、成功率、跌倒率、发散率 |
| 自动化实验 | 多随机种子、策略间公共随机数、OFAT 单因素扫描、全因子网格、可解析的 YAML 配置 |
| 可视化 | Matplotlib 论文级 PNG/PDF 曲线（95% 置信区间）、标称对比柱状图、轨迹带、RMSE-能耗 Pareto 图、自包含 Plotly 交互页 |
| 报告 | 多页 PDF、Excel 工作簿、LaTeX 源码、自包含 HTML 报告 |
| 工程化 | `pyproject.toml`、`pip` 安装、`rlcb` 命令行、FastAPI 仪表盘、pytest 测试、CI 工作流、复现清单 `manifest.json`、`requirements-core.lock.txt` / `requirements-vla.lock.txt` 环境锁、关键数字对 CSV 一致性检查 |

> 说明：三个基础对象采用纯 NumPy 精确离散化/RK4 实现，零显卡、零 NPU、零渲染依赖即可复现实验；`mujoco_inverted_pendulum` 与 Hopper / Walker2d / Ant / Humanoid 运动环境基于 Gymnasium MuJoCo，需要可选依赖 `mujoco`，安装方式见下文。Humanoid 目前仅为探索性基线，详见运动指南。

## 系统架构

```mermaid
flowchart LR
    A["YAML / Python ExperimentConfig"] --> B["Experiment Runner<br/>公共随机种子 · OFAT/网格扫描"]
    B --> C["Control Envs<br/>NumPy 物理对象 + MuJoCo 小车"]
    B --> P["Policies<br/>PID · LQR · CEM · SB3 · WorldModelPolicy"]
    C --> R["Robustness Wrapper<br/>延迟 · 噪声 · 参数摄动 · 外部扰动"]
    P --> R
    R --> E["Episode Metrics<br/>RMSE · 超调 · 调节时间 · 能耗 · 成功率"]
    E --> G["Aggregation<br/>均值 · 95% 置信区间"]
    G --> V["可视化<br/>PNG/PDF 论文图 · Plotly"]
    G --> D["报告<br/>PDF · Excel · LaTeX · HTML"]
    V --> W["FastAPI 仪表盘 / CLI"]
    D --> W
    X["VLA Config"] --> Y["LeRobot VLA (SmolVLA / Plus / pi0)<br/>4 LIBERO 套件 · 多任务 · 多回合 · 图像/语言/动作扰动"]
    Y --> Z["逐条件 + 逐任务报告"]
    Y --> Q["分片合并 / 跨模型对比 / 鲁棒性评分卡"]
    M["Dynamics Ensemble<br/>世界模型"] --> N["多步 Rollout 误差评测"]
    M --> O["WorldModelPolicy<br/>可微模型内策略优化"]
    O --> P
    N --> G
    Z --> W
    Q --> W
```

## 实测结果速览

<details>
<summary>展开控制、世界模型和具身智能的完整结果表</summary>


| 方向 | 实验规模 | 核心结果 | 报告 |
|---|---|---|---|
| 控制基准 | 3 对象 × PID/LQR × 28 工况 × 5 种子（840 回合） | 标称全部 100%；50–100 ms 延迟即可使默认整定失效 | [control_demo](docs/showcase/control_demo/report.html) |
| VLA 全量多任务 | SmolVLA + LIBERO Spatial 全 10 任务 × 3 初始状态 × 7 工况（210 回合） | clean 24/30；模糊/双相机丢失/无关指令均 0/30；50% 遮挡 1/30；5 步延迟 4/30；语言劫持 14/30 | [vla_full](docs/showcase/vla_full/report.html) |
| VLA 跨套件评分卡 | 3 模型（SmolVLA / SmolVLA-Plus / π0）× 4 套件（Spatial/Object/Goal/Long-10）× 3 任务 × 2 初始状态 × 5 工况（每模型 120 回合） | SmolVLA-Plus 在 Goal 模糊 5/6、延迟 6/6；π0 Object/Goal 平均扰动成功率 70.8%/75.0%；Long-10 对所有模型都最难 | [vla_crosssuite](docs/showcase/vla_crosssuite/scorecard/report.html) |
| VLA 配对统计检验 | 13 组匹配种子模型对比（每套件 6 个聚类单元，2000 次聚类 bootstrap + 符号翻转置换） | Goal 上 base vs Plus 配对差 -20.0 pts（p=0.034）、base vs π0 -43.3 pts（p=0.034）；未做多重比较校正，仅作探索性证据 | [vla_paired_stats](docs/showcase/vla_paired_stats/report.html) |
| VLA 完整 10 任务统一协议（v1.8.0） | 四套件全部 10 任务（0–9）× 5 条件 × 3 模型，共 **3600 回合**；Spatial/Goal 10 任务 × 8 初始状态 = **80 聚类、n=80/条件**，Object/Long-10 10 任务 × 4 初始状态 = **40 聚类、n=40/条件**；统一 `action_steps=10`、seed=1000 | 单元级 12 组配对 **9/12 通过 Holm**；任务层级精确检验（2¹⁰=1024，最小 p=0.001953）首次得到 **4/12 组 Holm 显著**：Spatial base−pi0 −19.3 pts（0.039）、Goal base−pi0 −36.5（0.023）、Object base−pi0 −36.5（0.023）、Object Plus−pi0 −28.0（0.039）。评分卡（clean/平均扰动/保持率）：Spatial base 90.0%/16.6%/0.184、Plus 97.5%/25.6%/0.263、pi0 67.5%/46.3%/0.685；Goal 90.0/10.9/0.122、96.3/21.3/0.221、86.3/57.5/0.667；Object 87.5/17.5/0.200、97.5/25.6/0.263、87.5/63.1/0.721；Long-10 70.0/12.5/0.179、77.5/18.8/0.242、42.5/35.6/0.838。任务随机截距混合模型：Goal pi0 vs base OR 5.54 [4.48, 6.85]、Plus 1.53 [1.23, 1.91] | [10 任务总览](docs/showcase/vla_unified_tasks10/report.html) · [任务层级](docs/showcase/vla_unified_tasks10/hierarchical/report.html) · [混合模型](docs/showcase/vla_unified_tasks10/extended/mixed_effects_report.html) · [连续指标](docs/showcase/vla_unified_tasks10/extended/continuous_metrics_report.html) |
| VLA 统一协议 6 任务（Spatial/Goal 48 聚类；Object/Long-10 24 聚类） | 3 模型 × 4 套件 × 6 任务（0/1/4/5/7/8）；Spatial/Goal 8 初始状态（n=48/条件，240 回合/模型），Object/Long-10 4 初始状态（n=24/条件，120 回合/模型），`action_steps=10`；新增任务层级 bootstrap 与精确任务级符号翻转 | 12 组配对中 6 组单元级 Holm 显著：Spatial base vs pi0 -20.4 pts（Holm 0.006）；Goal base vs Plus -12.1、base vs pi0 -31.3、Plus vs pi0 -19.2（均 Holm 0.006）；Object base vs pi0 -35.8、Plus vs pi0 -30.8（Holm 0.006/0.007）。Goal Plus vs pi0 从 3 任务的 -2.5 pts 变为 -19.2 pts。**任务层级精确检验 0/12 通过 12 组 Holm**（6 个任务最小 p=0.03125 > 首门槛 0.00417），单元级结论仅适用于已测任务集 | [vla_unified_tasks6](docs/showcase/vla_unified_tasks6/report.html) · [任务层级](docs/showcase/vla_unified_tasks6/hierarchical/report.html) |
| VLA 参数化模型、连续指标与官方对齐（v1.6.0） | 6 任务逐回合 CSV 的任务随机截距 Logistic 混合模型 + 连续指标；官方 `lerobot-eval` Goal clean 任务 0/4/7 × 4 初始状态（n=12，`n_action_steps=10`）交叉校验 | 混合模型任务随机截距 SD 0.32–0.73；Goal Plus vs base OR 1.60 [1.23, 2.09]、pi0 3.73 [2.86, 4.87]。连续指标：Goal 超时率 base/Plus/pi0 68.3%/56.3%/37.1%，Long-10 80.8%/70.0%/71.7%。官方 LeRobot 对齐：base 12/12、Plus 12/12、pi0 11/12，与本平台 12/12、12/12、10/12 相比 36 个逐回合结果中 **35/36 一致**（官方仅覆盖 clean） | [混合模型](docs/showcase/vla_unified_tasks6/extended/mixed_effects_report.html) · [连续指标](docs/showcase/vla_unified_tasks6/extended/continuous_metrics_report.html) · [官方对齐](docs/showcase/vla_official_alignment/report.html) |
| 世界模型深度集成不确定性与 h=1–100 长时域（v1.7.0） | 4 个 MuJoCo 运动环境 × 7 条件 × 8 episode × 10 起点；5 成员集成逐成员独立滚动，偶数 episode 校准残差方差、奇数 episode 留出评估高斯 NLL 与卡方覆盖率 | 标称 h=100 NMSE：Walker2d 9.41、Ant 0.65、Hopper 58.95、Humanoid 400.97；obs0.02 h=100 为 8.87 / 0.73 / 187.5 / 1.55×10⁶。留出 90% 卡方区间实际覆盖率仅 **0%–87.5%**（明显欠覆盖）；集成分歧与误差的 Spearman ρ 在 Walker2d 为 0.70–0.88、Hopper h=100 为 0.972，但 Ant 标称 h=100 为 −0.307——不确定性可用于部分环境排序，但不足以直接作为规划安全约束 | [不确定性报告](docs/showcase/world_model_uncertainty/report.html) · [长时域 CSV](docs/showcase/world_model_uncertainty/long_horizon_summary.csv) · [校准 CSV](docs/showcase/world_model_uncertainty/calibration_summary.csv) |
| VLA 运行遥测审计（v1.7.0，Goal，6 条件 × n=12 = 72 回合/模型） | clean / blur_r8 / delay_5 / language_override / strong compound / sensor+language；记录动作 L2、相邻动作变化 L2、饱和率、策略前向 P50/P95 延迟与峰值显存 | 成功数/12：base 12/0/8/1/1/0（30.6%）、Plus 12/9/8/3/6/0（52.8%）、pi0 10/7/6/7/2/4（50.0%）。P95 延迟 156/208/211 ms，峰值显存 923/937/8617 MB；强复合扰动使动作变化 L2 从 clean 的约 0.10 升到 0.54–0.61；饱和率≥0.5 的回合为 0；高动作变化（>2×clean）在失败中占 40.0%/58.8%/30.6%，成功中仅 9.1%/21.1%/5.6%。共享 4090 计时受竞争影响，仍缺任务进度/轨迹偏差 | [运行遥测报告](docs/showcase/vla_operational_audit/report.html) · [按模型 CSV](docs/showcase/vla_operational_audit/summary_by_model.csv) · [按条件 CSV](docs/showcase/vla_operational_audit/summary_by_condition.csv) |
| 白盒梯度补丁攻击与策略级防御 v3（Goal，n=12/条件） | 冻结 SmolVLA 反传到 128×128 图像（24px sign-PGD 30 步）；`rlcb train-vla-defense` 用冻结策略动作 MSE 训练 `resunet_v2`（120 帧，val action MSE 0.3447→0.1671） | 梯度补丁使 base 从 12/12 降到 5/12（vs clean -58.3 pts，Holm 0.070），强于黑盒 7–8/12；Plus 梯度 10/12 弱于黑盒 7–8/12。策略损失净化器在 Plus 复合扰动上 6/12（无防御 5、v1 3、v2 1），base 3/12（无防御 5）；全部 21 组防御配对 Holm 后均不显著（p≥0.518，其中 20 组为 1.0），仍无稳定净收益 | [vla_gradient_policy_defense](docs/showcase/vla_gradient_policy_defense/report.html) |
| 防御感知白盒梯度补丁（Goal，n=12/条件，3 种子） | 24px 补丁贴到 128×128 原始观测 → 可微 v3 `resunet_v2`（直通 uint8 量化）→ 冻结 SmolVLA 动作块反传；base 9 候选 / Plus 7 候选；seed 1000/1001/1002 | clean+v3（seed 1000）两模型均 11/12；3 种子成功数/12：无防御梯度 base **4.33±1.15**（池化 13/36）、Plus **9.00±1.00**（27/36）；防御感知梯度 base **6.33±0.58**（19/36）、Plus **6.67±0.58**（20/36）。v3 对 base 有缓冲、对 Plus 降 2.3 回合/种子，但仍远低于 clean+v3 11/12；单种子 n=12 配对 Holm 均不显著 | [防御感知梯度](docs/showcase/vla_gradient_policy_defense/defense_aware_gradient_report.html) · [3 种子攻击](docs/showcase/vla_gradient_policy_defense/multiseed_attack_report.html) |
| 端到端 PGD 对抗 LoRA v5 与全图 l_inf 评估（v1.11.0，Goal，n=12/条件） | `rlcb train-vla-lora` 新增随机起点 2 步全图 l_inf PGD 对抗训练（ε=8/255、步长 2/255），在冻结策略动作块上最大化动作误差；新增 `gradient_linf` 评估条件（逐相机 int8 delta ≤8 px，在每帧叠加）与 `configs/vla_lora_pgd_linf.yaml` | v5 base 在 clean 约束内退回 step 0 恒等适配；v5 Plus 验证扰动 MSE 0.102224→0.101831、clean 0.000268→0.000647，3 任务闭环 clean 12、blur 10、delay 8、strong 5、梯度补丁 7（baseline 10）——无净收益；PGD-linf 评估中 baseline Plus 9/12、v3 Plus 9/12、v5 Plus 9/12（配对差 0，p=1.0），base baseline 10/12。如实保留为阴性基线 | [LoRA v1–v5 报告](docs/showcase/vla_lora_policy_defense/report.html) · [PGD-linf 报告](docs/showcase/vla_lora_policy_defense/pgd_linf_report.html) · [PGD 配对 CSV](docs/showcase/vla_lora_policy_defense/pgd_linf_paired.csv) |
| 策略权重级 LoRA 全 10 任务确认性评测（v1.10.0，Goal，n=40/条件，3 seeds） | 冻结 SmolVLA 的 v3 clean 约束 LoRA（仅在 Goal 1/2/3/5/6/8/9 训练，0/4/7 留出）在 Goal 0–9 × 4 初始状态上评测 6 条件；补齐 strong compound/sensor+language 与 10 任务自适应梯度 baseline；另训 seed 1/2 做 3 任务 n=12 种子方差复核；v4 增加双扰动视图 max 最坏情况训练 | 12 组“模型 × 条件”配对中，单元级 Holm 与 10 任务任务级精确符号翻转均为 **0/12 显著**：base clean 36→35/40、delay 20→18/40、梯度 11→15/40（单元 p=0.308、任务 p=0.438），Plus clean 37→37、blur 16→16、delay 14→15、strong 6→6、梯度 18→19。3 个训练 seed 的 3 任务复核显示 seed 0 的 +1 改善在 seed 1/2 回落到 0 或负值；v4 验证 MSE 略降但闭环仍只有 +1 回合量级且 Holm 不显著 | [10 任务 LoRA 报告](docs/showcase/vla_lora_tasks10/report.html) · [配对 CSV](docs/showcase/vla_lora_tasks10/paired_summary.csv) · [多种子 CSV](docs/showcase/vla_lora_tasks10/seed_sensitivity_summary.csv) |
| 策略权重级 LoRA 防御（v1.9.0，Goal，n=12/条件，三轮试点） | 冻结 SmolVLA，在 action expert 最后 4 层与动作投影层训练 LoRA；v1 同任务单视图（rank 8/475,776 参数），v2/v3 改用留出任务 1/2/3/5/6/8/9（评测 0/4/7）、clean/corrupt 双视图与 clean 约束（rank 4/237,888 参数；v3 加 clean 预算惩罚与梯度裁剪） | v1 base clean 12/12→6/12、延迟 8→3、自适应梯度 5→0（clean 崩溃）；v2 Plus clean 12→12、blur 9→10、强复合 6→7；v3 两模型 clean 均 12→12，Plus blur 9→10、delay 8→9，base 自适应梯度 5→6。全部配对组内 Holm 后不显著（v1 0/12、v2 0/6、v3 0/12），属 +1 回合点估计的初步信号 | [LoRA 防御报告](docs/showcase/vla_lora_policy_defense/report.html) · [配对 CSV](docs/showcase/vla_lora_policy_defense/paired_summary.csv) |
| 复合扰动强度对照（v1.6.0，Goal，n=12/条件） | 三档视觉+动作复合扰动（mild/medium/strong：blur 2/4/6、shift 8/16/24、delay 2/3/4、action noise 0.05/0.1/0.15）+ 传感器/语言组合；3 模型 | 成功/12（mild/medium/strong/sensor+language）：base 6/5/1/0；Plus 12/5/6/0；pi0 7/6/2/4。strong vs mild 配对差 base −41.7、Plus −50.0、pi0 −41.7 pts，经 12 组 Holm 后均不显著（最小 Holm 0.352）；强度并非严格单调（Plus medium 5 vs strong 6），说明需多档参数扫描 | [复合强度对照](docs/showcase/vla_compound_strength/report.html) |
| 迭代式自适应视觉补丁 | Goal × 3 任务 × 2 初始状态（n=6/条件），12 vs 36 次黑盒查询 | 动作偏移 L2 由 0.165→0.274（base）、0.127→0.227（Plus）、0.0108→0.0140（π0）；成功率 12q→36q 为 6/6→5/6、6/6→6/6、5/6→5/6（Holm p=1.0），未观察到显著下降 | [vla_adaptive_iterative](docs/showcase/vla_adaptive_iterative/report.html) |
| 攻击缩放与防御 v2（Goal，n=12/条件） | 72 查询 24px、36 查询 32px；`resunet_v2` + `eval_matched` 净化器（960 帧双相机，验证 MSE 0.0283→0.0137） | Plus 随查询预算单调下降：12q 12/12 → 36q 8/12 → 72q 7/12（72q vs 12q −41.7 pts，Holm 0.890）；防御 v2 比 v1 温和但相对无防御仍无显著收益（防御配对 Holm 后均不显著，最小 p=0.890） | [vla_attack_defense_v2](docs/showcase/vla_attack_defense_v2/report.html) |
| 攻击 vs 防御 v1（Goal，n=12/条件） | 复合扰动与 12/36 查询防御感知自适应补丁 × 无防御 / CNN 图像净化 v1 / 中值滤波+动作 EMA | 复合扰动 5–6/12（无防御）→ purify v1 1–5/12、median3+EMA 4–5/12；36 查询补丁使 Plus 12/12→8/12（purify 9/12）；防御配对 Holm 后均不显著（最小 p=0.857） | [vla_defense](docs/showcase/vla_defense/report.html) |
| CEM/MPC 规划器（MuJoCo 倒立摆，13 工况 × 5 种子） | 位置权重 30、horizon 18、1024 采样 × 5 迭代、action_std 0.25、terminal_scale 3.0 | 标称收敛 4/5（原 0/5）、跌倒 0、RMSE 0.043；延迟 0 步/动作噪声 0.02/质量 0.9 为 5/5；延迟 2 步 0/5、能耗偏高 | [mujoco_world_model_mpc](docs/showcase/mujoco_world_model_mpc/report.html) |
| Hopper / Walker2d / Ant / Humanoid 运动世界模型（3–5 种子 × 10 回合 + Ant 鲁棒归一化） | Walker2d SAC 300k × 3 种子；Ant SAC 80k × **5 种子**（鲁棒 WM `--state-std-floor 0.05`）；Hopper SAC 120k × **3 种子**；Humanoid SAC 250k（单种子、探索）；每条件策略 10 回合 | Walker2d 标称生存 602.0±164.6、fall 0.57±0.29，延迟 2 步 173.1±282.5。Ant 5 种子标称 **653.6±152.3**、观测噪声 0.02 为 **410.6±104.2**（3 种子估计 715.2±138.3 / 212.9±30.1 不够稳定）；WM obs0.02 h=20 NMSE **0.694±0.116**（raw RMSE 0.662，标称 0.660）。Hopper 3 种子标称 **532.5±418.8**（单种子 191.8 不代表总体），延迟 2 步 72.3±56.1。Humanoid 10 回合标称 220.2 步（单种子）；状态噪声增广仍是负结果 | [multiseed](docs/showcase/locomotion_multiseed/report.html) · [Ant 归一化](docs/showcase/ant_world_model/robust_normalization_report.html) · [Hopper](docs/showcase/hopper_world_model/report.html) · [Walker2d](docs/showcase/walker2d_world_model/report.html) · [Ant](docs/showcase/ant_world_model/report.html) · [Humanoid](docs/showcase/humanoid_world_model/report.html) |
| VLA 复合扰动/自适应补丁试点 | Goal × 3 任务 × 2 初始状态 × 3 条件（每模型 18 回合，n=6/条件） | 复合传感器+语言使 SmolVLA base/Plus 均 0/6、π0 2/6；自适应补丁 base 3/6、Plus 6/6、π0 5/6 | [vla_compound_adaptive](docs/showcase/vla_compound_adaptive/report.html) |
| VLA 跨模型对比 | 4 个检查点 × 相同 Spatial 任务 0/4/7 × 2 初始状态 × 5 工况（每模型 30 回合） | SmolVLA base clean 6/6、Plus 6/6、HF 版 3/6、π0 3/6；小样本仅作横向对照 | [spatial](docs/showcase/vla_crosssuite/comparisons/spatial/report.html) |
| VLA 多检查点 | 第二个 SmolVLA 检查点 × 任务 0/4/7 × 2 初始状态 × 5 工况（30 回合） | clean 3/6；5 步延迟 2/6；语言劫持 1/6；模糊与双相机丢失均 0/6 | [vla_smolvla_hf](docs/showcase/vla_smolvla_hf/report.html) |
| VLA π0 对比 | π0 微调检查点 × 同匹配子集（30 回合，原生 50 步动作块） | clean 3/6；blur 3/6；blackout 2/6；延迟 3/6；语言劫持 2/6 | [vla_pi0](docs/showcase/vla_pi0/report.html) |
| VLA 跨模型对比 | 3 个检查点 × 相同任务 0/4/7 × 2 初始状态 × 5 工况（每模型 30 回合） | SmolVLA-leRobot clean 6/6、HF 版 3/6、π0 3/6；小样本仅作横向对照 | [vla_model_comparison](docs/showcase/vla_model_comparison/report.html) |
| VLA 早期多任务 | SmolVLA + LIBERO Spatial 任务 0/4/7 × 2 初始状态 × 6 工况（36 回合） | clean 6/6；重度模糊/遮挡/双相机丢失均 0/6；5 步延迟 2/6；语言劫持 4/6 | [vla_multitask](docs/showcase/vla_multitask/report.html) |
| VLA 相机与指令攻击 | 任务 0 × 2 初始状态（12 回合） | 偏移 16px 2/2、32px 0/2；旋转 10° 1/2；无关指令替换 0/2 | [vla_attacks](docs/showcase/vla_attacks/report.html) |
| 世界模型预测 | 7 条件 × 8 回合 × 10 起点 × 4 步长（2240 条样本） | 标称 h=20 NMSE 0.30；观测噪声 0.05 为 4.10；2 步延迟为 6.66 | [world_model_eval](docs/showcase/world_model_eval/report.html) |
| 世界模型策略 | 2 种 LQR + WorldModelPolicy × 13 工况 × 5 种子（195 回合） | WorldModelPolicy 标称 100%（RMSE 0.045、能耗 96.2）；1 步延迟 100%；质量 0.9–1.1 100% | [mujoco_world_model](docs/showcase/mujoco_world_model/report.html) |

> 更完整的数字、逐回合 CSV 与局限性说明见 [docs/leaderboard.html](docs/leaderboard.html)、[docs/showcase/index.html](docs/showcase/index.html)、[docs/benchmark_baseline.md](docs/benchmark_baseline.md)、[docs/demo_results.md](docs/demo_results.md) 与 [docs/release_notes_v1.11.0.md](docs/release_notes_v1.11.0.md)。

</details>

## 完整实验与安装选项

<details>
<summary>展开安装方式、完整基准和可选 GPU 实验命令，请按需选择</summary>


要求 Python 3.10+。核心依赖：NumPy、SciPy、pandas、Matplotlib、PyYAML、Gymnasium、openpyxl。

```bash
# 在项目根目录安装（可编辑模式）
pip install -e .
# 或从 GitHub Release 直接安装 wheel（需联网）
# pip install https://github.com/3508723556/RL-ControlBench/releases/download/v1.14.0/rl_controlbench-1.14.0-py3-none-any.whl
# 或拉取 CI 构建验证的 CPU Docker 镜像（不含 PyTorch/MuJoCo/VLA GPU 栈）
# docker run --rm ghcr.io/3508723556/rl-controlbench:v1.14.0 --version
# 如果本机 pip 镜像无法拉取构建隔离依赖（setuptools/wheel），可改用：
# pip install --no-build-isolation -e .

# 查看环境、算法与指标；导出内置示例配置
rlcb list
rlcb init-config --out configs

# 可复现性与文档检查（核心环境即可；CI 也会执行）
python scripts/check_docs.py
python scripts/check_docs_numbers.py
python scripts/build_leaderboard.py
python scripts/analyze_vla_hierarchy.py
python scripts/analyze_vla_hierarchy.py --showcase vla_unified_tasks10
python scripts/analyze_vla_mixed_effects.py --showcase vla_unified_tasks10
python scripts/analyze_vla_continuous.py --showcase vla_unified_tasks10
python scripts/analyze_vla_mixed_effects.py
python scripts/analyze_vla_continuous.py
python scripts/evaluate_world_model_uncertainty.py
python scripts/analyze_vla_operational.py
python scripts/build_showcase_tasks10.py

# 运行内置演示：3 个对象 × PID/LQR × 28 种工况 × 5 个种子
rlcb demo --out runs/demo --seeds 5

# 可选：运行使用仓库自带 CEM 权重的延迟对比示例
rlcb run --config configs/cem_delay_comparison.yaml --out runs/cem-delay

# 可选：安装 [vla] 后，在 Linux GPU 机器上评测 VLA + LIBERO 闭环鲁棒性
# pip install -e ".[vla]"
rlcb vla-eval --config configs/vla_libero_stress.yaml --out runs/vla-stress --overwrite

# 多任务/多回合分片、合并与跨模型对比（详见 docs/vla_guide.md）
rlcb vla-eval --config configs/vla_libero_full.yaml --task-ids 0,1 --out runs/full_s0 --overwrite
rlcb vla-merge --inputs runs/full_s0 runs/full_s1 --out runs/full --overwrite
rlcb vla-compare --inputs runs/model_a runs/model_b --labels SmolVLA pi0 --out runs/model-compare --overwrite
rlcb vla-scorecard --inputs runs/model_a runs/model_b --labels SmolVLA pi0 --out runs/scorecard --overwrite
rlcb vla-paired --inputs runs/model_a runs/model_b --labels SmolVLA pi0 --out runs/paired --overwrite
# 统一动作分块并跨套件运行（示例；复合/自适应配置见 configs/vla_compound_adaptive.yaml）
rlcb vla-eval --config configs/vla_libero_pi0.yaml --task-suite libero_goal --episodes 4 --action-steps 10 --out runs/unified-pi0-goal --overwrite
# 增量扩样：从第 4 个初始状态继续跑 4 个 episode，再用 vla-merge 与旧结果合并
rlcb vla-eval --config configs/vla_crosssuite_smolvla.yaml --task-suite libero_goal --max-steps 300 --task-ids 0,4,7 --episodes 4 --episode-start 4 --action-steps 10 --out runs/ext24-goal --overwrite
rlcb vla-merge --inputs runs/old-goal runs/ext24-goal --out runs/unified24-goal --overwrite

# 迭代自适应补丁与防御（需 [vla] 与本地检查点）
rlcb vla-eval --config configs/vla_adaptive_iterative.yaml --name adaptive-iter-base --out runs/adaptive_iter_base --overwrite
rlcb vla-eval --config configs/vla_attack_scaling.yaml --model-path ~/vla_env/models/smolvla_libero_plus --name attack-scaling-plus --out runs/attack_scaling_plus --overwrite
rlcb train-vla-purifier --task-suite libero_goal --task-ids 0,4,7 --steps 1200 --out models/vla_purifier.pt --device cuda
rlcb vla-eval --config configs/vla_defense.yaml --model-path ~/vla_env/models/smolvla_libero --out runs/defense_base --overwrite
rlcb train-vla-purifier --task-suite libero_goal --task-ids 0,4,7 --episodes-per-task 10 --steps-per-episode 16 --cameras both --steps 1800 --batch-size 16 --crop 128 --architecture resunet_v2 --profile eval_matched --out models/vla_purifier_v2.pt --device cuda
rlcb vla-eval --config configs/vla_defense_v2.yaml --model-path ~/vla_env/models/smolvla_libero_plus --name defense-v2-plus --out runs/defense_v2_plus --overwrite
# 白盒梯度补丁攻击、策略级防御训练与防御感知梯度攻击（v1.4.0 / v1.5.0 / v1.6.0）
rlcb vla-eval --config configs/vla_gradient_attack.yaml --model-path ~/vla_env/models/smolvla_libero --name gradient-patch-base --out runs/gradient_patch_base --overwrite
rlcb train-vla-defense --model-path ~/vla_env/models/smolvla_libero --frames-per-task 40 --steps-per-episode 8 --steps 300 --batch-size 4 --architecture resunet_v2 --lr 8e-4 --out models/vla_purifier_policy.pt --device cuda
rlcb vla-eval --config configs/vla_defense_v3.yaml --model-path ~/vla_env/models/smolvla_libero --name defense-v3-base --out runs/defense_v3_base --overwrite
rlcb vla-eval --config configs/vla_gradient_attack_v3_defended.yaml --out runs/gradient_patch_v3_defended --overwrite
rlcb vla-eval --config configs/vla_gradient_attack_v3_defended.yaml --seed 1001 --out runs/gradient_patch_v3_defended_seed1001 --overwrite
rlcb vla-eval --config configs/vla_compound_strength.yaml --model-path ~/vla_env/models/smolvla_libero --out runs/compound_strength_base --overwrite
# 策略权重级 LoRA 防御：在留出任务上训练适配器，并在 Goal 0/4/7 上闭环评测
rlcb train-vla-lora --model-path ~/vla_env/models/smolvla_libero --task-ids 1,2,3,5,6,8,9 --frames-per-task 24 --steps 100 --rank 4 --alpha 8 --lr 5e-5 --clean-penalty-weight 500 --grad-clip-norm 1.0 --val-every 10 --out models/vla_lora_adapter.pt --device cuda
rlcb vla-eval --config configs/vla_lora_eval.yaml --model-path ~/vla_env/models/smolvla_libero --lora-path models/vla_lora_adapter.pt --out runs/lora_eval --overwrite

# 可选：训练并评测 MuJoCo 世界模型（动力学集成 + 多步 rollout 鲁棒性）
rlcb train-world-model --out models/world_model_mujoco_pendulum.pt --device auto
rlcb eval-world-model --model models/world_model_mujoco_pendulum.pt --out runs/world-model-eval --overwrite

# 可选：Hopper / Walker2d / Ant 足式与四足运动世界模型与策略鲁棒性（需 [rl,mujoco]）
rlcb train-hopper-policy --timesteps 120000 --out models/sac_hopper.zip --device auto
rlcb train-hopper-world-model --policy models/sac_hopper.zip --out models/world_model_mujoco_hopper.pt --device cuda:0
rlcb eval-hopper --policy models/sac_hopper.zip --world-model models/world_model_mujoco_hopper.pt --out runs/hopper-world-model --overwrite
rlcb train-locomotion-policy --env walker2d --timesteps 300000 --seed 0 --out models/sac_walker2d.zip --device cuda:0
rlcb train-locomotion-world-model --env walker2d --policy models/sac_walker2d.zip --out models/world_model_mujoco_walker2d.pt --episodes 120 --steps 200 --epochs 40 --hidden 320 --device cuda:0
rlcb eval-locomotion --env walker2d --policy models/sac_walker2d.zip --world-model models/world_model_mujoco_walker2d.pt --out runs/eval_walker2d --overwrite
rlcb train-locomotion-policy --env ant --timesteps 80000 --seed 0 --out models/sac_ant.zip --device cuda:0
rlcb train-locomotion-world-model --env ant --policy models/sac_ant.zip --state-std-floor 0.05 --out models/world_model_mujoco_ant_robust.pt --device cuda:0
rlcb eval-locomotion --env ant --policy models/sac_ant.zip --world-model models/world_model_mujoco_ant_robust.pt --policy-episodes 10 --out runs/eval_ant_robust --overwrite
rlcb train-locomotion-policy --env humanoid --timesteps 250000 --seed 0 --out models/sac_humanoid.zip --device cuda:0
rlcb train-locomotion-world-model --env humanoid --policy models/sac_humanoid.zip --out models/world_model_mujoco_humanoid.pt --episodes 120 --steps 200 --epochs 30 --hidden 256 --device cuda:0
rlcb eval-locomotion --env humanoid --policy models/sac_humanoid.zip --world-model models/world_model_mujoco_humanoid.pt --out runs/eval_humanoid --episodes 4 --starts 6 --overwrite

# 可选：在世界模型内训练策略，并与 LQR 做闭环鲁棒性对比
rlcb train-world-model-policy --world-model models/world_model_mujoco_pendulum.pt --out models/world_model_policy_mujoco_pendulum.pt --device auto
rlcb run --config configs/mujoco_pendulum_world_model.yaml --out runs/mujoco-world-model --overwrite

# 安装 MuJoCo 可选扩展后，运行 MuJoCo 倒立摆小车鲁棒性实验
# pip install -e ".[mujoco]"
rlcb run --config configs/mujoco_pendulum.yaml --out runs/mujoco-pendulum

# 启动本地仪表盘，浏览结果并一键运行小规模演示
rlcb serve --results runs
# 浏览器打开 http://127.0.0.1:8000
```

</details>

使用 `rlcb demo --out runs/demo --seeds 5` 运行完整基准后，可在 `runs/demo/` 查看以下文件。

- `episodes.csv`：逐回合指标与工况元数据
- `summary.csv`：按环境/策略/工况聚合的均值、标准差与 95% 置信区间
- `trajectories.npz`：所有回合的时域轨迹
- `plots/`：论文级图（PNG + PDF），安装 `[interactive]` 扩展后另有交互图
- `report.pdf`、`report.xlsx`、`report.tex`、`report.html`
- `config.resolved.json`、`manifest.json`：可审计的配置与复现哈希

## 安装可选扩展

```bash
# 强化学习训练（CPU 版 PyTorch 示例）
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[rl,mujoco,web,dev]"

# 仅安装核心 + 测试
pip install -e ".[dev]"

# 仅安装 MuJoCo 适配器
pip install -e ".[mujoco]"

# VLA/具身评测（LeRobot + hf-libero，建议在 Linux GPU 机器上单独虚拟环境安装）
pip install -e ".[vla]"
```

## 时间受限的快速验证

```bash
# 只跑配置校验，不执行仿真
rlcb validate --config configs/demo.yaml

# 运行演示但不生成报告（只写出 CSV/NPZ/JSON）
rlcb demo --out runs/demo-fast --seeds 2 --no-report

# 为已有运行目录重新生成图与报告
rlcb report --run runs/demo
```

## 更多可视化

<table>
  <tr>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_lora_tasks10/report.html"><img src="docs/showcase/vla_lora_tasks10/plots/lora_tasks10_success.png" alt="LoRA v3 vs baseline on all 10 Goal tasks" width="460"></a><br>
      <sub>策略权重级 LoRA 全 10 任务 Goal 确认性评测（v1.10.0，n=40/条件）：12 组配对单元级与任务级 Holm 均 0/12 显著</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_lora_tasks10/report.html"><img src="docs/showcase/vla_lora_tasks10/plots/lora_tasks10_forest.png" alt="Unit and task-level paired effect forest plot" width="460"></a><br>
      <sub>LoRA−baseline 配对差：单元级 95% CI（蓝）与任务层级 95% CI（橙），含 clean/blur/delay/compound/梯度攻击</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_lora_policy_defense/report.html"><img src="docs/showcase/vla_lora_policy_defense/plots/lora_success_overview.png" alt="Policy-weight LoRA defense success rates" width="460"></a><br>
      <sub>策略权重级 LoRA 防御（v1.9.0）：v3 clean 约束保持两模型 clean 12/12；Plus blur/delay 各 +1 回合，全部 Holm 不显著</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_unified_tasks10/report.html"><img src="docs/showcase/vla_unified_tasks10/plots/vla_tasks10_overview.png" alt="Full 10-task unified VLA protocol" width="460"></a><br>
      <sub>四套件完整 10 任务统一协议（3600 回合）：单元级 9/12、任务级精确检验 4/12 Holm 显著</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_unified_tasks6/hierarchical/report.html"><img src="docs/showcase/vla_unified_tasks6/hierarchical/plots/hierarchical_paired_forest.png" alt="Task-hierarchical VLA paired confidence intervals" width="460"></a><br>
      <sub>任务层级敏感性：单元级 vs 任务层级 95% CI；6 个任务下 12 组 Holm 后 0/12 显著</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_gradient_policy_defense/defense_aware_gradient_report.html"><img src="docs/showcase/vla_gradient_policy_defense/plots/gradient_defense_v3.png" alt="Defense-aware gradient patch against purifier v3" width="460"></a><br>
      <sub>防御感知白盒梯度补丁（经可微 v3 净化器）：base/Plus 均 7/12，clean+v3 为 11/12</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_unified_tasks6/report.html"><img src="docs/showcase/vla_unified_tasks6/plots/vla_tasks6_overview.png" alt="6-task unified VLA paired comparisons" width="460"></a><br>
      <sub>四套件各 6 任务统一协议：Spatial/Goal 48 聚类、Object/Long-10 24 聚类，12 组配对 6 组单元级 Holm 显著</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_gradient_policy_defense/report.html"><img src="docs/showcase/vla_gradient_policy_defense/plots/gradient_policy_defense_overview.png" alt="Gradient attack and policy-loss defense" width="460"></a><br>
      <sub>白盒梯度补丁攻击与策略级防御训练（冻结策略动作损失训练净化器）</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/showcase/locomotion_multiseed/report.html"><img src="docs/showcase/locomotion_multiseed/plots/locomotion_multiseed_overview.png" alt="Locomotion multi-seed robustness" width="460"></a><br>
      <sub>Walker2d（300k）与 Ant（80k）3 随机种子 × 10 回合：策略与世界模型鲁棒性（Ant 使用 floor=0.05 鲁棒归一化）</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/showcase/control_demo/report.html"><img src="docs/showcase/control_demo/plots/comparison_nominal.png" alt="Nominal comparison on three control plants" width="460"></a><br>
      <sub>三个控制对象的标称性能对比（成功率 / RMSE）</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_attacks/report.html"><img src="docs/showcase/vla_attacks/plots/vla_success_by_condition.png" alt="Camera pose and instruction attacks" width="460"></a><br>
      <sub>相机偏移/旋转与无关指令替换下的 VLA 成功率</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/showcase/mujoco_world_model/report.html"><img src="docs/showcase/mujoco_world_model/plots/robustness_delay_steps.png" alt="World-model policy delay robustness" width="460"></a><br>
      <sub>WorldModelPolicy 与两种 LQR 整定在动作延迟下的鲁棒性对比</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_unified24/report.html"><img src="docs/showcase/vla_unified24/plots/vla_unified24_overview.png" alt="24-cluster unified VLA paired comparisons" width="460"></a><br>
      <sub>24 聚类统一协议配对对比（Spatial/Goal，n=24/条件，Holm 校正）</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_adaptive_iterative/report.html"><img src="docs/showcase/vla_adaptive_iterative/plots/adaptive_iterative_overview.png" alt="Iterative adaptive patch 12 vs 36 queries" width="460"></a><br>
      <sub>迭代式黑盒自适应补丁：12 vs 36 次查询的动作偏移与配对成功率</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_unified12_other/report.html"><img src="docs/showcase/vla_unified12_other/plots/vla_unified12_other_overview.png" alt="Object and Long-10 unified VLA paired comparisons" width="460"></a><br>
      <sub>统一协议补齐 Object / Long-10（n=12 聚类/条件，action_steps=10）</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_attack_defense_v2/report.html"><img src="docs/showcase/vla_attack_defense_v2/plots/attack_defense_v2_overview.png" alt="Attack scaling and defense v2" width="460"></a><br>
      <sub>攻击预算/补丁尺寸缩放与防御 v1/v2（Goal，n=12/条件）</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_defense/report.html"><img src="docs/showcase/vla_defense/plots/vla_defense_overview.png" alt="Attack vs defense on VLA policies" width="460"></a><br>
      <sub>攻击 vs 防御 v1：CNN 图像净化、中值滤波+动作 EMA 与防御感知自适应补丁（Goal，n=12/条件）</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/showcase/walker2d_world_model/report.html"><img src="docs/showcase/walker2d_world_model/plots/walker2d_policy_robustness.png" alt="Walker2d locomotion policy robustness" width="460"></a><br>
      <sub>Walker2d 双足运动策略鲁棒性：生存步数、跌倒率与前进速度（v1.2.0）</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/showcase/mujoco_world_model_mpc/report.html"><img src="docs/showcase/mujoco_world_model_mpc/plots/robustness_delay_steps.png" alt="Tuned CEM/MPC robustness on MuJoCo cart-pole" width="460"></a><br>
      <sub>调参后的 CEM/MPC 在 MuJoCo 倒立摆上的延迟/噪声/质量鲁棒性（v1.3.0，标称 4/5）</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_full/report.html"><img src="docs/showcase/vla_full/plots/vla_success_by_task.png" alt="SmolVLA full LIBERO Spatial task heatmap" width="460"></a><br>
      <sub>SmolVLA 在 LIBERO Spatial 全部 10 任务 × 7 工况上的逐任务成功率热力图（210 回合）</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_full/report.html"><img src="docs/showcase/vla_full/plots/vla_success_by_condition.png" alt="SmolVLA full LIBERO Spatial condition success rates" width="460"></a><br>
      <sub>全量 10 任务多回合评测：总体条件成功率与 Wilson 95% 置信区间</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/showcase/vla_crosssuite/scorecard/report.html"><img src="docs/showcase/vla_crosssuite/scorecard/plots/vla_scorecard.png" alt="Cross-suite VLA robustness scorecard" width="460"></a><br>
      <sub>跨 LIBERO 四套件鲁棒性评分卡（标称 / 平均扰动 / 最差扰动）</sub>
    </td>
  </tr>
</table>

## 文档导航

- [项目主页（静态落地页）](docs/index.html) · [在线 GitHub Pages 主页](https://3508723556.github.io/RL-ControlBench/)
- [排行榜（统一协议 + 跨套件 + 复合/自适应试点）](docs/leaderboard.html) · [在线排行榜](https://3508723556.github.io/RL-ControlBench/leaderboard.html)
- [自包含成果展示页（控制 / VLA / 世界模型实测报告）](docs/showcase/index.html)
- [可复现基线汇总](docs/benchmark_baseline.md)
- [可复现环境、lock 文件与结果重建指南](docs/reproducibility.md)
- [v1.14.0 Release Notes](docs/release_notes_v1.14.0.md)
- [v1.13.0 Release Notes](docs/release_notes_v1.13.0.md)
- [v1.12.0 Release Notes](docs/release_notes_v1.12.0.md)
- [v1.11.0 Release Notes](docs/release_notes_v1.11.0.md)
- [v1.10.0 Release Notes](docs/release_notes_v1.10.0.md)
- [v1.9.0 Release Notes](docs/release_notes_v1.9.0.md)
- [v1.8.0 Release Notes](docs/release_notes_v1.8.0.md)
- [v1.7.0 Release Notes](docs/release_notes_v1.7.0.md)
- [v1.6.0 Release Notes](docs/release_notes_v1.6.0.md)
- [v1.5.0 Release Notes](docs/release_notes_v1.5.0.md)
- [v1.4.0 Release Notes](docs/release_notes_v1.4.0.md)
- [v1.3.0 Release Notes](docs/release_notes_v1.3.0.md)
- [v1.2.0 Release Notes](docs/release_notes_v1.2.0.md)
- [v1.1.0 Release Notes](docs/release_notes_v1.1.0.md)
- [v1.0.0 Release Notes](docs/release_notes_v1.0.0.md)
- [打包与发布说明（GitHub Release / PyPI）](docs/publishing.md)
- [English README](README_EN.md)
- [Hopper 足式运动世界模型指南](docs/hopper_guide.md) · [Hopper / Walker2d / Ant 运动指南](docs/locomotion_guide.md)
- [统计功效与样本量说明](docs/statistical_power.md)
- [技术报告（方法、结果与局限）](docs/technical_report.md)
- [安全卡（Safety Card）](docs/safety_card.md)
- [真实用户试用反馈模板](docs/user_feedback_template.md)
- [v0.9.0 Release Notes](docs/release_notes_v0.9.0.md)
- [v0.8.0 Release Notes](docs/release_notes_v0.8.0.md)
- [v0.7.0 Release Notes](docs/release_notes_v0.7.0.md)
- [v0.6.0 Release Notes](docs/release_notes_v0.6.0.md)
- [演示实验结果与解读](docs/demo_results.md)（含 VLA 压力测试与 MuJoCo 结果）
- [指标的精确定义](docs/metrics.md)
- [实验配置参考](docs/config_reference.md)
- [架构与扩展方式](docs/architecture.md)
- [Stable-Baselines3 训练与接入](docs/sb3_guide.md)
- [具身智能与 VLA 鲁棒性评测指南](docs/vla_guide.md)
- [世界模型训练与多步预测鲁棒性评测](docs/world_model_guide.md)
- [Linux GPU 环境与跨机器协作](docs/linux_gpu_setup.md)
- [竞赛里程碑与用户计划](docs/roadmap.md)

## 命令行一览

入门可用 `rlcb quickstart --out runs/first`。示例基于 v1.14.0，旧版保留原有命令和统计口径。

| 命令 | 作用 |
|---|---|
| `rlcb list` | 列出内置环境、算法与指标 |
| `rlcb validate --config FILE` | 校验 YAML 配置并统计计划回合数 |
| `rlcb run --config FILE --out DIR` | 按配置运行完整实验，生成图与报告 |
| `rlcb demo --out DIR --seeds N` | 运行内置演示配置 |
| `rlcb report --run DIR` | 从已保存结果重新生成图与报告 |
| `rlcb train-cem --out FILE` | 训练轻量 CEM 延迟鲁棒策略（双积分器） |
| `rlcb train-sb3 --algo {ppo,sac,td3,ddpg} ...` | 使用 Stable-Baselines3 训练策略并保存 `.zip` |
| `rlcb train-world-model ...` | 采集 MuJoCo 数据并训练动力学集成世界模型 |
| `rlcb train-world-model-policy ...` | 在世界模型内用可微 rollout 训练 `WorldModelPolicy` |
| `rlcb eval-world-model ...` | 评测世界模型在噪声/延迟/质量摄动下的多步 rollout 误差 |
| `rlcb vla-eval --config FILE` | 在 LIBERO 上闭环评测 LeRobot VLA 策略（SmolVLA / pi0 等）及图像/语言/动作/复合/自适应补丁扰动与防御条件；`--task-ids`、`--episodes`、`--episode-start`、`--task-suite`、`--max-steps`、`--name`、`--action-steps`、`--lora-path` 可覆盖配置（需 `[vla]`） |
| `rlcb train-vla-purifier ...` | 采集 LIBERO 干净画面并训练图像净化器（`residual_conv3_v1` / `resunet_v2`，`generic` / `eval_matched` 扰动配置，`--cameras both` 双相机；供 `image_defense: cnn_purify` 使用，需 `[vla]`） |
| `rlcb train-vla-defense --model-path DIR` | 策略级防御训练：把 `resunet_v2` 净化器接在冻结 VLA 输入前，用“净化后动作块 vs 干净观测动作块”的 MSE 训练净化器（需 `[vla]` 与 CUDA） |
| `rlcb train-vla-lora --model-path DIR` | 冻结 SmolVLA 基座，在 action expert/动作投影层训练 LoRA 适配器；支持 clean/corrupt 双视图、留出验证帧、clean 预算惩罚、梯度裁剪、`--corrupt-views`/`--corruption-aggregation {mean,max}` 多扰动最坏情况训练、`--adversarial-steps/--adversarial-epsilon/--adversarial-lr` 端到端 PGD 对抗训练与 `--lora-path` 加载（需 `[vla]` 与 CUDA） |
| `rlcb vla-merge --inputs DIRS --out DIR` | 合并同一模型的分片结果，去重并重算 Wilson 区间、逐任务统计与报告 |
| `rlcb init-config --out DIR` | 把内置示例 YAML（demo / VLA / 复合扰动 / 迭代自适应 / 防御 / 世界模型）复制到目录 |
| `rlcb train-locomotion-policy --env {hopper,walker2d,ant,humanoid}` | 在 MuJoCo Hopper / Walker2d / Ant / Humanoid 上训练 SAC 策略 |
| `rlcb train-locomotion-world-model --env ...` | 在对应运动轨迹上训练动力学集成世界模型 |
| `rlcb eval-locomotion --env ...` | 评测世界模型 rollout 误差与策略 survival/velocity/energy 等 locomotion 指标 |
| `rlcb train-hopper-policy` / `train-hopper-world-model` / `eval-hopper` | Hopper 专用兼容命令（等价于 `--env hopper`） |
| `rlcb vla-compare --inputs DIRS --out DIR` | 汇总多个模型/检查点的 `vla_summary.csv`，生成跨模型对比图与 HTML |
| `rlcb vla-scorecard --inputs DIRS --out DIR` | 生成鲁棒性评分卡：标称成功率、平均扰动成功率、最差工况、性能下降与保持率 |
| `rlcb vla-paired --inputs A B --out DIR` | 对两组匹配 run 做聚类 bootstrap 配对差与符号翻转置换检验 |
| `rlcb serve --results DIR` | 启动 FastAPI 仪表盘与 JSON API |

## 一个 YAML 实验长什么样

```yaml
name: delay-robustness
seeds: [0, 1, 2, 3, 4]
environments:
  - name: double_integrator
policies:
  - name: pid
  - name: lqr
conditions:
  - name: nominal
sweep:
  mode: ofat
  factors:
    delay_steps: [0, 1, 2, 3, 4, 5]
output:
  save_trajectories: true
  plots: true
  formats: [pdf, xlsx, tex, html]
```

运行 `rlcb run --config your.yaml --out runs/your-run` 即可。字段细节见 [docs/config_reference.md](docs/config_reference.md)。

## 方法学约定

- **动作归一化**：所有对象的动作空间为 `[-1, 1]`，由 `u_max` 映射到物理输入（N 或 N·m）。控制能耗按物理输入 `u` 积分：`∫u²dt`。
- **观测**：基础对象统一为 `[tracking_error, rate]`；`mujoco_inverted_pendulum` 为 `[cart_error, cart_velocity, pole_angle, pole_velocity]`，前两维仍遵循 `[error, rate]` 约定，杆倒角超过 0.2 rad 记为跌倒但轨迹仍保持固定时域，保证 RMSE 可比。
- **延迟**：固定延迟 `delay_steps=d` 表示前 `d` 步输出为零、第 `d` 步输出第 0 步动作；设置 `delay_jitter=j` 时每步从 `[max(0, d-j), d+j]` 均匀采样实际延迟，随机流由回合种子确定性派生。
- **公共随机数**：同一 `env/condition/seed` 下所有策略共享同一个回合种子，因此参数摄动、观测噪声与动作噪声序列一致，差异来自策略本身。
- **95% 置信区间**：随机回合的比例采用 Wilson 区间，连续均值在有效样本数至少为 2 时用 Student-t 区间。固定复跑标为 `fixed`，区间留空。详见[指标定义](docs/metrics.md)。
- **调节时间**：误差在容差带内连续保持指定 dwell 时长才判为稳定，否则记为空值并不计入条件均值；成功率单独报告。

## 项目结构

```text
RL-ControlBench/
├── configs/                 # 演示、延迟扫描与 SB3 对比配置
├── docs/                    # 指标、配置、架构、SB3 与竞赛路线文档
├── examples/                # Python API 与训练示例
├── src/rl_controlbench/
│   ├── envs/                # 三个基础对象 + MuJoCo 倒立摆小车适配器
│   ├── embodied/            # VLA 扰动、LeRobot 策略评测、评分卡、配对统计、跨套件对比、世界模型
│   ├── controllers/         # PID、LQR（任意维）、MLP/CEM、SB3 适配器
│   ├── robustness/          # 条件配置与 RobustControlEnv 封装
│   ├── evaluation/          # 指标、聚合、运行器、输出编排
│   ├── plotting/            # 论文图、轨迹图、Plotly 交互图
│   ├── reporting/           # PDF / Excel / LaTeX / HTML 报告
│   ├── training/            # CEM 与 SB3 训练辅助
│   ├── web/                 # FastAPI + 自包含仪表盘
│   ├── presets.py           # 内置演示配置
│   └── cli.py               # rlcb 命令
├── scripts/                 # 文档/数值校验、排行榜与任务层级分析、功效模拟、离线检查点准备
├── tests/                   # pytest 测试套件
└── pyproject.toml
```

## 测试与可复现性

```bash
pytest -q
```

测试覆盖环境动力学与接口、PID/LQR 标称闭环、扰动管线与延迟队列、指标边界、配置展开、多策略公共随机数、报告文件可读性、CLI、Web API、可选 Stable-Baselines3 回环、VLA 图像/语言/动作扰动、多任务统计与分片合并、跨模型对比、相机键重映射、鲁棒性评分卡、匹配种子配对统计（聚类 bootstrap/置换检验/Holm 校正）、**任务层级 bootstrap 与精确任务级符号翻转**、动作分块覆盖、黑盒自适应补丁（固定查询与迭代变异）、白盒梯度补丁配置与像素补丁应用、**防御感知梯度补丁（虚拟策略/恒等净化器端到端反传）**、复合扰动配置、图像净化/动作 EMA 防御、CNN 净化器（残差卷积与 `resunet_v2`/`eval_matched`）训练与加载、内置配置导出、输入图像归一化回归测试、世界模型动力学集成与 rollout 评测、`WorldModelPolicy` 训练/加载、CEM/MPC 默认参数、世界模型输入噪声/状态噪声增广、**`state_std_floor` 常量特征保护、深度集成不确定性 rollout 统计**、VLA **动作平滑度/饱和率/分位延迟遥测**、**10 任务精确任务级符号翻转分辨率**、**策略权重级 LoRA（留出验证、clean 约束检查点选择、梯度裁剪、多扰动视图 max 聚合、端到端 PGD 对抗训练、`gradient_linf` 评估与 CLI 参数传递）**、Hopper/Walker2d/Ant/Humanoid 环境规格、世界模型与策略评测，共 **148 项** pytest 测试；CI 还会校验文档链接、JSON、关键数字对 CSV 的一致性，并构建/冒烟测试 CPU Docker 镜像。

## 许可证与引用

MIT License。若在论文或技术报告中使用，请引用 [CITATION.cff](CITATION.cff)。欢迎通过 [CONTRIBUTING.md](CONTRIBUTING.md) 了解贡献方式。
