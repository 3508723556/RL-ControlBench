# RL-ControlBench v0.6.0 Release Notes

**Release date:** 2026-12-20 · **License:** MIT · **Python:** 3.10+ (core), 3.12 recommended for VLA

RL-ControlBench 是一个可复现的强化学习/经典控制策略鲁棒性评测与可视化平台。v0.6.0 在低维控制基准之上，补齐了三条热点方向的真实可运行链路：**具身智能/VLA（SmolVLA + LIBERO）**、**世界模型 rollout 评测**与**世界模型内策略优化**。

## 亮点

- **控制基准**：双积分器、弹簧-阻尼、非线性倒立摆、可选 MuJoCo 倒立摆小车；PID、LQR（任意状态维数）、CEM、SB3 PPO/SAC/TD3/DDPG；固定/抖动延迟、噪声、参数摄动、常值/正弦/脉冲扰动；多随机种子 + 公共随机数 + 95% 置信区间；PNG/PDF 图、Plotly 交互页、PDF/Excel/LaTeX/HTML 报告。
- **具身/VLA**：`embodied` 模块在 8×RTX 4090 服务器上完成 SmolVLA（LIBERO 微调权重）+ LIBERO Spatial 真实闭环评测；图像（模糊/遮挡/相机丢失/平移/旋转）、语言（改写/错字/干扰/指令劫持/无关替换/截断）、动作（延迟/噪声）扰动；多任务对比与压力测试报告已发布在 `docs/showcase/`。
- **世界模型**：5 模型 MLP 动力学集成（7680 条转移，4090 训练约 3.5 秒，验证损失 0.00139）；`rlcb eval-world-model` 测量观测噪声、动作噪声、动作延迟、质量摄动下的多步 rollout NMSE 退化；`WorldModelPolicy` 在动力学模型内用 32 步可微 rollout 训练，真实 MuJoCo 倒立摆标称 5/5 成功（RMSE 0.045、控制能耗 96.2），1 步延迟与质量 0.9–1.1 倍成功率 100%（195 回合对比，见 `docs/showcase/mujoco_world_model`）。
- **工程化**：`pip install -e .` 可安装，`rlcb` CLI（`run/demo/report/list/train-sb3/train-cem/train-world-model/train-world-model-policy/eval-world-model/vla-eval/serve`），FastAPI 仪表盘，70 项 pytest 测试，CI 工作流，Linux GPU 安装脚本与文档，CITATION、CHANGELOG、CONTRIBUTING。
- **展示**：自包含展示页 `docs/showcase/index.html`，以及控制基准、VLA 压力/多任务/攻击、世界模型预测与策略对比的完整报告与 CSV。

## 实测结果摘要

| 方向 | 实验 | 结果 |
|---|---|---|
| 控制基准 | 3 对象 × PID/LQR × 28 工况 × 5 种子 | 840 回合；标称成功率 100%；延迟/噪声扫描呈现可解释退化 |
| VLA 多任务 | SmolVLA + LIBERO Spatial 任务 0/4/7 × 2 初始状态 × 6 工况 | 36 回合；clean 6/6；重度视觉退化均 0/6；5 步延迟 2/6；语言劫持 4/6 |
| VLA 相机/指令攻击 | 任务 0 × 2 初始状态 | 12 回合；偏移 16px 2/2、32px 0/2、旋转 10° 1/2、无关指令 0/2、偏移+模糊 0/2 |
| 世界模型预测 | 7 条件 × 8 回合 × 10 起点 × 4 步长 | 2240 条 rollout 样本；标称 h=20 NMSE 0.30，观测噪声 0.05 为 4.10，2 步延迟为 6.66 |
| 世界模型策略 | 2 种 LQR + WorldModelPolicy × 13 工况 × 5 种子 | 195 回合；WorldModelPolicy 标称 100%（能耗 96.2），1 步延迟 100%，质量 0.9–1.1 100% |

完整的逐回合数据、区间和图表见 `docs/showcase/` 与各指南文档。

## 已知限制

- VLA 目前只覆盖 SmolVLA 一个模型、LIBERO Spatial 的 3 个任务，每条件回合数较少（2–6），置信区间较宽；尚未接入 Octo/OpenVLA/π0/GR00T 等模型。
- 图像/语言扰动为确定性规则，不含优化对抗补丁或自适应攻击。
- 世界模型目前针对 4 维 MuJoCo 倒立摆小车；CEM/MPC 规划器 `world_model_mpc` 仍为实验性，闭环稳定性不足；正式结果为 `WorldModelPolicy`。
- 尚未发布到 PyPI，也尚未进行真实用户采用数据统计（将在后续里程碑中完成）。

## 快速开始

```bash
# 核心安装
pip install -e .

# 经典控制基准
rlcb demo --out runs/demo --seeds 5

# MuJoCo 世界模型（核心 + [rl,mujoco] 依赖）
rlcb train-world-model --out models/world_model_mujoco_pendulum.pt --device auto
rlcb train-world-model-policy --world-model models/world_model_mujoco_pendulum.pt --out models/world_model_policy_mujoco_pendulum.pt --device auto
rlcb run --config configs/mujoco_pendulum_world_model.yaml --out runs/mujoco-world-model --overwrite

# VLA（Linux GPU 机器，安装 [vla] 后，见 docs/vla_guide.md）
rlcb vla-eval --config configs/vla_libero_multitask.yaml --out runs/vla-multitask --overwrite
```

## 验证环境

- Windows 本地：Python 3.14.6（核心/测试）；70 项测试通过
- Linux 服务器：8×RTX 4090 24GB、384 CPU 核、Python 3.12.3、PyTorch 2.11.0+cu128、LeRobot 0.7.1、hf-libero 0.1.6、robosuite 1.4.0、MuJoCo 4.2.0；70 项测试通过
- 构建产物：`rl_controlbench-0.6.0-py3-none-any.whl`

## 引用

若在科研或技术报告中使用，请引用 `CITATION.cff`。欢迎通过 `CONTRIBUTING.md` 参与贡献。
