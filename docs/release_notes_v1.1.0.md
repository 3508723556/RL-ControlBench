# RL-ControlBench v1.1.0 Release Notes

发布日期：2026-12-21

v1.1.0 集中补强了 v1.0.0 之后仍然明显的两类短板：**足式运动世界模型深度**与**统计严谨性/工程易用性**。

## 1. MuJoCo Hopper 足式运动链路

- 新增 `embodied/locomotion_world_model.py` 与 CLI：
  - `rlcb train-hopper-policy`：在 `Hopper-v5` 上训练 SAC 策略（默认 120k 步）；
  - `rlcb train-hopper-world-model`：用 SAC 策略（或随机策略）采集 Hopper 轨迹并训练动力学集成世界模型；
  - `rlcb eval-hopper`：同时评测世界模型多步 rollout 误差与策略 locomotion 鲁棒性。
- 新增 `HopperPerturbedEnv`（按 `mass_scale` 缩放 MuJoCo body mass）、11 维观测 / 3 维动作世界模型与 Hopper 专用条件集合（nominal、obs_noise 0.02/0.05、action_noise 0.2、action_delay 2、mass 0.9/1.1）。
- 策略级 locomotion 指标：平均生存步数、fall rate、平均前进速度、平均回报、平均控制能耗；训练/评测产物包括 CSV、PNG 与自包含 HTML。
- 模型资产：`models/sac_hopper.zip`（120k 步 SAC，约 3.0MB）与 `models/world_model_mujoco_hopper.pt`（12,000 条转移、5 模型集成，val_loss 0.00139867，4090 上训练 8.65 秒）。

实测结果（5 种子策略评测 + 每条件 8 回合 × 10 起点 rollout）：

| 条件 | 世界模型 h=1 NMSE | h=20 NMSE | 策略生存步数 | 平均前进速度 | 平均回报 |
|---|---:|---:|---:|---:|---:|
| nominal | 0.0015 | 0.1222 | 191.8 | 1.843 | 544.1 |
| obs_noise_0.05 | 0.0537 | 0.3498 | 187.4 | 1.875 | 537.6 |
| action_noise_0.2 | 0.0081 | 0.5886 | 183.8 | 1.866 | 525.7 |
| action_delay_2 | 0.0637 | 1.4052 | 151.2 | 1.855 | 431.4 |
| mass_0.9 | 0.0014 | 0.1240 | 195.2 | 1.883 | 561.7 |
| mass_1.1 | 0.0018 | 0.2520 | 193.4 | 1.796 | 539.5 |

报告见 `docs/showcase/hopper_world_model/report.html`，完整指南见 `docs/hopper_guide.md`。当前政策在 1000 步内都会因 Hopper 健康终止（fall_rate=1.0），因此平均生存步数比 fall_rate 更有区分度；Hopper 上尚未训练模型内策略或 MPC 控制器。

## 2. 统计严谨性

- 新增 `adjust_pvalues_holm`（Holm-Bonferroni 步降校正），并写入 `vla_unified/paired_summary.csv`、`vla_paired_stats/summary.csv` 与排行榜：统一协议 6 组 family 中 Goal base vs Plus 原始 p=0.0075、Holm p=0.045；base vs pi0 原始 p=0.014、Holm p=0.070；跨套件 13 组经 Holm 校正后均不显著。
- 新增 `docs/statistical_power.md` 与 `scripts/power_analysis.py`：给出聚类符号翻转检验的最小可达 p 值、不同聚类数/效应量的近似功效模拟，以及“要稳定检出 15–20 个百分点差异需要约 24–48 个聚类单元”的说明。
- 新增 `docs/safety_card.md`：安全定位、适用范围、已覆盖扰动、已观察风险、使用建议与局限。
- 新增 `README_EN.md` 英文项目说明。

## 3. 安装与工程易用性

- `rlcb init-config --out DIR`：从包内 `templates/` 复制内置示例配置（demo、VLA、复合/自适应扰动、世界模型、MPC 等），解决只装 wheel 时没有示例配置的问题；`pyproject.toml` 增加 `package-data` 与项目 URLs。
- 新增 `scripts/check_docs.py`，在 GitHub Actions CI 的 core 测试步骤后自动校验文档本地链接、JSON 合法性与潜在路径/凭证泄漏。
- 本地/服务器 `pytest -q`：**81 项**测试通过（新增 Hopper 环境/世界模型/策略评测测试、Holm 校正测试、`init-config` 测试）；wheel/sdist 与 Release 资产更新至 v1.1.0。

## 4. 仍未完成 / 局限

- Hopper 是单一 SAC 种子、12,000 条转移与有限回合数的 locomotion 基线；未训练 Hopper 模型内策略/MPC，也未接入人形或四足机器人环境。
- 自适应视觉补丁和复合扰动仍是有限预算、有限参数设置的试点；VLA Object/Long-10 仍为 n=6，Spatial/Goal n=12 仍只有 3 个任务。
- 尚未上传 PyPI（需维护者 PyPI token/Trusted Publisher），也未获得外部真实用户/PR；当前 wheel/sdist 通过 GitHub Release 提供，说明见 `docs/publishing.md`。
