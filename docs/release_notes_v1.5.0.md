# RL-ControlBench v1.5.0 Release Notes

发布日期：2026-12-21

v1.5.0 针对上一轮局限集中在方法学、攻击防御、运动世界模型和可复现工程四方面改进：新增任务层级推断与任务级功效分析；把白盒梯度攻击扩展到防御感知（可微净化器内反传）；修复 Ant 世界模型近常量特征导致的观测噪声放大；把 Walker2d/Ant 每条件策略评测提高到 10 回合；并把排行榜/层级分析脚本、数字一致性校验、环境锁和社区模板纳入版本库。

## 1. 任务层级 bootstrap 与精确任务级符号翻转

- 新增 `embodied/vla_hierarchy.py`：`hierarchical_bootstrap_mean`（先按任务有放回采样，再在任务内重采样 `(episode, seed)` 单元）、`task_signflip_pvalue`（先求任务内均值差，再对任务均值做符号翻转；T≤12 时穷举全部 `2^T` 种模式）、`build_hierarchical_paired_summary`、`summarize_single_run_hierarchical`。
- 新脚本 `scripts/analyze_vla_hierarchy.py` 对已提交的 6 任务逐回合 CSV 做分析，输出 `docs/showcase/vla_unified_tasks6/hierarchical/`（报告、森林图、单模型与配对 CSV）。
- 结果：单元级 12 组配对中 6 组通过 Holm；**任务层级精确检验在 12 组 Holm 后 0/12 显著**。示例：Goal base vs pi0 单元级 −31.3 pts（Holm 0.006），任务级精确 p=0.03125、Holm 0.375；Goal Plus vs pi0 任务级 p=0.1875、Holm 0.875。
- 单模型任务层级 CI 更宽：Goal Plus 全条件成功率 43.8%，95% CI 由单元级 [39.2%, 48.8%] 扩展到 [32.1%, 55.4%]；pi0 由 [57.5%, 67.9%] 扩展到 [51.7%, 73.8%]。
- 功效模拟（`scripts/power_analysis.py`，随机任务难度 SD=0.15，每任务 8 初始状态）：6 个任务单次检验对 Δ=0.20/0.25 的功效为 78%/94%，但在 12 组 Holm 首门槛 α=0.05/12 下均为 **0%**；10 个任务时分别为 88%/99%。原因是 6 任务精确双侧最小 p=2/64=0.03125 已大于 0.00417，8 任务最小 p=0.0078 仍大于门槛。结论：单元级显著结果只应表述为“已测任务集上的证据”，扩展到 10 任务是下一步确认性实验的关键。详见 `docs/statistical_power.md` 3.3–3.4 节。

## 2. 防御感知白盒梯度补丁

- 新增 `embodied/vla_gradient_defense.py`：在 128×128 原始观测空间叠加 24×24 补丁，经过可微的 v3 `resunet_v2` 净化器（直通 uint8 量化匹配闭环），再经 `preprocess` 和冻结 SmolVLA `_get_action_chunk` 反传；目标为相对“同净化器下干净观测动作块”的 MSE。
- `VLACondition` 梯度分支现支持 `image_defense: cnn_purify`（不再限于无防御条件），仍拒绝 `action_ema>0` 或不可微的 `median3/boxblur1` 组合；新增配置 `configs/vla_gradient_attack_v3_defended.yaml` 与 `configs/vla_gradient_attack_v3_defended_plus.yaml`（模板已同步）。
- 结果（Goal 任务 0/4/7 × 4 初始状态，n=12/条件，30 步 sign-PGD、lr 0.08，base 9 候选 / Plus 7 候选）：

| 模型 | clean + v3 | 梯度（无防御） | 防御感知梯度 + v3 | 平均首动作偏移（无防御 / 防御感知） |
|---|---:|---:|---:|---:|
| SmolVLA base | 11/12 | 5/12 | **7/12** | 0.377 / 0.442 |
| SmolVLA-Plus | 11/12 | 10/12 | **7/12** | 0.346 / 0.387 |

- 配对（family=4，Holm）：base 防御感知 vs 无防御梯度 +16.7 pts（原始 p=0.491，Holm 0.679），vs clean+v3 −33.3 pts（p=0.120，Holm 0.480）；Plus vs 无防御梯度 −25.0 pts（p=0.265，Holm 0.679），vs clean+v3 −33.3 pts（p=0.226，Holm 0.679）。v3 对固定梯度补丁有一定缓冲，但防御感知梯度仍使两模型都只有 7/12（同防御 clean 11/12）；n=12 下均未通过 Holm，不能称“防御已解决”。展示：`docs/showcase/vla_gradient_policy_defense/defense_aware_gradient_report.html`。

## 3. Ant 世界模型归一化修复与运动 10 回合评测

- `fit_dynamics_ensemble(..., state_std_floor=1e-3)`、`train_locomotion_world_model(..., state_std_floor=1e-3)` 与 CLI `--state-std-floor`（同时覆盖 `train-hopper-world-model`）新增归一化下限；checkpoint 与 training_config 记录该值。
- 根因与消融：Ant 105 维观测中 24 维接近常量（多为接触力），原 `max(std, 1e-3)` 把 0.02 原始噪声放大为约 20 个标准化单位，造成 obs_noise_0.02 下 h=20 NMSE 115.93±1.48。下限 0.05/0.10/0.25 均修复该放大；主结果采用最小干预的 0.05（仅保护近常量维）。
  - 单种子 h=1 obs_noise_0.02：NMSE 96.13→0.648，原始 RMSE 2.094→0.509；h=20 NMSE 117.49→0.810。
  - 3 种子（每条件 10 回合策略；Ant 世界模型 `state_std_floor=0.05`）：h=20 obs_noise_0.02 NMSE **0.733±0.068**（旧版 115.93±1.48），obs_noise_0.05 为 0.939±0.069；raw RMSE 0.679±0.009（标称 0.678±0.009）。
  - 状态噪声增广（`--state-noise-std` 0.02/0.05）仍是负结果（标称 h=1 NMSE 0.6157→0.8187/1.2006），不采用；新增 checkpoint `models/world_model_mujoco_ant_robust*.pt`。
- 每条件策略评测由 5 回合提高到 **10 回合**（Walker2d 300k 与 Ant 80k 各 3 种子，seed 0/1/2）：
  - Walker2d：标称生存 602.0±164.6、fall 0.57±0.29、回报 2163.3±721.9；延迟 2 步 173.1±282.5（seed 0 499.3 步，seed 1/2 仅 10 步，种子方差仍极大）；旧 5 回合估计为 579.9±113.8 / 150.1±242.7。
  - Ant：标称生存 757.8±38.0；观测噪声 0.02 下 351.0±91.1（fall 0.80，仍系统性降级，但旧 5 回合估计 212.9±30.1 更悲观）；obs_noise_0.05 为 581.6±41.3，延迟 2 步 313.2±55.6。
  - Humanoid 250k 与 Hopper 120k 仍为单种子；Humanoid 标称约 195 步、世界模型质量摄动失效不变。
- 展示：`docs/showcase/locomotion_multiseed/`（含 `wm_multiseed.csv` 新增 raw RMSE 列与 10 回合说明）、`docs/showcase/ant_world_model/robust_normalization_report.html`、`normalization_fix_ablation.csv`；`docs/locomotion_guide.md` 新增 4.1/4.2 节。

## 4. 工程、可复现性与社区模板

- 版本化脚本：`scripts/build_leaderboard.py`（只读 `docs/showcase/` 已提交 CSV 即可重建排行榜）、`scripts/analyze_vla_hierarchy.py`、`scripts/power_analysis.py`（新增任务级功效表）。
- 数字一致性检查：新增 `scripts/check_docs_numbers.py`，核对版本徽章、6 任务评分卡/配对差、任务层级 0/12、梯度/防御感知梯度/防御结果、 locomotion 多种子与 Ant 归一化数值、VLA 环境锁关键版本；已接入 GitHub Actions CI（核心测试后执行）。
- 环境锁：新增 `requirements-core.lock.txt`（CI 核心+dev 精确版本）与 `requirements-vla.lock.txt`（RTX 4090 服务器 150 个精确版本，项目以 `-e .` 安装而非绑定旧提交）；新增 `docs/reproducibility.md`。
- 社区/协作模板：`.github/ISSUE_TEMPLATE/{bug_report,feature_request}.yml`、`.github/pull_request_template.md`、`SECURITY.md`、`docs/user_feedback_template.md`；`CONTRIBUTING.md` 增加新检查命令与可复现指南链接。
- 测试：**95 项** pytest（v1.4.0 为 90）。新增：任务层级 bootstrap/精确符号翻转/配对匹配、防御感知梯度端到端虚拟策略与恒等净化器反传、`state_std_floor` 常量特征保护、`vla_gradient_attack_v3_defended*.yaml` 内置模板检查。
- 文档同步：README/README_EN、CHANGELOG、technical report、benchmark baseline、statistical power、vla guide（新增第 13 节）、locomotion guide、safety card、config reference、landing/showcase/leaderboard、roadmap、publishing、release notes。

## 5. 仍未完成 / 局限

- **任务覆盖仍非全集**：每套件 6/10 个任务；任务层级 Holm 0/12 表明 6 任务不足以在 12 组校正下支持跨任务结论，下一步应扩展到 10 任务。
- **防御仍无显著净收益且未做权重级对抗微调**：v3 只训练输入净化器，策略权重冻结；防御感知梯度下 base/Plus 均 7/12（同防御 clean 11/12），n=12 匹配对 Holm 后均不显著；尚未做策略权重对抗微调/LoRA、对抗训练数据混合或多攻击联合训练。
- **攻击仍非最强攻击**：pi0（3B）未做梯度反传；无迁移攻击、集成攻击、多补丁联合优化或复合扰动多参数组合；n=12 功效有限。
- **运动控制仍有明显短板**：Walker2d 延迟 2 步种子方差极大（173.1±282.5）；Ant 策略本身在观测噪声 0.02 下仍系统性降级（351.0±91.1），世界模型修复不改变策略；Hopper/Humanoid 仍为单种子，Humanoid 250k 仅约 195 步；无 locomotion 模型内策略或 MPC。
- **工程与社区**：完整 VLA 仍依赖 Linux GPU、本地权重和特定环境，未进入普通 hosted CI；无构建验证的 Docker 镜像；未上传 PyPI（需维护者凭证或 Trusted Publisher）；仍无外部真实用户、外部 issue/PR 或独立代码审查。
