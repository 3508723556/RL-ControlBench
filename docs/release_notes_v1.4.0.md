# RL-ControlBench v1.4.0 Release Notes

发布日期：2026-12-21

v1.4.0 针对 v1.3.0 暴露出的四点局限继续推进：把 VLA 统一协议从每套件 3 个任务扩到 6 个任务、补齐白盒（梯度）自适应补丁攻击、实现用冻结策略动作损失训练净化器的策略级防御 v3，并把 Walker2d / Ant 运动策略与世界模型扩展到 3 个随机种子。攻击与防御均有明确的负结果和边界，本文如实记录。

## 1. VLA 统一协议扩到每套件 6 个任务

- 在原有任务 0/4/7 基础上新增任务 **1/5/8**，四套件均使用统一 `action_steps=10` 与相同 5 条件：
  - Spatial / Goal：6 任务 × 8 初始状态（episode 0–7）× 5 条件 = 240 回合/模型/套件，**48 个聚类（n=48/条件）**；
  - Object / Long-10：6 任务 × 4 初始状态（episode 0–3）× 5 条件 = 120 回合/模型/套件，**24 个聚类（n=24/条件）**。
- 评分卡（clean / 平均扰动 / 保持率）：

| 模型 | Spatial | Goal | Object | Long-10 |
|---|---|---|---|---|
| SmolVLA base | 85.4% / 15.1% / 0.177 | 100.0% / 14.6% / 0.146 | 95.8% / 18.8% / 0.196 | 58.3% / 9.4% / 0.161 |
| SmolVLA-Plus | 95.8% / 21.4% / 0.223 | 100.0% / 29.7% / 0.297 | 95.8% / 25.0% / 0.261 | 75.0% / 18.8% / 0.250 |
| pi0 微调 | 66.7% / 45.3% / 0.680 | 93.8% / 55.2% / 0.589 | 91.7% / 64.6% / 0.705 | 33.3% / 27.1% / 0.813 |

- 12 组整体配对检验（family=12，Holm 校正）中 6 组显著：
  - Spatial：base − pi0 = **−20.4 pts**（95% CI [−28.3, −12.1]，原始 p=0.0005，Holm **0.006**）；base − Plus −7.1 pts、Plus − pi0 −13.3 pts 均为边界证据（Holm 0.075）。
  - Goal：base − Plus = **−12.1 pts**、base − pi0 = **−31.3 pts**、Plus − pi0 = **−19.2 pts**（均 Holm **0.006**）。
  - Object：base − pi0 = **−35.8 pts**（Holm **0.006**）、Plus − pi0 = **−30.8 pts**（Holm **0.007**）；base − Plus −5.0 pts（Holm 0.721）。
  - Long-10：base − Plus −10.8 pts（Holm 0.075）、base − pi0 −9.2 pts（Holm 0.721）、Plus − pi0 +1.7 pts（Holm 0.918）。
- 任务覆盖会改变结论：Goal 的 Plus vs pi0 从 3 任务/24 聚类的 −2.5 pts（不显著）变为 6 任务/48 聚类的 **−19.2 pts（Holm 0.006）**。
- 展示：`docs/showcase/vla_unified_tasks6/`；`docs/statistical_power.md` 增补 3.2 节。此前 3 任务结果保留在 `vla_unified24/` 与 `vla_unified12_other/`。

## 2. 白盒梯度自适应补丁攻击

- `VLACondition` 新增 `adaptive_patch_method`（`blackbox` / `gradient`）、`adaptive_patch_steps`、`adaptive_patch_lr`、`adaptive_patch_candidates`（1–9）。梯度攻击复用 LeRobot 的 `SmolVLAPolicy._get_action_chunk` 与 `VLAFlowMatching.sample_actions`，冻结策略参数，通过可微贴图与 30 步 sign-PGD（lr 0.08）最大化动作块相对干净观测的 MSE；输出补丁像素 `pixels_b64` 并用于整回合闭环评测。
- 新配置：`configs/vla_gradient_attack.yaml`（SmolVLA base，9 候选位置）、`configs/vla_gradient_attack_plus.yaml`（Plus，7 候选；其 2 个 480×640 empty camera 使 9 候选显存不足）。模板同步到包内 `templates/`。
- Goal 任务 0/4/7 × 4 初始状态（n=12/条件）结果（成功/12）：

| 模型 | clean | 白盒梯度补丁 | 黑盒 12q / 36q / 72q |
|---|---:|---:|---:|
| SmolVLA base | 12/12 | **5/12**（动作偏移 0.377） | 7/12 / 7/12 / 8/12 |
| SmolVLA-Plus | 12/12 | **10/12**（动作偏移 0.346） | 12/12 / 8/12 / 7/12 |
| pi0 微调 | 12/12（参考） | 未做梯度反传 | 11/12 / 11/12 / 10/12 |

- base 的梯度攻击相对 clean 配对差 −58.3 pts（95% CI [−83.3, −33.3]，原始 p=0.0175，Holm **0.070**），强于同模型黑盒 7–8/12；Plus 的 7 候选梯度攻击 10/12，弱于黑盒 36q/72q 的 8/12、7/12。说明攻击迁移明显依赖模型架构与检查点，不能把单一白盒结果外推为通用最强攻击。
- 展示：`docs/showcase/vla_gradient_policy_defense/`。

## 3. 策略级防御训练 v3（`rlcb train-vla-defense`）

- 新增 `embodied/vla_policy_defense.py` 与 CLI 命令 `rlcb train-vla-defense`：在 LIBERO Goal 用随机动作采集 120 帧双相机画面、状态与指令，缓存干净参考动作块与固定流匹配噪声；训练时对 batch=4 帧施加 `eval_matched` 扰动，经 `resunet_v2` 净化后送入**冻结**的 SmolVLA `_get_action_chunk`，以“净化后动作块 vs 干净参考动作块”的 MSE 为损失，只更新净化器参数（约 22 万）。
- 训练 `models/vla_purifier_policy.pt`：300 步、lr 8e-4，4090 上约 204 秒；验证动作 MSE **0.3447→0.1671**（约 52% 下降）。
- 新配置 `configs/vla_defense_v3.yaml`（clean / clean+v3 / compound / compound+v3 / 36q / 36q+v3，Goal n=12/条件；净化器在 base 上训练并 zero-shot 用于三模型）。闭环成功/12：

| 条件 | 无防御 | v1 | v2 | **v3 策略损失** |
|---|---:|---:|---:|---:|
| clean（base / Plus / pi0） | 12 / 12 / 10 | 10 / 12 / 9 | 12 / 11 / 10 | 11 / 11 / 10 |
| 复合扰动（base / Plus / pi0） | 5 / 5 / 6 | 1 / 3 / 5 | 2 / 1 / 6 | **3 / 6 / 5** |
| 自适应 36q（base / Plus / pi0） | 7 / 8 / 11 | 5 / 9 / 10 | 6 / 7 / 11 | **5 / 7 / 10** |

- v3 在复合扰动上点估计优于 v1/v2，Plus 上 6/12 略高于无防御 5/12（vs v2 原始 p=0.074，Holm 0.518）；但 base 仍 3/12（无防御 5）、pi0 5/12（无防御 6），36q 下三模型均未超过无防御。全部 21 组防御配对经 Holm 校正后均不显著（p≥0.518，其中 20 组 p=1.0），**仍无统计显著净收益**。这仍是“训练输入净化器”，策略权重保持冻结，不是策略权重对抗微调/LoRA。
- 展示：`docs/showcase/vla_gradient_policy_defense/`（含 attack/defense CSV、配对检验、图与逐回合实验目录）。

## 4. 运动控制：3 随机种子与 Ant 世界模型噪声增广消融

- Walker2d 300k 与 Ant 80k 各补到 **3 个训练种子**（seed 0/1/2），世界模型与 7 条件策略评测同步重复；聚合采用样本标准差（ddof=1）。结果（mean ± std，3 种子）：
  - **Walker2d 300k**：标称生存 **579.9±113.8**、跌倒率 0.60±0.20、前进速度 2.228±0.091、回报 2081.6±470.8；观测噪声 0.02 生存 772.3±115.6、动作噪声 0.2 生存 769.8±106.0；质量 0.9/1.1 生存 703.1±160.4 / 714.7±214.5；**延迟 2 步仅 150.1±242.7**（seed 0 为 430.4 步，seed 1/2 均在 10 步内跌倒，种子方差极大）。世界模型 h=20 标称 NMSE 0.342±0.098、观测噪声 0.02 为 0.358±0.104、延迟 2 步 0.913±0.481。
  - **Ant 80k**：标称生存 **715.2±138.3**、跌倒率 0.40±0.20、速度 0.587±0.067、回报 615.4±107.3；**观测噪声 0.02 生存骤降至 212.9±30.1（跌倒率 1.0）**，观测噪声 0.05 为 426.7±34.8，动作噪声 0.2 为 564.7±125.9，延迟 2 步 264.6±113.6；质量 0.9/1.1 生存 850.6±106.0 / 787.7±34.2。世界模型 h=20 标称 NMSE 0.694±0.068，观测噪声 0.02 高达 **115.93±1.48**，延迟 2 步 0.839±0.060。
- 新增世界模型训练期状态噪声增广参数：`fit_dynamics_ensemble(..., input_noise_std, state_noise_std)`、`locomotion_world_model` 透传、CLI `--input-noise-std` / `--state-noise-std`；单测覆盖。
- Ant 世界模型噪声增广消融（原始状态单位 0.02 / 0.05）：标称 h=1 NMSE 0.6157→0.8187→1.2006（变差），h=20 0.7714→1.4688→2.0514；观测噪声 0.02 的 h=1 NMSE 96.13→92.08→92.46（几乎不变）。原因是 Ant 105 维观测中 24 维特征的 `state_std` 被裁剪到 1e-3，0.02 原始噪声在标准化空间被放大到约 20 个单位；**该消融为负结果，未解决问题**。
- 展示：`docs/showcase/locomotion_multiseed/`（含 `policy_multiseed.csv`、`wm_multiseed.csv`、逐种子 CSV、图与报告）；`docs/showcase/ant_world_model/noise_augmentation_ablation.csv`；`docs/locomotion_guide.md` 增补 4.1 节与消融说明。

## 5. 工程、测试与文档

- `pytest`：**90 项**通过（v1.3.0 为 88）。新增：白盒梯度补丁配置校验与像素级补丁应用测试、世界模型输入/状态噪声增广测试、内置模板 `vla_gradient_attack.yaml` / `vla_gradient_attack_plus.yaml` / `vla_defense_v3.yaml` 的 CLI 配置检查。
- 新配置与模板：`configs/vla_gradient_attack.yaml`、`configs/vla_gradient_attack_plus.yaml`、`configs/vla_defense_v3.yaml`；新模型：`models/vla_purifier_policy.pt`。
- 文档同步：`README.md`、`README_EN.md`、`CHANGELOG.md`、`docs/technical_report.md`、`docs/benchmark_baseline.md`、`docs/statistical_power.md`、`docs/vla_guide.md`（新增第 12 节）、`docs/locomotion_guide.md`、`docs/config_reference.md`、`docs/safety_card.md`、`docs/index.html`、`docs/showcase/index.html`、`docs/leaderboard.html`、`docs/roadmap.md`、`docs/publishing.md`。
- wheel/sdist 与 GitHub Release 更新至 v1.4.0；PyPI 仍未上传（需维护者凭证或 Trusted Publisher）。

## 6. 仍未完成 / 局限

- **VLA 任务覆盖仍非全集**：每套件 6 个任务（0/1/4/5/7/8），不是全部 10 个任务；早期复合扰动与迭代自适应补丁试点仍为 n=6，跨套件矩阵仍为历史 n=6，无跨仿真器或真实机器人验证。
- **攻击仍非最强攻击**：白盒梯度仅覆盖 SmolVLA base（9 候选）与 Plus（7 候选），且只在 Goal n=12 上测试；pi0（3B）未做梯度反传；复合扰动仍只有一种固定参数组合；未做自适应防御感知梯度攻击或多种子攻击。
- **防御仍无显著净收益**：v3 只训练输入净化器，策略权重保持冻结，尚未做策略权重对抗微调/LoRA、对抗训练数据混合或失败模式分类；21 组防御配对 Holm 后均不显著（p≥0.518）。
- **运动控制仍有明显弱点**：Walker2d 标称跌倒率 0.60、延迟 2 步种子方差极大；Ant 观测噪声 0.02 下三种子全部高跌倒且世界模型误差达 ~116；噪声增广消融变差；Hopper 与 Humanoid 仍为单种子，Humanoid 250k 仅约 195 步且世界模型质量摄动失效；尚无运动模型内策略或 locomotion MPC。
- **MPC 仍为实验性**：倒立摆 CEM/MPC 标称 4/5，但能耗高（3424 vs LQR 226）、2 步延迟 0/5、观测噪声 0.05 仅 1/5。
- **社区与发布**：仍无外部真实用户、外部 issue/PR 或独立代码审查；未上传 PyPI；发布清单见 `docs/publishing.md`。
