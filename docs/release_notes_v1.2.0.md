# RL-ControlBench v1.2.0 Release Notes

发布日期：2026-12-21

v1.2.0 针对上一轮评审指出的三个短板做了集中推进：**VLA 确认性样本量**（Spatial/Goal 扩到 24 个聚类单元）、**更强攻击与防御基线**（迭代自适应补丁、CNN 图像净化/中值滤波/动作 EMA 与防御感知评估）、**足式/四足运动**（Walker2d 与 Ant 接入世界模型与策略鲁棒性链路）。同时如实报告了负结果与仍未解决的局限。

## 1. VLA 样本量：Spatial/Goal 扩到 24 聚类（n=24/条件）

- 新增 `VLARunConfig.episode_start` 与 `rlcb vla-eval --episode-start`：可从第 4 个初始状态继续增量评测，再用 `rlcb vla-merge` 与已有 run 合并去重；合并后自动更新 `episode_start`/`n_episodes` 并在 manifest 中记录。
- 在 4090 上完成增量扩样：3 个模型（SmolVLA base / SmolVLA-Plus / pi0 微调）× Spatial/Goal × 任务 0/4/7 × 8 个初始状态（episode 0–7）× 5 条件 = 每模型每套件 120 回合，**n=24/条件（24 个聚类）**，统一 `action_steps=10`。
- 评分卡（clean / 平均扰动 / 保持率）：

| 模型 | Spatial | Goal |
|---|---|---|
| SmolVLA base | 95.8% / 18.8% / 0.196 | 100.0% / 18.8% / 0.188 |
| SmolVLA-Plus | 95.8% / 22.9% / 0.239 | 100.0% / 41.7% / 0.417 |
| pi0 微调 | 70.8% / 51.0% / 0.721 | 87.5% / 47.9% / 0.548 |

- 24 聚类配对检验与 Holm 校正（6 组 family）：Goal base vs Plus −18.3 pts（Holm p=0.003）、base vs pi0 −20.8 pts（Holm p=0.003）；Spatial base vs pi0 −20.8 pts（Holm p=0.010），Plus vs pi0 −17.5 pts（原始 p=0.028，Holm p=0.082）；Spatial base vs Plus 与 Goal Plus vs pi0 不显著。
- 更新 `docs/statistical_power.md`，记录 24 聚类实测与边界（Object/Long-10 仍为 n=6）。
- 展示：`docs/showcase/vla_unified24/`（总览、评分卡、跨模型对比、6 组配对报告与 CSV）。

## 2. 更强攻击与防御基线

### 2.1 迭代式黑盒自适应补丁

- `vla_eval` 的自适应补丁在 `adaptive_patch_budget > 12` 时，先做 5 位置 × 颜色的粗搜索，再对当前最优补丁做局部随机变异（位置 ±12px、颜色 ±80），直到用完预算；每条 episode 记录 `queries`、`refinement_queries`、`chosen` 与 `action_shift_l2`。
- 新配置 `configs/vla_adaptive_iterative.yaml`（Goal 任务 0/4/7，n=6/条件）：12 次 vs 36 次查询下，平均首动作偏移 L2 从 0.165→0.274（base）、0.127→0.227（Plus）、0.0108→0.0140（pi0）；成功率 12q→36q 为 6/6→5/6、6/6→6/6、5/6→5/6（Holm p=1.0）。迭代显著提高了动作级偏移，但在 n=6 下未转化为成功率显著下降；pi0 对补丁的首动作响应比 SmolVLA 小一个量级。
- 展示：`docs/showcase/vla_adaptive_iterative/`。

### 2.2 防御基线与防御感知评估

- 新增 `embodied/vla_defense.py` 与 `rlcb train-vla-purifier`：采集 LIBERO 干净画面（216 帧）并用在线合成扰动（噪声、亮度/对比度、模糊、平移、遮挡、彩色方块及其组合）训练 3 层残差卷积净化网络（隐藏宽度 24）；本次训练 1200 步、验证 MSE **0.0351→0.0194**，检查点 `models/vla_purifier.pt`（29 KB）。
- `VLACondition` 新增 `image_defense`（`none`/`median3`/`boxblur1`/`cnn_purify`）、`defense_model_path`、`action_ema`；当条件启用防御时，自适应补丁选择也在“先叠加补丁、再过防御”的管线上进行（防御感知攻击）。
- 新配置 `configs/vla_defense.yaml`（8 条件）与 `configs/vla_defense_adaptive.yaml`（自适应分片）；Goal 任务 0/4/7 × 4 个初始状态（n=12/条件）结果：

| 条件 | SmolVLA base | SmolVLA-Plus | pi0 微调 |
|---|---:|---:|---:|
| clean（参考） | 12/12 | 12/12 | 10/12 |
| clean + purify | 10/12 | 12/12 | 9/12 |
| 复合扰动（无防御） | 5/12 | 5/12 | 6/12 |
| 复合 + purify | 1/12 | 3/12 | 5/12 |
| 复合 + median3 + EMA | 4/12 | 4/12 | 5/12 |
| 自适应 12q | 7/12 | 12/12 | 11/12 |
| 自适应 12q + purify | 5/12 | 12/12 | 10/12 |
| 自适应 36q | 7/12 | 8/12 | 11/12 |
| 自适应 36q + purify | 5/12 | 9/12 | 10/12 |

- 关键发现：36 查询迭代补丁让 Plus 从 12/12 降至 8/12（−33.3 pts，原始 p=0.125，Holm p=0.875）；简单测试时防御没有稳定收益，部分条件更差（base 复合 5/12→1/12），所有“防御 vs 无防御”配对经单模型 7 组 family 的 Holm 校正后 p=1.0；clean 输入上 purify 也有代价（base 12→10、pi0 10→9）。这是重要负结果：**净化网络在 216 帧合成扰动上训练不足以泛化到评估扰动，且会改变防御感知补丁的最优解**；有效防御需要匹配扰动分布的训练或策略级对抗微调（仍未完成）。
- 展示：`docs/showcase/vla_defense/`。

## 3. 足式/四足运动：Walker2d 与 Ant

- `embodied/locomotion_world_model.py` 泛化为 `Hopper-v5`、`Walker2d-v5`、`Ant-v5`：`LOCOMOTION_ENV_SPECS`、`resolve_locomotion_env`、`make_locomotion_env`、`LocomotionPerturbedEnv`（原 `HopperPerturbedEnv` 的通用别名）、`train_locomotion_policy`、`train_locomotion_world_model`、`run_locomotion_benchmark`；保留 `train-hopper-*` / `eval-hopper` 兼容包装。
- 新 CLI：`rlcb train-locomotion-policy --env {hopper,walker2d,ant}`、`rlcb train-locomotion-world-model --env ...`、`rlcb eval-locomotion --env ...`。
- 新模型资产：`models/sac_walker2d.zip`、`models/sac_ant.zip`（各 80k 步 SAC，seed 0）、`models/world_model_mujoco_walker2d.pt`（val_loss 0.036811）、`models/world_model_mujoco_ant.pt`（val_loss 0.524865）。
- 实测（每条件 5 种子策略 + 8 回合 × 10 起点 rollout）：

| 环境 | 标称 h=1 / h=20 NMSE | 延迟 2 步 h=20 NMSE | 策略标称生存步数 | 延迟 2 步生存步数 | 策略标称回报 |
|---|---:|---:|---:|---:|---:|
| Hopper（v1.1） | 0.0015 / 0.1222 | 1.4052 | 191.8 | 151.2 | 544.1 |
| Walker2d（新） | 0.0261 / 0.3007 | 1.0064 | 401.0 | 163.6 | 597.2 |
| Ant（新） | 0.6157 / 0.7714 | 0.9045 | 869.8 | 330.0 | 738.5 |

- 边界：Walker2d 策略在标称条件下仍 5/5 于 1000 步前跌倒（生存 401 步）；Ant 标称 4/5 达 1000 步，但其 105 维世界模型拟合不足且对观测噪声极敏感（0.02 → h=1 NMSE 96.13），只作探索性基线。人形机器人任务仍未接入；倒立摆 CEM/MPC 仍为实验性（0/5 标称成功）。
- 新增 `docs/locomotion_guide.md` 与 `docs/showcase/walker2d_world_model/`、`docs/showcase/ant_world_model/`。

## 4. 工程、测试与文档

- 包内模板新增 `vla_adaptive_iterative.yaml`、`vla_defense.yaml`；`README.md` / `README_EN.md` / `docs/technical_report.md` / `docs/benchmark_baseline.md` / `docs/vla_guide.md` / `docs/statistical_power.md` / `docs/safety_card.md` / `docs/showcase/index.html` / `docs/leaderboard.html` / `docs/index.html` 更新至 v1.2.0。
- `pytest`: **86 项**通过（v1.1.0 为 81）。新增覆盖：`episode_start` 配置往返与合并、`LOCOMOTION_ENV_SPECS` 三环境参数化、自适应补丁变异函数、防御条件配置与图像滤波/动作 EMA、CNN 净化器训练/加载/应用、内置模板检查；本地 `scripts/check_docs.py` 通过。
- wheel/sdist 与 GitHub Release 资产更新至 v1.2.0；PyPI 仍未上传（需维护者凭证/Trusted Publisher）。

## 5. 仍未完成 / 局限

- **防御训练未完成**：当前只有测试时净化/滤波/动作 EMA，且实测为负结果；没有策略级对抗微调或匹配攻击分布的防御训练。
- **攻击仍为黑盒动作偏移最大化**：无梯度攻击、无迭代 PGD/C&W 等强攻击；补丁只有 24×24 一种尺寸，复合扰动只有一种固定参数。
- **VLA 覆盖面**：仍只有 LIBERO 仿真、每套件 3 个任务；Object/Long-10 与迭代自适应试点为 n=6；无跨仿真器或真实机器人验证。
- **运动控制**：Walker2d/Ant 为单种子 80k 步；Ant 世界模型误差高；无人形机器人环境；MPC 仍为 0/5 标称成功。
- **社区与发布**：仍无外部真实用户、issue 或外部 PR，未上传 PyPI；发布说明见 `docs/publishing.md`。
