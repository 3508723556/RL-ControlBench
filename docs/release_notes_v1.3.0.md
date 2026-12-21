# RL-ControlBench v1.3.0 Release Notes

发布日期：2026-12-21

v1.3.0 继续针对上一版留下的局限做减法：把统一 VLA 协议补齐到四个 LIBERO 套件、把攻击预算/补丁尺寸与防御基线向前推进一步、修复了此前 0/5 的 CEM/MPC 规划器，并加强了运动策略训练与人形环境的接入。同时如实保留了几个负结果与权衡结论。

## 1. VLA 统一协议补齐到四套件（Object / Long-10 扩到 n=12）

- 在 4090 上完成 LIBERO-Object 与 LIBERO-Long-10 的统一协议评测：3 个模型（SmolVLA base / SmolVLA-Plus / pi0 微调）× 任务 0/4/7 × 4 个初始状态（episode 0–3）× 5 条件 = 60 回合/模型/套件，**n=12/条件（12 个聚类）**，统一 `action_steps=10`。至此四个 LIBERO 套件都有统一协议结果（Spatial/Goal n=24，Object/Long-10 n=12）。
- 评分卡（clean / 平均扰动 / 保持率）：

| 模型 | Object | Long-10 |
|---|---|---|
| SmolVLA base | 91.7% / 12.5% / 0.136 | 50.0% / 6.3% / 0.125 |
| SmolVLA-Plus | 91.7% / 12.5% / 0.136 | 83.3% / 20.8% / 0.250 |
| pi0 微调 | 91.7% / 66.7% / 0.727 | 25.0% / 16.7% / 0.667 |

- 12 聚类配对检验（6 组 family，Holm 校正）：
  - Object：base − pi0 = -43.3 pts（95% CI [-56.7, -28.3]，原始 p=0.003，Holm **0.015**）；Plus − pi0 = -43.3 pts（[-53.3, -30.0]，p=0.001，Holm **0.006**）；base − Plus = 0.0 pts（p=1.000）。
  - Long-10：base − Plus = -18.3 pts（[-28.3, -8.3]，原始 p=0.021，Holm 0.084）；base − pi0 = -3.3 pts（p=0.909）；Plus − pi0 = +15.0 pts（原始 p=0.154，Holm 0.463）。
- 逐条件：Object 上 pi0 的 blur 11/12、双相机黑屏 10/12、语言劫持 10/12，但 5 步延迟仅 1/12（Plus 6/12、base 0/12）；Long-10 clean 为 Plus 10/12、base 6/12、pi0 3/12。
- 展示：`docs/showcase/vla_unified12_other/`；`docs/statistical_power.md` 增补 3.1 节。

## 2. 攻击缩放：72 查询与 32px 补丁

- 新配置 `configs/vla_attack_scaling.yaml`（Goal 任务 0/4/7 × 4 初始状态，n=12/条件，无防御），扩展 `vla_eval` 已支持的 `adaptive_patch_budget > 12` 局部变异迭代与可变 `adaptive_patch_size`。
- 结果（成功/12）：SmolVLA-Plus 随查询预算单调下降 **12q 12/12 → 36q 8/12 → 72q 7/12**（72q vs 12q 配对差 -41.7 pts，bootstrap 95% CI [-66.7, -16.7]，原始 p=0.068，Holm 0.890）；base 为 7/12 → 7/12 → 8/12，pi0 为 11/12 → 11/12 → 10/12，均无显著变化。36 查询下 32px 与 24px 补丁无显著差异（base 8/12 vs 7/12，Plus 8/12 vs 8/12，pi0 11/12 vs 11/12）。
- 平均首动作偏移 L2 在 36→72 查询间趋于饱和（base 0.172→0.196，Plus 0.170→0.176）；32px 补丁偏移更高（base 0.2045、Plus 0.1949）但未改变成功率。

## 3. 防御 v2：`resunet_v2` + `eval_matched` 合成扰动

- `embodied/vla_defense.py` 新增：
  - `resunet_v2`：两级编码-解码残差 U-Net（宽度 24，约 22 万参数，跳跃连接），直接对 128×128 双相机输入做全卷积净化；
  - `eval_matched` 扰动配置（8% 干净、约 32% 复合视觉扰动、约 35% blur+24px 补丁、约 25% 通用扰动）；
  - `collect_libero_frames --cameras both`（agentview + wrist）、多净化器检查点混用支持；CLI `train-vla-purifier --architecture --profile --cameras`。
- 训练 `models/vla_purifier_v2.pt`：960 帧双相机画面（816 训练 / 144 验证），1800 步、batch 16、crop 128；验证 MSE **0.0283→0.0137**（约 52% 下降；v1 为 0.0351→0.0194）。
- 新配置 `configs/vla_defense_v2.yaml`，Goal 任务 0/4/7 × 4 初始状态（n=12/条件）结果（成功/12）：

| 条件 | SmolVLA base | SmolVLA-Plus | pi0 微调 |
|---|---:|---:|---:|
| clean（参考） | 12/12 | 12/12 | 10/12 |
| clean + purify v1 / v2 | 10/12 / **12/12** | 12/12 / 11/12 | 9/12 / **10/12** |
| 复合扰动（无防御） | 5/12 | 5/12 | 6/12 |
| 复合 + purify v1 / v2 | 1/12 / **2/12** | 3/12 / 1/12 | 5/12 / **6/12** |
| 自适应 36q（无防御） | 7/12 | 8/12 | 11/12 |
| 自适应 36q + purify v1 / v2 | 5/12 / **6/12** | 9/12 / 7/12 | 10/12 / **11/12** |

- 结论：v2 比 v1 更温和（clean 上对 base/pi0 消除净化代价；base 与 pi0 在三项防御对比上均比 v1 高 1 回合），但对 Plus 反而更差（复合 1/12 vs v1 3/12、自适应 36q 7/12 vs 9/12）；**相对无防御，v2 仍没有显著收益**（所有防御配对在单模型 13 组 family 的 Holm 校正后 p=1.0）。这进一步说明需要策略级对抗微调/防御训练，而不是简单的测试时净化。展示：`docs/showcase/vla_attack_defense_v2/`。

## 4. CEM/MPC 规划器修复（从 0/5 到 4/5 标称）

- `WorldModelMPCPolicy` 默认参数重新整定：`horizon=18, samples=1024, iterations=5, action_std=0.25, uncertainty_coeff=0.0, state_weights=(30, 0.2, 40, 1), action_weight=0.002, smoothness_weight=0.002, terminal_scale=3.0`（原位置权重 10、horizon 16、samples 256、iterations 3、action_std 0.35、uncertainty 0.3 导致稳态位置偏置）。
- 10 标称种子快速验证 **10/10 收敛成功、0 跌倒、RMSE 0.0489**；正式 13 工况 × 5 种子（`configs/mujoco_pendulum_world_model_mpc.yaml`）：标称成功 **4/5**（跌倒 0、RMSE 0.043）、延迟 0 步 5/5、延迟 1 步 3/5、延迟 2 步 0/5、观测噪声 0.05 1/5、动作噪声 0.02 5/5 / 0.05 4/5、质量 0.9 5/5 / 1.0 3/5 / 1.1 4/5。
- 边界：每步 1024 样本重规划带来明显动作抖动，平均控制能耗 3424（LQR-default 226、WorldModelPolicy 96）；2 步延迟仍失效。因此 MPC 现在是“可运行的规划器基线”，仍不宣称优于专门训练的 `WorldModelPolicy`。展示：`docs/showcase/mujoco_world_model_mpc/`。

## 5. 运动控制：Walker2d 300k、Ant 300k 对照与 Humanoid 探索

- **Walker2d 升级为 300k 步 SAC**（`models/sac_walker2d.zip`）+ 24,000 条转移世界模型（hidden 320，val_loss **0.007236**，原 80k/12k 为 0.036811）：
  - 标称：前进速度 0.529→**2.235**、回报 597.2→**1541.6**、生存 401.0→**449.4**、跌倒率 1.0→0.8；
  - 鲁棒性：观测噪声 0.02/0.05 生存 866.0/861.8（跌倒 0.2/0.2）、动作噪声 0.2 生存 837.4（跌倒 0.4）、质量 0.9/1.1 生存 874.8/852.6（跌倒 0.4）；延迟 2 步生存 163.6→**430.4**；
  - 世界模型：标称 h=1/h=20 NMSE 0.0181/0.2962，延迟 2 步 h=20 1.4531（更快步态对延迟/噪声更敏感）。
- **Ant**：正式基线保留 80k（标称生存 869.8、跌倒 0.2）；新增 300k 对照 `models/sac_ant_300k.zip`：速度 0.542→1.975、回报 738.5→887.1，动作噪声 0.2 下 5/5 跑满 1000 步，但标称生存降至 370.2（跌倒 1.0）、延迟 2 步 330.0→247.0，是明显的稳定性–速度权衡。Ant 世界模型消融（40k 转移、hidden 384）val_loss 0.5249→0.5196，标称 h=1 NMSE 0.6157→0.6141、h=20 0.7714→0.7776：**加大数据量/宽度几乎没有改善**，说明瓶颈不在数据规模。
- **Humanoid-v5 接入（探索性）**：`LOCOMOTION_ENV_SPECS` 新增 `humanoid`（348 维观测、17 维动作），CLI `--env humanoid` 可用；训练 250k 步 SAC（`models/sac_humanoid.zip`）与 24,000 条转移世界模型（`models/world_model_mujoco_humanoid.pt`，val_loss 0.354453）。
  - 策略：标称仅生存 **195.0** 步（5/5 跌倒）、速度 0.309 m/s、回报 987.7；观测噪声 0.05 下 594.4 步（单种子波动）、动作噪声 0.2 下 403.2 步、质量 1.1 下 145.6 步。说明已学到短暂行走但远未稳定。
  - 世界模型：标称 h=1/h=20 NMSE 0.1349/0.9727，动作延迟 0.3259/1.1594，但质量 0.9/1.1 摄动下 NMSE 达 879.6/984.2（h=1）与 24963/18044（h=20），对质量变化几乎无泛化。
- 新增 `docs/showcase/humanoid_world_model/`，更新 `walker2d_world_model/` 与 `docs/locomotion_guide.md`。

## 6. 工程、测试与文档

- `pytest`: **88 项**通过（v1.2.0 为 86）。新增覆盖：`resunet_v2` + `eval_matched` 净化器训练/加载/推理、`corrupt_image_eval_matched`、Humanoid 环境规格参数化、内置配置模板检查（`vla_defense_v2.yaml`、`vla_attack_scaling.yaml`）。
- 新配置：`configs/vla_defense_v2.yaml`、`configs/vla_attack_scaling.yaml`；新模板同步到包内 `templates/`。新模型：`models/vla_purifier_v2.pt`、`models/sac_ant_300k.zip`、`models/sac_humanoid.zip`、`models/world_model_mujoco_humanoid.pt`；更新 `models/sac_walker2d.zip`、`models/world_model_mujoco_walker2d.pt`。
- 文档全量同步：`README.md`、`README_EN.md`、`docs/technical_report.md`、`docs/benchmark_baseline.md`、`docs/vla_guide.md`（新增第 11 节）、`docs/locomotion_guide.md`、`docs/world_model_guide.md`、`docs/statistical_power.md`、`docs/safety_card.md`、`docs/config_reference.md`、`docs/showcase/index.html`、`docs/index.html`、`docs/leaderboard.html`、`docs/release_notes_v1.3.0.md`。
- wheel/sdist 与 GitHub Release 资产更新至 v1.3.0；PyPI 仍未上传（需维护者凭证/Trusted Publisher）。

## 7. 仍未完成 / 局限

- **策略级防御训练/对抗微调仍未完成**：防御仍是测试时图像净化/滤波/动作 EMA；v1/v2 净化器均未超过无防御。
- **攻击仍为无梯度黑盒**：12/36/72 查询、24/32px 单一补丁；没有梯度攻击或最强攻击；复合扰动只有一种参数组合。
- **VLA 覆盖**：每套件仍只有 3 个任务；早期复合扰动与 n=6 迭代自适应试点仍为小样本；无跨仿真器或真实机器人验证。
- **运动控制**：Walker2d 300k 标称仍有 4/5 跌倒；Ant 80k 为正式策略（300k 更快但标称更易跌倒），105 维世界模型仍差；Humanoid 250k 仅能短暂行走约 195 步、世界模型对质量摄动失效；均无 locomotion 模型内策略或 MPC。
- **社区与发布**：仍无外部真实用户、issue 或外部 PR，未上传 PyPI；发布说明见 `docs/publishing.md`。
