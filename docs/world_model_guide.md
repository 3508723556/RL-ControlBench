# 世界模型评测指南

v0.5.0 增加了面向 MuJoCo 倒立摆小车的自包含世界模型基线：训练一个动力学集成网络（ensemble of MLP dynamics），并系统评测它在输入扰动、动作延迟/噪声与动力学失配下的多步开环预测误差。

## 1. 动力学模型与训练

- 状态：`[cart_error, cart_velocity, pole_angle, pole_velocity]`（4 维）
- 动作：归一化力 `[-1, 1]`（映射到 ±300 N）
- 数据采集：在 `mujoco_inverted_pendulum` 上用默认 LQR + 高斯探索噪声（`action_noise_std=0.25`）与 15% 随机动作采集 80 个回合 × 96 步，共 7680 条转移；初始状态扰动 `reset_noise_scale=0.2`
- 模型：5 个独立 MLP（256-256-SiLU）组成的动力学集成，输入为归一化状态与动作，输出为归一化状态增量；归一化统计量随检查点保存
- 训练：AdamW，30 epochs，batch 256，90/10 训练/验证划分；在 RTX 4090 上总耗时约 3.5 秒，验证损失 0.00139
- 检查点：`models/world_model_mujoco_pendulum.pt`（约 1.38MB，随仓库提供）

训练命令：

```bash
rlcb train-world-model \
  --out models/world_model_mujoco_pendulum.pt \
  --episodes 80 --episode-steps 96 \
  --epochs 30 --hidden 256 --ensemble-size 5 \
  --seed 0 --device cuda:0
```

## 2. 多步预测鲁棒性评测

评测方法：在同一环境下采集轨迹（LQR + 探索噪声），在每条轨迹的若干起点上，用世界模型只给定含噪初始状态与动作序列做开环 rollout，与真实未来状态比较；统计每个预测步长 `h` 的归一化状态 MSE（NMSE）与原始 RMSE：

```text
NMSE_h = mean( ((s_pred_h - s_true_h) / state_std)^2 )
```

评测条件（模型始终是标称数据训练的同一个检查点）：

| 条件 | 含义 |
|---|---|
| `nominal` | 标称初始状态与真实动作序列 |
| `obs_noise_0.02` / `0.05` | 只给模型输入加高斯初始状态噪声，标准差为 0.02 / 0.05（各状态分量单位） |
| `action_noise_0.2` | 给模型输入的动作序列叠加 N(0, 0.2) 噪声 |
| `action_delay_2` | 模型收到的是 2 步之前的动作（80ms 延迟）；环境实际动作不变 |
| `mass_0.85` / `1.15` | 环境质量相对标称缩放 0.85 / 1.15，世界模型仍为标称模型 |

命令：

```bash
rlcb eval-world-model \
  --model models/world_model_mujoco_pendulum.pt \
  --out runs/world-model-eval \
  --episodes 8 --steps 80 --starts 10 \
  --horizons 1,5,10,20 --seed 0 --device cuda:0 --overwrite
```

产物：`world_model_rollouts.csv`、`world_model_summary.csv`（均值与 95% t 区间）、`plots/rollout_error_vs_horizon.png/.pdf`、`report.html`、`config.resolved.json`、`manifest.json`。

## 3. 实测结果

在 RTX 4090 上运行上述命令（7 条件 × 8 回合 × 10 起点 = 560 条轨迹片段，每片段记录 4 个步长，共 2240 行；每条件每步长 n=80）得到平均 NMSE：

| 条件 | h=1 | h=5 | h=10 | h=20 |
|---|---:|---:|---:|---:|
| nominal | 0.000049 | 0.000822 | 0.006845 | 0.3014 |
| obs_noise_0.02 | 0.004708 | 0.01312 | 0.07687 | 1.874 |
| obs_noise_0.05 | 0.02931 | 0.07906 | 0.4154 | 4.099 |
| action_noise_0.2 | 0.07103 | 0.4507 | 1.870 | 6.817 |
| action_delay_2 | 0.3101 | 0.4725 | 1.661 | 6.663 |
| mass_0.85 | 0.007945 | 0.01144 | 0.05405 | 1.351 |
| mass_1.15 | 0.002489 | 0.004556 | 0.02193 | 0.7487 |

完整区间与原始样本见 [showcase/world_model_eval/report.html](showcase/world_model_eval/report.html)、[world_model_summary.csv](showcase/world_model_eval/world_model_summary.csv)。示例输出目录为本地 `runs/world-model-eval/`。

观察：

- 标称条件下模型单步预测误差极小，但误差随开环步长快速累积（h=20 时 NMSE 约 0.30），说明“单步准确”不等于“长时可信”；
- 观测噪声、动作噪声与 2 步动作延迟都会把多步误差放大一个数量级；动作延迟在 h=1 即产生很大误差，说明世界模型对动作时序错位敏感；
- 质量 0.85/1.15 使动力学偏离训练分布，误差随步长增大，可作为“模型误差/域偏移”信号；
- 这些结果反映的是开环预测误差，不是闭环任务成功率。

### 3.1 深度集成不确定性与 h=1–100 长时域评测（v1.7.0）

`world_model_eval.evaluate_rollouts` 现在让 5 个集成成员各自独立滚动，而不是每步对增量取均值后再滚动；除原有 `nmse`/`rmse`/`max_abs_error` 外，新增 `ensemble_std_norm`（标准化状态空间的成员标准差 RMS）、`ensemble_std_raw`（原始状态单位）与 `n_models`，`summarize_world_model_rows` 同步给出均值与 95% CI。`scripts/evaluate_world_model_uncertainty.py` 在 Walker2d / Ant（`state_std_floor=0.05`）/ Hopper / Humanoid 上以 7 个条件、每条件 8 episode × 10 起点、horizon = 1/5/10/20/50/100 运行，并在偶数 episode 上校准残差方差、在奇数 episode 上评估各向同性高斯预测分布的 NLL 与卡方区间覆盖率：

| 标称 NMSE | h=1 | h=20 | h=50 | h=100 |
|---|---:|---:|---:|---:|
| Walker2d | 0.036 | 0.311 | 0.737 | 9.406 |
| Ant | 0.287 | 0.452 | 0.442 | 0.652 |
| Hopper | 0.003 | 0.047 | 0.250 | 58.954 |
| Humanoid | 0.087 | 0.366 | 1.257 | 400.972 |

观测噪声 0.02 下 h=100 NMSE 分别为 Walker2d 8.871、Ant 0.729、Hopper 187.5、Humanoid 1.55×10⁶；Humanoid 在噪声下 h=20 已升到 41.1。留出 episode 的 90% 卡方区间实际覆盖率在标称条件下仅 0%–87.5%，说明“集成分歧 + 各向同性残差校准”明显欠覆盖跨轨迹难度差异。集成分歧与误差的秩相关在 Walker2d（ρ≈0.70–0.88）和 Hopper h=100（ρ=0.972）较强，但 Ant 标称 h=100 为 −0.307，因此不能直接把成员方差当作可靠规划风险。完整结果见 [showcase/world_model_uncertainty/report.html](showcase/world_model_uncertainty/report.html)、`long_horizon_summary.csv` 与 `calibration_summary.csv`。这一结果把“长时域开环 + 概率不确定性校准不足”量化保留为阴性/边界证据；尚未实现异方差概率世界模型、长时域规划或 locomotion MPC。

## 4. 世界模型策略（基于可微 rollout 的策略优化）

`embodied/world_model_policy.py` 实现了一个在**学到的动力学模型内部训练**的神经网络策略 `WorldModelPolicy`（MLP 4→64→64→1，tanh 输出）：固定已训练的动力学集成，采样初始状态，对 32 步 learned-model rollout 施加状态/动作/终端代价，直接反向传播优化策略参数。整个过程不再访问真实 MuJoCo 环境，仅使用已保存的世界模型检查点。

训练命令：

```bash
rlcb train-world-model-policy \
  --world-model models/world_model_mujoco_pendulum.pt \
  --out models/world_model_policy_mujoco_pendulum.pt \
  --iterations 800 --batch-size 256 --horizon 32 --hidden 64 \
  --seed 0 --device cuda:0
```

在 RTX 4090 上训练约 38.7 秒（最终 loss 15.05），检查点约 22.6KB：`models/world_model_policy_mujoco_pendulum.pt`。配置 `configs/mujoco_pendulum_world_model.yaml` 将其与两种 LQR 整定在 MuJoCo 倒立摆上对比（5 个种子，195 回合）：

| 策略 | 标称成功率 | 标称 RMSE | 标称调节时间 (s) | 标称控制能耗 |
|---|---:|---:|---:|---:|
| `lqr-default` | 100% | 0.038 | 1.07 | 226.5 |
| `lqr-conservative` | 100% | 0.044 | 1.26 | 86.6 |
| `world_model`（在动力学模型内训练） | 100% | 0.045 | 1.34 | 96.2 |

扰动工况成功率（每格 5 个种子）：

| 扫描 | `lqr-default` | `lqr-conservative` | `world_model` |
|---|---|---|---|
| 延迟 0 / 1 / 2 步 | 100% / 0% / 0% | 100% / 100% / 0% | 100% / 100% / 0% |
| 观测噪声 0 / 0.02 / 0.05 | 100% / 100% / 60% | 100% / 100% / 40% | 100% / 80% / 40% |
| 动作噪声 0 / 0.02 / 0.05 | 100% / 100% / 100% | 100% / 100% / 100% | 100% / 100% / 80% |
| 质量摄动 0.9 / 1.0 / 1.1 | 100% / 100% / 100% | 100% / 100% / 100% | 100% / 100% / 100% |

这组结果表明：在准确的世界模型内用可微 rollout 训练出的策略可以在真实环境标称工况稳定（5/5），并在 1 步延迟和质量 0.9–1.1 倍摄动下保持 100%；但在观测/动作噪声下不如 LQR。对比完整报告见 [showcase/mujoco_world_model/report.html](showcase/mujoco_world_model/report.html)。

## 5. 规划器：CEM/MPC 调参结果与边界

`embodied/world_model.py` 实现了基于同一动力学集成的 CEM/MPC 规划器 `WorldModelMPCPolicy`（可通过 `make_policy({"name":"world_model_mpc","model_path":...})` 使用）。

- v1.0.0 的默认参数（horizon=16、位置权重 10、action_std=0.35、terminal_scale=2.0、uncertainty_coeff=0.3、平滑惩罚 0.01）虽然能保持直立，但会停在目标附近 ±0.2m 的偏置上，正式 13 工况 × 5 种子对比的标称成功率为 0/5。
- v1.3.0 重新调参：`horizon=18, samples=1024, iterations=5, action_std=0.25, uncertainty_coeff=0.0, state_weights=(30, 0.2, 40, 1), action_weight=0.002, smoothness_weight=0.002, terminal_scale=3.0`。10 个标称种子的快速验证为 **10/10 收敛成功、0 跌倒、RMSE 0.049**；正式 13 工况 × 5 种子（`configs/mujoco_pendulum_world_model_mpc.yaml`，报告 [showcase/mujoco_world_model_mpc/report.html](showcase/mujoco_world_model_mpc/report.html)）结果为：

| 条件（5 种子） | MPC 成功率 | 跌倒率 | RMSE | 平均控制能耗 |
|---|---:|---:|---:|---:|
| nominal | **80% (4/5)** | 0.0 | 0.043 | 3424 |
| 延迟 0 / 1 / 2 步 | 100% / 60% / 0% | 0 / 0 / 1.0 | 0.055 / 0.040 / 0.675 | 3795 / 21112 / 125840 |
| 观测噪声 0 / 0.02 / 0.05 | 80% / 80% / 20% | 0.0 | 0.057 / 0.046 / 0.068 | 3761 / 7835 / 28225 |
| 动作噪声 0 / 0.02 / 0.05 | 100% / 100% / 80% | 0.0 | 0.036 / 0.040 / 0.047 | 3854 / 3852 / 5995 |
| 质量 0.9 / 1.0 / 1.1 | 100% / 60% / 80% | 0.0 | 0.044 / 0.046 / 0.033 | 3943 / 3701 / 3452 |

观察与边界：

- 关键改动是把位置权重从 10 提到 30 并增大 CEM 样本数/迭代次数、去掉不确定性惩罚，使规划器能把小车拉回目标位置并保持在 0.05m 容差带内；标称从 0/5 提升到 4/5。
- 但 MPC 的控制能耗仍远高于 LQR（226）与 `WorldModelPolicy`（96），原因是每步用 1024 个采样重新规划产生高频动作抖动；对 2 步延迟仍然失效（0/5、跌倒）。因此 MPC 现在可以作为**可运行的规划器基线**报告，但不宣称优于专门训练的 `WorldModelPolicy` 或保守 LQR；后续可加入动作平滑/热启动或改用 TD-MPC 风格规划器降低能耗。
- 当前世界模型策略与规划器只覆盖 MuJoCo 倒立摆；足式/四足运动见 [locomotion_guide.md](locomotion_guide.md)，人形机器人环境尚未接入。

## 6. 复现性与环境

- 单步动力学集成与评测代码只需要 PyTorch（`pip install -e ".[rl]"`）；真实 MuJoCo 数据采集还需要 `[mujoco]` 依赖。
- 评测随机性由 `--seed` 控制；每条轨迹的起点与输入噪声由 `seed + episode` 确定性派生。
- 世界模型检查点保存了训练种子、归一化统计量与配置，可在不同机器上复现；在 4090 上训练约 3.5 秒、评测约 54 秒。
