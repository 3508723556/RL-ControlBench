# MuJoCo 足式/四足/人形运动：世界模型与策略鲁棒性指南

v1.2.0 起，locomotion 链路从 `Hopper-v5` 扩展到 `Walker2d-v5`（双足）与 `Ant-v5`（四足）；v1.3.0 接入 `Humanoid-v5` 并完成 300k/250k 对照；v1.4.0 补到 3 个随机种子与状态噪声增广消融；v1.5.0 将 Walker2d/Ant 每条件策略评测提高到 10 回合，并新增 `state_std_floor` 修复 Ant 近常量观测特征的噪声放大；v1.6.0 将 Ant 扩到 5 种子、Hopper 补到 3 种子（Walker2d 仍 3 种子、Humanoid 仍单种子），并给出逐种子方差。所有环境共用同一套 SAC 训练、质量摄动封装、动力学集成世界模型与指标（生存步数、跌倒率、前进速度、回报、控制能耗）。Hopper 旧版说明见 [hopper_guide.md](hopper_guide.md)。

## 1. 环境与模型

| 环境 | 观测/动作维数 | SAC 训练步数 | 检查点 | 世界模型验证损失 | 备注 |
|---|---:|---:|---|---:|---|
| `hopper` | 11 / 3 | 120,000 | `models/sac_hopper.zip`（seed 0） | 0.001399（12k 转移） | v1.6.0 补齐 3 种子 × 10 回合：标称生存 532.5±418.8（种子 191.8/1000.0/405.6） |
| `walker2d` | 17 / 6 | **300,000**（seed 0） | `models/sac_walker2d.zip` | **0.007236**（24k 转移，hidden 320） | v1.3.0 由 80k 升级；标称生存 602.0±164.6（3 种子 × 10 回合） |
| `ant` | 105 / 8 | 80,000（seed 0，正式） | `models/sac_ant.zip` | 0.524865（12k 转移，hidden 256）；鲁棒版 `world_model_mujoco_ant_robust*.pt`（`state_std_floor=0.05`） | **5 种子 × 10 回合**：标称生存 653.6±152.3、obs0.02 生存 410.6±104.2（3 种子估计 757.8±38.0 / 212.9±30.1 不够稳定）；300k 对照 `models/sac_ant_300k.zip` 更快但标称更易跌倒 |
| `humanoid` | 348 / 17 | 250,000（seed 0） | `models/sac_humanoid.zip` | 0.354453（24k 转移，hidden 256） | v1.3.0 探索性基线：v1.6.0 单种子 10 回合标称 220.2 步、fall 1.0（旧 5 回合为 195 步），世界模型对质量摄动失效 |

主检查点（`models/`）为单种子初始权重；多随机种子的策略和世界模型检查点在 RTX 4090 服务器上训练/评测，仓库已提交聚合与逐种子 CSVs；未提交所有额外种子检查点。SAC 统一为 MLP 256×256、默认超参，未做逐环境调参。

## 2. 复现命令（以 Walker2d 为例）

```bash
# 训练 SAC 策略（仓库已附带检查点，可跳过）
rlcb train-locomotion-policy --env walker2d --timesteps 300000 --seed 0 --out models/sac_walker2d.zip --device cuda:0

# 采集轨迹并训练世界模型（300k 策略使用 120 episode × 200 步 = 24,000 条转移）
rlcb train-locomotion-world-model --env walker2d \
  --policy models/sac_walker2d.zip --out models/world_model_mujoco_walker2d.pt \
  --episodes 120 --steps 200 --epochs 40 --hidden 320 --ensemble-size 5 \
  --seed 0 --device cuda:0

# 世界模型 rollout + 策略鲁棒性评测
rlcb eval-locomotion --env walker2d \
  --policy models/sac_walker2d.zip --world-model models/world_model_mujoco_walker2d.pt \
  --out runs/eval_walker2d --episodes 8 --steps 200 --starts 10 --horizons 1,5,10,20 \
  --policy-episodes 5 --policy-steps 1000 --seed 0 --device cuda:0 --overwrite
```

把 `walker2d` 换成 `hopper` / `ant` / `humanoid` 并替换对应检查点即可；`train-hopper-*` / `eval-hopper` 旧命令继续保留。`--env` 已在 CLI 中支持 `{hopper, walker2d, ant, humanoid}`。

## 3. 世界模型多步 rollout 误差（h=1 / h=20 NMSE）

每条件 8 回合 × 10 起点（每步长 n=80）；Humanoid 使用 4 回合 × 6 起点（每步长 n=24）。完整 h=1/5/10/20 见各 showcase 的 `world_model_summary.csv`。

| 条件 | Hopper h1 / h20 | Walker2d h1 / h20 | Ant h1 / h20 | Humanoid h1 / h20 |
|---|---:|---:|---:|---:|
| nominal | 0.0015 / 0.1222 | 0.0181 / 0.2962 | 0.6157 / 0.7714 | 0.1349 / 0.9727 |
| obs_noise_0.02 | 0.0099 / 0.1521 | 0.0312 / 0.3298 | 96.1327 / 117.4907 | 22.6082 / 39.1509 |
| obs_noise_0.05 | 0.0537 / 0.3498 | 0.0985 / 0.4772 | 597.0221 / 743.6970 | 140.3841 / 245.9562 |
| action_noise_0.2 | 0.0081 / 0.5886 | 0.0392 / 0.9591 | 0.6220 / 0.7825 | 0.1887 / 1.0751 |
| action_delay_2 | 0.0637 / 1.4052 | 0.3386 / 1.4531 | 0.7969 / 0.9045 | 0.3259 / 1.1594 |
| mass_0.9 | 0.0014 / 0.1240 | 0.0477 / 0.6707 | 0.6986 / 0.7404 | 879.5781 / 24962.5084 |
| mass_1.1 | 0.0018 / 0.2520 | 0.0229 / 0.6135 | 0.7175 / 0.8196 | 984.2143 / 18044.3905 |

观察：

- **Hopper**：标称 h=1 0.0015 → h=20 0.1222，2 步动作延迟影响最大（1.4052）。
- **Walker2d（300k 策略 + 24k 世界模型）**：验证损失 0.0368→0.0072；标称 h=1/h=20 为 0.0181/0.2962，延迟 2 步 h=1 0.3386 / h=20 1.4531。速度提高后，动作噪声（h=20 0.9591）与质量摄动（0.67/0.61）的长时域误差比 80k 基线更大，说明更快的步态对动力学误差更敏感。
- **Ant**：标称 h=1 NMSE 0.6157 已偏高，观测噪声 0.02 下骤增至 96.1、0.05 下 597.0。对照实验把训练数据从 12k 增到 40k 转移、hidden 从 256 增到 384（val_loss 0.5249→0.5196），标称 h=1 仅从 0.6157 变到 0.6141、h=20 从 0.7714 变到 0.7776——**增加数据量/宽度并未解决 Ant 世界模型问题**。v1.4.0 又试了训练期状态噪声增广（`--state-noise-std` 0.02 / 0.05，按原始状态单位、对应评估观测噪声）：标称 h=1 NMSE 反而升至 0.819 / 1.201，观测噪声 0.02 仅从 96.1 变为 92.1（几乎不变）、0.05 从 597 变为 571。根因是 Ant 的 105 维观测中有 24 维 `state_std` 被裁剪到 1e-3，0.02 原始噪声在这些维度上相当于 20 个标准化单位；单纯噪声增广无法让 MLP 忽略这些维度。**v1.5.0 已用 `state_std_floor=0.05` 修复**（见 4.2 节），原噪声增广负结果数据保留在 [showcase/ant_world_model/noise_augmentation_ablation.csv](showcase/ant_world_model/noise_augmentation_ablation.csv)。
- **Humanoid（探索性）**：标称 h=1 0.1349 → h=20 0.9727，动作噪声/延迟下尚可；但质量 0.9/1.1 倍摄动时 NMSE 爆炸到 879/984（h=1），说明世界模型对质量变化几乎无泛化。

## 4. 策略 locomotion 鲁棒性：单种子历史基线（每条件 5 回合）

以下为 v1.1–v1.3 的单种子、每条件 5 回合基线，保留用于对照；v1.6.0 的 10 回合多种子结果见 4.1 节。

`fall_rate` 表示在 1000 步上限前因健康条件触发终止（跌倒）的比例；`mean_survival_steps` 为平均存活步数。

| 环境（策略） | 条件 | 平均生存步数 | fall_rate | 平均前进速度 | 平均回报 |
|---|---|---:|---:|---:|---:|
| Hopper（120k） | nominal | 191.8 | 1.00 | 1.843 | 544.1 |
| Hopper（120k） | action_delay_2 | 151.2 | 1.00 | 1.855 | 431.4 |
| Walker2d（300k） | nominal | 449.4 | 0.80 | 2.235 | 1541.6 |
| Walker2d（300k） | obs_noise_0.02 | 866.0 | 0.20 | 2.805 | 3362.4 |
| Walker2d（300k） | obs_noise_0.05 | 861.8 | 0.20 | 2.690 | 3276.8 |
| Walker2d（300k） | action_noise_0.2 | 837.4 | 0.40 | 2.719 | 3217.3 |
| Walker2d（300k） | action_delay_2 | 430.4 | 1.00 | 1.809 | 1414.9 |
| Walker2d（300k） | mass_0.9 / 1.1 | 874.8 / 852.6 | 0.40 / 0.40 | 2.837 / 2.802 | 3356.9 / 3346.8 |
| Ant（80k，正式） | nominal | 869.8 | 0.20 | 0.542 | 738.5 |
| Ant（80k，正式） | obs_noise_0.02 / 0.05 | 193.4 / 386.6 | 1.00 / 0.80 | 1.101 / 0.681 | 241.4 / 345.3 |
| Ant（80k，正式） | action_noise_0.2 | 452.4 | 0.60 | 0.518 | 199.5 |
| Ant（80k，正式） | action_delay_2 | 330.0 | 0.80 | 0.292 | 169.2 |
| Ant（80k，正式） | mass_0.9 / 1.1 | 789.4 / 768.0 | 0.40 / 0.40 | 0.608 / 0.383 | 576.7 / 472.6 |
| Ant（300k，对照） | nominal | 370.2 | 1.00 | 1.975 | 887.1 |
| Ant（300k，对照） | action_noise_0.2 | 1000.0 | 0.00 | 0.579 | 865.4 |
| Ant（300k，对照） | action_delay_2 | 247.0 | 0.80 | 0.554 | 104.6 |
| Humanoid（250k，探索） | nominal | 195.0 | 1.00 | 0.309 | 987.7 |
| Humanoid（250k，探索） | obs_noise_0.05 | 594.4 | 0.60 | 0.293 | 2992.9 |
| Humanoid（250k，探索） | action_noise_0.2 | 403.2 | 1.00 | 0.222 | 1979.1 |
| Humanoid（250k，探索） | action_delay_2 | 190.4 | 1.00 | 0.119 | 909.4 |
| Humanoid（250k，探索） | mass_0.9 / 1.1 | 350.8 / 145.6 | 1.00 / 1.00 | 0.274 / 0.270 | 1770.3 / 727.2 |

观察：

- **Walker2d 300k 相对 80k 全面提升**：标称平均生存 401.0→449.4、跌倒率 1.0→0.8、前进速度 0.529→2.235、回报 597.2→1541.6；延迟 2 步生存 163.6→430.4；观测噪声/动作噪声/质量摄动下生存 837–875 步（跌倒率 0.2–0.4）。标称仍有 4/5 回合在 1000 步前跌倒，但不再是“几乎不会走”的 80k 基线。
- **Ant 80k vs 300k 是稳定性–速度权衡**：300k 策略速度 0.54→1.98、回报 738→887，且在动作噪声 0.2（1000 步全存活）与质量 1.1 上更好；但标称生存 869.8→370.2、跌倒率 0.2→1.0，延迟 2 步也更差（330→247）。因此正式基线保留 80k 检查点，300k 作为“更长训练不必然更鲁棒”的对照记录。
- **Humanoid 250k 仍不成熟**：标称仅生存 195 步（5/5 跌倒），速度 0.31 m/s、回报 987.7，说明已学到短暂的行走行为但无法保持平衡；加入观测噪声后生存反而变长（0.05 噪声 594.4 步），属于单种子 5 回合的波动，不应解读为噪声有益。它只作为“人形环境已接通”的探索性基线。
- **Hopper** 参考 v1.1.0：动作延迟 2 步影响最大（191.8→151.2 步、回报 544→431）。

完整报告：

- Hopper：[showcase/hopper_world_model/report.html](showcase/hopper_world_model/report.html)
- Walker2d（300k，v1.3.0）：[showcase/walker2d_world_model/report.html](showcase/walker2d_world_model/report.html)
- Ant（80k，正式）：[showcase/ant_world_model/report.html](showcase/ant_world_model/report.html)
- Humanoid（250k，探索）：[showcase/humanoid_world_model/report.html](showcase/humanoid_world_model/report.html)
- 多随机种子汇总（v1.6.0）：[showcase/locomotion_multiseed/report.html](showcase/locomotion_multiseed/report.html)

### 4.1 多随机种子汇总（v1.6.0：每条件 10 回合 + Ant 5 种子 + Hopper 3 种子）

Walker2d 300k（3 种子）与 Ant 80k（**5 种子**）的 mean ± std；Hopper 120k 补齐到 **3 种子**，Humanoid 仍为单种子。每条件策略 **10 回合** × 最多 1000 步，世界模型 rollout 8 回合 × 10 起点。Ant 世界模型使用 `--state-std-floor 0.05`：

| 指标 | Walker2d（300k，3 seeds） | Ant（80k，5 seeds，floor=0.05） |
|---|---|---|
| 标称生存步数 / fall rate | 602.0 ± 164.6 / 0.57 ± 0.29 | 653.6 ± 152.3 / 0.50 ± 0.20 |
| 标称前进速度 / 回报 | 2.218 ± 0.173 / 2163.3 ± 721.9 | 0.565 ± 0.186 / 521.1 ± 99.5 |
| obs_noise_0.02 / 0.05 生存 | 759.0 ± 25.5 / 748.9 ± 82.7 | 410.6 ± 104.2 / 549.0 ± 79.6 |
| action_noise_0.2 生存 | 763.5 ± 74.5 | 571.7 ± 127.0 |
| action_delay_2 生存 | 173.1 ± 282.5（seed 1/2 仅 10 步） | 296.3 ± 128.0 |
| mass 0.9 / 1.1 生存 | 697.2 ± 207.4 / 680.4 ± 153.3 | 621.8 ± 66.2 / 705.7 ± 52.6 |
| 世界模型 h=20 标称 / obs0.02 / delay2 NMSE | 0.342 ± 0.098 / 0.358 ± 0.104 / 0.913 ± 0.481 | 0.655 ± 0.116 / **0.694 ± 0.116** / 0.795 ± 0.123 |
| 世界模型 h=20 标称 / obs0.02 raw RMSE | 1.586 ± 0.600 / 1.628 ± 0.584 | 0.660 ± 0.028 / 0.662 ± 0.027 |

要点：Walker2d 每条件从 5 回合提高到 10 回合后，seed 0 标称生存由 449.4 调整为 417.9；3 种子标称 602.0±164.6，但延迟 2 步种子方差仍极大（seed 0 为 499.3 步，seed 1/2 仅 10 步即跌倒）。Ant 从 3 种子扩到 5 种子后，标称生存由 757.8±38.0 调整为 **653.6±152.3**、观测噪声 0.02 由 212.9±30.1 调整为 **410.6±104.2**，显示少数种子会明显偏移估计；世界模型归一化修复后 h=20 obs0.02 NMSE 为 **0.694±0.116**，raw RMSE 0.662 与标称 0.660 基本持平。

Hopper 3 种子（10 回合）：标称生存 **532.5±418.8**（seed 0/1/2 = 191.8/1000.0/405.6，种子差异巨大），观测噪声 0.02 为 514.3±403.3，延迟 2 步仅 72.3±56.1，动作噪声 0.2 为 275.7±78.9；世界模型 h=20 标称/obs0.02/delay2 NMSE 0.111±0.010 / 0.186±0.040 / 1.413±0.171。Humanoid 单种子 10 回合标称 220.2 步（fall 1.0），仍为探索性基线。

### 4.2 Ant 世界模型常量特征归一化修复（v1.5.0）

根因：Ant 105 维观测中有 24 维接近常量（多为接触力），`state_std = max(std, 1e-3)` 会把 0.02 原始观测噪声放大成约 20 个标准化单位。`fit_dynamics_ensemble(..., state_std_floor=0.05)` / CLI `--state-std-floor` 只对近常量维使用 0.05 的下限；0.05/0.10/0.25 消融均修复观测噪声放大，主结果采用最小干预的 0.05。单种子消融：h=1 obs_noise_0.02 NMSE 96.13→0.648，raw RMSE 2.094→0.509；5 种子汇总见上表（h=20 obs0.02 NMSE 0.694±0.116）。完整消融见 [ant_world_model/robust_normalization_report.html](showcase/ant_world_model/robust_normalization_report.html) 与 [normalization_fix_ablation.csv](showcase/ant_world_model/normalization_fix_ablation.csv)。状态噪声增广（0.02/0.05）仍是负结果，不采用。

### 4.3 深度集成不确定性与长时域 h=1–100（v1.7.0）

5 成员集成改为逐成员独立滚动，并评估标准化/原始单位的成员标准差；在 4 个环境的 7 个扰动条件下用 horizon=1/5/10/20/50/100 记录开环误差与不确定性。标称 h=50/h=100 NMSE：Walker2d 0.737/9.406、Ant 0.442/0.652、Hopper 0.250/58.954、Humanoid 1.257/400.972；观测噪声 0.02 下 h=100 为 Walker2d 8.871、Ant 0.729、Hopper 187.5、Humanoid 1.55×10⁶。偶数 episode 校准残差方差、奇数 episode 留出评估时，标称 90% 卡方区间实际覆盖率仅 0%–87.5%；集成分歧在 Walker2d 与 Hopper h=100 与误差排序相关较强，但 Ant 标称 h=100 为负相关（ρ=−0.307）。因此当前集成标准差可用于部分环境的风险排序，但不能直接作为可靠置信区间或规划安全约束。完整报告与 CSV 见 [showcase/world_model_uncertainty/report.html](showcase/world_model_uncertainty/report.html)；仍需异方差概率世界模型、长时域规划与 locomotion MPC。

## 5. 局限

- Walker2d 300k（3 种子）、Ant 80k（5 种子）与 Hopper 120k（3 种子）已每条件评测 10 回合，但仍为单架构 SAC、默认超参；Humanoid 仍为单种子；Walker2d 标称平均生存 602.0 步（fall 0.57），尚未稳定到 1000 步，延迟 2 步种子方差极大（173.1±282.5）。
- Ant 世界模型对观测噪声的归一化放大已修复（h=20 NMSE 0.694），但策略本身在观测噪声 0.02 下仍系统性降级（生存 410.6±104.2，fall 0.74）；需要鲁棒观测估计/滤波或噪声感知训练，而不能只修世界模型。Humanoid 世界模型对质量摄动完全失效（NMSE 上千），只能作探索性展示。
- Hopper 多种子方差极大（标称 532.5±418.8），单种子结果不具代表性；Humanoid 250k 策略仅能短暂行走约 220 步；两者都需要更长训练、更多种子与更好的算法/奖励设计。
- `mass` 摄动通过统一缩放 body mass 实现，未建模摩擦、关节阻尼、执行器延迟等更多域偏移；尚未训练 locomotion 模型内策略或 MPC 控制器。
- 所有结果均为仿真基线，不等同于真实足式/四足/人形机器人部署验证。
