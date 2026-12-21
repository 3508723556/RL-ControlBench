# MuJoCo 足式/四足运动：世界模型与策略鲁棒性指南（Hopper / Walker2d / Ant）

v1.2.0 起，locomotion 链路从单一 `Hopper-v5` 扩展为 `Hopper-v5`、`Walker2d-v5`（双足）与 `Ant-v5`（四足）三个 MuJoCo 连续控制环境，共用同一套 SAC 训练、质量摄动环境、动力学集成世界模型与验收指标（生存步数、跌倒率、前进速度、回报、控制能耗）。v1.1.0 的 Hopper 指南见 [hopper_guide.md](hopper_guide.md)。

## 1. 环境与模型

| 环境 | 观测/动作维数 | SAC 训练步数 | 检查点 | 世界模型验证损失 | 备注 |
|---|---:|---:|---|---:|---|
| `hopper` | 11 / 3 | 120,000 | `models/sac_hopper.zip` | 0.001399 | v1.1.0 已有，5 种子评测 |
| `walker2d` | 17 / 6 | 80,000（seed 0） | `models/sac_walker2d.zip` | 0.036811 | 双足行走；单种子，尚会跌倒 |
| `ant` | 105 / 8 | 80,000（seed 0） | `models/sac_ant.zip` | 0.524865 | 四足；单种子，105 维世界模型误差偏高 |

世界模型统一为 5 个 MLP（hidden 256）的动力学集成，输入为状态+动作、输出状态增量；每个环境使用 60 episode × 200 步 = **12,000 条转移**训练（`terminate_when_unhealthy=False` 以覆盖失败附近状态）。检查点：`models/world_model_mujoco_hopper.pt`、`models/world_model_mujoco_walker2d.pt`、`models/world_model_mujoco_ant.pt`。

## 2. 复现命令（以 Walker2d 为例）

```bash
# 训练 SAC 策略（80k 步；仓库已附带检查点，可跳过）
rlcb train-locomotion-policy --env walker2d --timesteps 80000 --seed 0 --out models/sac_walker2d.zip --device cuda:0

# 采集轨迹并训练世界模型
rlcb train-locomotion-world-model --env walker2d \
  --policy models/sac_walker2d.zip --out models/world_model_mujoco_walker2d.pt \
  --episodes 60 --steps 200 --epochs 30 --hidden 256 --ensemble-size 5 \
  --seed 0 --device cuda:0

# 世界模型 rollout + 策略鲁棒性评测
rlcb eval-locomotion --env walker2d \
  --policy models/sac_walker2d.zip --world-model models/world_model_mujoco_walker2d.pt \
  --out runs/eval_walker2d --episodes 8 --steps 200 --starts 10 --horizons 1,5,10,20 \
  --policy-episodes 5 --policy-steps 1000 --seed 0 --device cuda:0 --overwrite
```

把 `walker2d` 换成 `hopper` 或 `ant`（以及对应检查点路径）即可复现另外两个环境；`train-hopper-*` / `eval-hopper` 旧命令继续保留。

## 3. 世界模型多步 rollout 误差（h=1 / h=20 NMSE）

每条件 8 个 episode × 10 个起点（每步长 n=80）；完整 h=1/5/10/20 见各 showcase 目录的 `world_model_summary.csv`。

| 条件 | Hopper h1 / h20 | Walker2d h1 / h20 | Ant h1 / h20 |
|---|---:|---:|---:|
| nominal | 0.0015 / 0.1222 | 0.0261 / 0.3007 | 0.6157 / 0.7714 |
| obs_noise_0.02 | 0.0099 / 0.1521 | 0.0371 / 0.3067 | 96.1327 / 117.4907 |
| obs_noise_0.05 | 0.0537 / 0.3498 | 0.0983 / 0.3549 | 597.0221 / 743.6970 |
| action_noise_0.2 | 0.0081 / 0.5886 | 0.0447 / 0.5253 | 0.6220 / 0.7825 |
| action_delay_2 | 0.0637 / 1.4052 | 0.3618 / 1.0064 | 0.7969 / 0.9045 |
| mass_0.9 | 0.0014 / 0.1240 | 0.0392 / 0.5391 | 0.6986 / 0.7404 |
| mass_1.1 | 0.0018 / 0.2520 | 0.0309 / 0.3846 | 0.7175 / 0.8196 |

观察：

- **Hopper**：标称 h=1 NMSE 0.0015 → h=20 0.1222，2 步动作延迟影响最大（h=20 达 1.4052）。
- **Walker2d**：世界模型标称 h=1 0.0261 → h=20 0.3007，延迟 2 步 h=1 即 0.3618、h=20 为 1.0064；对动作延迟同样敏感。
- **Ant**：标称 h=1 NMSE 0.6157 已明显偏高，说明 12,000 条转移、30 epoch 的集成模型在 105 维观测上拟合不足；对观测噪声（0.02/0.05）出现百倍量级放大，表明模型过度依赖干净观测输入。Ant 世界模型目前只能作为**探索性基线**，不应作为可靠代理模型使用。

## 4. 策略 locomotion 鲁棒性（每条件 5 种子，最多 1000 步）

`fall_rate` 表示在 1000 步上限前因健康条件触发终止（跌倒/截断前终止）的比例；`mean_survival_steps` 为平均存活步数。

| 环境 | 条件 | 平均生存步数 | fall_rate | 平均前进速度 | 平均回报 | 平均控制能耗 |
|---|---|---:|---:|---:|---:|---:|
| Hopper | nominal | 191.8 | 1.00 | 1.843 | 544.1 | 146.1 |
| Hopper | action_delay_2 | 151.2 | 1.00 | 1.855 | 431.4 | 285.4 |
| Walker2d | nominal | 401.0 | 1.00 | 0.529 | 597.2 | 1138.5 |
| Walker2d | obs_noise_0.02 | 699.2 | 0.60 | 0.898 | 1272.7 | 2029.7 |
| Walker2d | action_delay_2 | 163.6 | 1.00 | 0.001 | 181.8 | 550.9 |
| Ant | nominal | 869.8 | 0.20 | 0.542 | 738.5 | 1164.6 |
| Ant | obs_noise_0.02 | 193.4 | 1.00 | 1.101 | 241.4 | 319.8 |
| Ant | action_delay_2 | 330.0 | 0.80 | 0.292 | 169.2 | 449.8 |

完整 7 条件（含 `obs_noise_0.05`、`action_noise_0.2`、`mass_0.9/1.1`）见：

- Hopper：[showcase/hopper_world_model/report.html](showcase/hopper_world_model/report.html)
- Walker2d：[showcase/walker2d_world_model/report.html](showcase/walker2d_world_model/report.html)
- Ant：[showcase/ant_world_model/report.html](showcase/ant_world_model/report.html)

观察：

- **Walker2d**：80k 步 SAC 策略标称平均生存 401 步（5/5 均在 1000 步前终止），说明策略尚未完全收敛；2 步动作延迟将生存步数压到 163.6、前进速度接近 0。`obs_noise_0.02` 与 `mass_0.9` 下生存步数反而高于标称（699.2 / 708.2），属于单种子 5 回合的随机波动，不能解读为噪声有益。
- **Ant**：标称平均生存 869.8 步（4/5 达到 1000 步上限），但对观测噪声非常敏感（0.02 → 193.4 步），2 步延迟降至 330.0 步、回报 169.2；质量 0.9/1.1 倍摄动影响较小。

## 5. 局限

- Walker2d 与 Ant 只训练了单种子 80k 步 SAC，未做超参搜索或多随机种子训练；Walker2d 标称成功率低只是当前检查点水平。
- Ant 观测 105 维、世界模型仅 12,000 条转移，标称 NMSE 偏高且对观测噪声极敏感；需要更多数据/更强模型结构才能作为可用代理模型。
- `mass` 摄动通过统一缩放 body mass 实现，未建模摩擦、关节阻尼、执行器延迟等更多域偏移。
- 尚未接入人形机器人（如 Unitree G1 / Humanoid）或已训练好的 MPC 控制器；MuJoCo 倒立摆上的 CEM/MPC 规划器仍为实验性（正式测试 0/5 标称成功）。
- 所有结果均为仿真基线，不等同于真实足式/四足机器人部署验证。
