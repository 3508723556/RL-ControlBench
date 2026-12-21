# MuJoCo Hopper 足式运动：世界模型与策略鲁棒性指南

v1.1.0 起，RL-ControlBench 的世界模型评测不再只覆盖 2 维小车倒立摆，新增 **MuJoCo `Hopper-v5`** 足式运动链路：训练并评测 SAC 行为策略，在其轨迹上训练动力学集成世界模型，并在观测噪声、动作噪声、动作延迟与质量摄动下同时评测**世界模型开环 rollout 误差**和**策略 locomotion 指标**。

## 1. 环境与模型

- 环境：Gymnasium `Hopper-v5`，观测 11 维、动作 3 维（归一化力矩）；`HopperPerturbedEnv` 通过缩放 MuJoCo `body_mass` 实现质量摄动。
- 行为策略：Stable-Baselines3 SAC（MLP 256×256），120,000 步训练，检查点 `models/sac_hopper.zip`（约 3.0MB，本地 CPU/GPU 训练约 709 秒，RTX 4090 评测）。
- 世界模型：5 个 MLP 组成的动力学集成（hidden 256，输入 14 维 = 11 状态 + 3 动作，输出 11 维状态增量），60 个 episode × 200 步 = **12,000 条转移**，验证损失 **0.00139867**；4090 上数据采集 6.16 秒、训练与保存共 8.65 秒；检查点 `models/world_model_mujoco_hopper.pt`。
- 数据采集时设置 `terminate_when_unhealthy=False` 并固定 200 步，以保留失败/失衡附近的多样化转移；策略鲁棒性评测则使用默认的健康终止（`terminate_when_unhealthy=True`）。

## 2. 复现命令

```bash
# 训练 SAC 策略（约 12 分钟，CPU/GPU；已在仓库提供训练好的检查点，可跳过）
rlcb train-hopper-policy --timesteps 120000 --out models/sac_hopper.zip --device auto

# 采集 Hopper 轨迹并训练世界模型
rlcb train-hopper-world-model \
  --policy models/sac_hopper.zip \
  --out models/world_model_mujoco_hopper.pt \
  --episodes 60 --steps 200 --epochs 30 --hidden 256 --ensemble-size 5 \
  --seed 0 --explore-std 0.1 --device cuda:0

# 世界模型 rollout + 策略鲁棒性评测
rlcb eval-hopper \
  --policy models/sac_hopper.zip \
  --world-model models/world_model_mujoco_hopper.pt \
  --out runs/hopper-world-model \
  --episodes 8 --steps 200 --starts 10 --horizons 1,5,10,20 \
  --policy-episodes 5 --policy-steps 1000 --seed 0 --device cuda:0 --overwrite
```

## 3. 世界模型多步 rollout 误差

评测条件：`nominal`、`obs_noise_0.02`、`obs_noise_0.05`、`action_noise_0.2`、`action_delay_2`、`mass_0.9`、`mass_1.1`；每条件 8 个 episode × 10 个起点（每步长 n=80）。

归一化状态 MSE（NMSE，均值）：

| 条件 | h=1 | h=5 | h=10 | h=20 |
|---|---:|---:|---:|---:|
| nominal | 0.0015 | 0.0103 | 0.0203 | 0.1222 |
| obs_noise_0.02 | 0.0099 | 0.0207 | 0.0387 | 0.1521 |
| obs_noise_0.05 | 0.0537 | 0.0802 | 0.1293 | 0.3498 |
| action_noise_0.2 | 0.0081 | 0.0387 | 0.1036 | 0.5886 |
| action_delay_2 | 0.0637 | 0.3211 | 0.4984 | 1.4052 |
| mass_0.9 | 0.0014 | 0.0107 | 0.0236 | 0.1240 |
| mass_1.1 | 0.0018 | 0.0152 | 0.0259 | 0.2520 |

观察：

- 标称预测误差随开环步长增长：h=1 NMSE 0.0015 → h=20 0.1222；
- 2 步动作延迟影响最大（h=1 即 0.0637，h=20 达 1.4052），说明世界模型对动作时序错位非常敏感；
- 观测噪声 0.05 与动作噪声 0.2 显著放大长时域误差；质量 0.9/1.1 倍摄动的误差增长相对较小，但 h=20 仍有明显偏离。

## 4. 策略 locomotion 鲁棒性

`fall_rate` 表示在 1000 步上限前因 Hopper 健康条件触发终止（跌倒）的比例；由于当前 SAC 策略平均约 190 步后会失衡，所有条件下 `fall_rate=1.0`，因此**平均生存步数**比 fall_rate 更有区分度。每条件 5 个种子。

| 条件 | 平均生存步数 | fall_rate | 平均前进速度 | 平均回报 | 平均控制能耗 |
|---|---:|---:|---:|---:|---:|
| nominal | 191.8 | 1.0 | 1.843 | 544.1 | 146.1 |
| obs_noise_0.02 | 191.0 | 1.0 | 1.846 | 542.2 | 181.8 |
| obs_noise_0.05 | 187.4 | 1.0 | 1.875 | 537.6 | 229.8 |
| action_noise_0.2 | 183.8 | 1.0 | 1.866 | 525.7 | 179.7 |
| action_delay_2 | 151.2 | 1.0 | 1.855 | 431.4 | 285.4 |
| mass_0.9 | 195.2 | 1.0 | 1.883 | 561.7 | 155.6 |
| mass_1.1 | 193.4 | 1.0 | 1.796 | 539.5 | 149.6 |

观察：

- 动作延迟 2 步对生存步数与回报影响最大（191.8 → 151.2 步，回报 544.1 → 431.4），控制能耗也明显上升；
- 观测噪声与动作噪声造成中等程度退化；质量 0.9–1.1 倍摄动对当前策略影响较小；
- 平均前进速度在各条件下相对稳定（约 1.8–1.9），但这是“存活期间平均速度”，不能脱离生存步数单独解读。

完整报告：[showcase/hopper_world_model/report.html](showcase/hopper_world_model/report.html)；数据：[world_model_summary.csv](showcase/hopper_world_model/world_model_summary.csv)、[policy_summary.csv](showcase/hopper_world_model/policy_summary.csv)。

## 5. 局限

- 行为策略只训练了单一 SAC 种子（120k 步），未做超参搜索；平均生存步数较短只反映当前检查点水平；
- 世界模型用 12,000 条转移训练，未在 Hopper 上训练模型内策略或 MPC 控制器，目前只做预测误差与策略鲁棒性评测；
- 质量摄动通过统一缩放 body mass 实现，未建模摩擦、关节阻尼、执行器延迟等更多域偏移；
- 仍属于仿真基线，不等同于真实足式机器人部署验证。
