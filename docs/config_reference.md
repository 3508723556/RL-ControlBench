# 实验配置参考

实验由 YAML 描述，使用 `rlcb validate --config FILE` 校验，`rlcb run --config FILE` 执行。解析后的完整配置写入运行目录的 `config.resolved.json`。

## 顶层字段

| 字段 | 说明 |
|---|---|
| `name` | 实验名称，决定默认输出目录 `runs/<name>` |
| `description` | 写入报告的可选说明 |
| `seeds` 或 `n_seeds` + `seed` | 随机种子列表，或从 `seed` 起生成 `n_seeds` 个连续种子；必须唯一且非负 |
| `environments` | 环境列表；每项含 `name` 以及传给环境构造函数的参数 |
| `policies` | 策略列表；字符串（如 `pid`）或含 `name` 的映射 |
| `conditions` | 显式工况列表；可只写 `- name: nominal` |
| `sweep` | 可选扫描定义，展开为额外工况 |
| `output` | 输出开关与格式 |

## 环境参数

前三种 NumPy 环境支持 `initial_state_std`。两个分量分别是初始位置和速度（倒立摆为角度和角速度）的标准差，必须有限且非负。每个分量独立按以 `initial_state` 为均值的正态分布抽样。默认 `[0, 0]` 保持原初态，MuJoCo 仍使用 `reset_noise_scale`。

使用实验运行器时，同一环境序号和种子对应的初态在策略和工况间复用。噪声和参数摄动沿用各工况的随机流。可从 `episodes.csv` 读取 `initial_state`，或用 `initial_state_seed` 调用相同 NumPy 环境的 `reset(seed=...)` 复现随机初态。完整示例见 [100 组初态对照](../configs/cem_randomized_starts.yaml)。

```yaml
environments:
  - name: double_integrator
    mass: 1.0
    u_max: 6.0
    target: 1.0
    initial_state: [0.0, 0.0]
    initial_state_std: [0.2, 0.1]  # 设为 [0, 0] 可固定初态
    dt: 0.05
    horizon_s: 4.0
    tolerance: 0.02
    settle_dwell_s: 0.5
  - name: spring_damper
    mass: 1.0
    stiffness: 4.0
    damping: 0.6
    u_max: 20.0
    target: 0.0
    initial_state: [1.0, 0.0]
  - name: inverted_pendulum
    mass: 0.5
    length: 0.5
    gravity: 9.81
    damping: 0.05
    u_max: 2.0
    target: 0.0
    initial_state: [0.25, 0.0]
    horizon_s: 5.0
    tolerance: 0.05
  - name: mujoco_inverted_pendulum   # 需要 pip install -e ".[mujoco]"
    reset_noise_scale: 0.1           # 初始 x/theta/速度在 ±0.1 内均匀采样
    horizon_s: 5.0
    tolerance: 0.05
    fall_angle_rad: 0.2
```

`mujoco_inverted_pendulum` 的时间步固定为 MuJoCo 环境的 `dt=0.04 s`（不可覆盖），观测为 `[cart_error, cart_velocity, pole_angle, pole_velocity]`，动作归一化到 `[-1, 1]` 后乘以 `u_max`（默认 300 N）。可摄动参数为 `mass`、`damping`、`u_max`。

环境名称必须唯一；不同环境可以共享同一个 `name` 之外的参数名。

## 策略配置

```yaml
policies:
  - name: pid
    params: {kp: 12.0, ki: 0.2, kd: 5.0}
  - name: lqr
    params: {q: [10.0, 1.0], r: 0.2}
  - name: ppo
    model_path: models/ppo_double_integrator.zip
    label: ppo-50k
    envs: [double_integrator]
  - name: cem
    weights_path: models/cem_double_integrator.npz
    envs: [double_integrator]
```

- `pid`、`lqr` 的参数未给出时使用环境提供的默认值。
- `ppo/sac/td3/ddpg` 需要 `model_path`；`cem`（或 `mlp`）需要 `weights_path`。
- `label` 用于结果表中的策略显示名；同一实验中建议唯一。
- `envs` 可限制策略只适用于指定环境，便于把仅在某一对象上训练的 RL 模型与其他对象上的经典控制器放在同一配置中。

## 工况与鲁棒性字段

```yaml
conditions:
  - name: nominal
  - name: delay-constant
    delay_steps: 2
    delay_jitter: 0
    obs_noise_std: 0.05
    action_noise_std: 0.02
    disturbance:
      kind: constant       # none | constant | sine | impulse
      amplitude: 0.1       # 归一化执行器单位
      frequency_hz: 0.5    # sine 使用
      start_s: 0.0
      duration_s: null     # impulse 必须给出有限时长
      phase_rad: 0.0
    perturbation:
      mass: [0.8, 1.2]     # 每回合在相对倍率区间内均匀采样
      stiffness: 1.1       # 标量表示固定倍率
```

`delay_steps` 与 `delay_jitter` 必须是非负整数，且 `delay_steps + delay_jitter` 不超过环境回合步数。`delay_jitter > 0` 时每步从 `[max(0, delay_steps - delay_jitter), delay_steps + delay_jitter]` 均匀采样整数延迟；实际延迟记录在回合信息的 `delay_steps_applied` 中，回合表记录标称 `delay_steps` 与 `delay_jitter`。`perturbation` 的键必须是对象可写参数（`mass`、`u_max`、`stiffness`、`damping`、`length`、`gravity` 等）；`u_max` 的摄动等价于执行器能力变化。对象专属参数扫描应使用单独的单对象配置（如 `configs/mujoco_pendulum.yaml`）。

## 扫描展开

OFAT（单因素轮换，默认）：

```yaml
sweep:
  mode: ofat
  baseline:
    disturbance: {kind: constant, amplitude: 0.0}
  factors:
    delay_steps: [0, 1, 2, 3, 4, 5]
    delay_jitter: [0, 1, 2]
    perturbation.mass: [0.7, 0.85, 1.0, 1.15, 1.3]
```

每个 `factors` 键依次变化，生成条件名 `key=value`，并记录 `sweep_factor` 与 `sweep_value` 供画图使用。点号路径可设置嵌套字段（如 `disturbance.amplitude`、`perturbation.mass`）。

全因子网格：

```yaml
sweep:
  mode: grid
  factors:
    delay_steps: [0, 2]
    obs_noise_std: [0.0, 0.1]
```

生成 4 个条件，名称为 `delay_steps=0__obs_noise_std=0.0` 等；网格模式不生成单因素鲁棒性曲线。

## 输出选项

```yaml
output:
  save_trajectories: true
  plots: true
  formats: [pdf, xlsx, tex, html]
```

`formats` 可取 `pdf`、`xlsx`、`tex`、`html` 的任意子集；设为空列表则只写 CSV/NPZ/JSON。

## 运行目录产物

| 文件 | 内容 |
|---|---|
| `episodes.csv` | 每回合一行：元数据、扰动因子、应用参数、轨迹键与全部指标 |
| `summary.csv` | 按工况聚合的均值、标准差、95% CI 与样本数 |
| `trajectories.npz` | 键为 `<trajectory_key>::<array>` 的压缩数组 |
| `config.resolved.json` | 含展开后全部条件的完整配置 |
| `manifest.json` | 版本、时间、Python/平台、配置哈希、产物清单 |
| `plots/` | PNG/PDF 图与 Plotly 交互页 |
| `report.pdf/.xlsx/.tex/.html` | 报告 |

若输出目录非空且未指定 `--overwrite`，运行器会拒绝覆盖。

## 命令行覆盖

`rlcb vla-eval` 可在不修改 YAML 的情况下覆盖常用字段：`--task-suite`、`--task-ids`、`--episodes`、`--episode-start`、`--max-steps`、`--action-steps`、`--model-path`、`--seed`、`--name`、`--lora-path`。其中 `--seed` 会覆盖配置中的 `seed`，`--lora-path` 会加载 `train-vla-lora` 产出的策略权重 LoRA 适配器；实际解析结果写入运行目录的 `config.resolved.json`。

`rlcb train-vla-lora` 的训练选项包括：`--task-ids`、`--frames-per-task`、`--steps-per-episode`、`--steps`、`--batch-size`、`--rank`、`--alpha`、`--lr`、`--corrupt-fraction`、`--random-patch-prob`、`--clean-weight`、`--corrupt-weight`、`--clean-penalty-weight`、`--grad-clip-norm`、`--corrupt-views`、`--corruption-aggregation {mean,max}`、`--val-every`、`--max-clean-ratio`、`--clean-tol`、`--seed`、`--device`、`--out`。训练默认保留 12 帧留出验证集，并在满足 clean 动作 MSE 约束的检查点中保存验证扰动动作 MSE 最低者；`--corrupt-views 2 --corruption-aggregation max` 实现双扰动视图最坏情况训练（v4 消融），`--adversarial-steps 2 --adversarial-epsilon 0.03137255 --adversarial-lr 0.00784314` 开启端到端全图 l_inf PGD 对抗训练（v5），`--lora-path` 同时支持在 YAML 中直接写 `lora_path`。

## 内置配置

| 配置 | 用途 |
|---|---|
| `configs/demo.yaml` | 三个基础对象 × PID/LQR × 5 类 OFAT 扫描（28 工况） |
| `configs/cem_delay_comparison.yaml` | 双积分器 PID/LQR 与仓库自带 CEM 权重的延迟对比 |
| `configs/sb3_comparison.yaml` | 双积分器上 PPO/SAC/TD3/DDPG 与 PID/LQR 对比（需先训练模型） |
| `configs/stochastic_delay.yaml` | 固定延迟 + 随机抖动延迟 `delay_jitter` 演示 |
| `configs/spring_damper_parameters.yaml` | 弹簧阻尼器刚度/阻尼/质量相对摄动扫描 |
| `configs/inverted_pendulum_parameters.yaml` | 倒立摆摆长/阻尼/重力相对摄动扫描 |
| `configs/mujoco_pendulum.yaml` | MuJoCo 倒立摆小车两种 LQR 整定的延迟/噪声/质量扫描 |
| `configs/mujoco_pendulum_rl.yaml` | MuJoCo 倒立摆小车上 LQR 与 PPO/SAC 对比（需先训练模型） |
| `configs/mujoco_pendulum_world_model.yaml` | MuJoCo 倒立摆小车上两种 LQR 与 `WorldModelPolicy` 对比（延迟/噪声/质量摄动，195 回合） |
| `configs/vla_libero_smoke.yaml` | SmolVLA + LIBERO 温和扰动 1 回合冒烟（需 `[vla]` 与 CUDA） |
| `configs/vla_libero_stress.yaml` | SmolVLA + LIBERO 3 初始状态压力测试（模糊、遮挡、相机丢失、语言劫持、动作延迟/噪声） |
| `configs/vla_libero_multitask.yaml` | SmolVLA + LIBERO 三任务（0/4/7）× 2 初始状态 × 6 工况多任务评测 |
| `configs/vla_libero_attacks.yaml` | 相机平移/旋转、无关指令替换与组合攻击压力测试 |
| `configs/vla_libero_full.yaml` | SmolVLA + LIBERO Spatial 全 10 任务 × 3 初始状态 × 7 工况（210 回合） |
| `configs/vla_libero_smolvla_hf.yaml` | 第二 SmolVLA 检查点（HuggingFaceVLA）× 任务 0/4/7 × 2 初始状态 × 5 工况 |
| `configs/vla_libero_pi0.yaml` | π0 微调检查点 × 任务 0/4/7 × 2 初始状态 × 5 工况（同配置可用 `--task-suite` 跨套件） |
| `configs/vla_libero_plus.yaml` | SmolVLA-Plus（LIBERO-Plus 微调）× 任务 0/4/7 × 2 初始状态 × 5 工况 |
| `configs/vla_crosssuite_smolvla.yaml` | SmolVLA base 跨套件评测配置（默认 Object，可用 `--task-suite`/`--max-steps` 覆盖） |
| `configs/vla_compound_adaptive.yaml` | LIBERO Goal 复合多扰动（视觉+动作、传感器+语言）与黑盒自适应视觉补丁试点配置 |
| `configs/vla_compound_strength.yaml` | 复合扰动强度对照：mild / medium / strong 视觉+动作组合与 sensor+language（Goal，n=12/条件） |
| `configs/vla_operational_audit.yaml` | 运行遥测审计：clean / blur / delay / language / strong compound / sensor+language（Goal，n=12/条件；记录动作平滑度、饱和率、分位延迟与峰值显存） |
| `configs/vla_lora_eval.yaml` | 策略权重 LoRA 适配器闭环评估：clean / blur_r8 / action_delay_5 / strong compound / sensor+language（Goal，n=12/条件；配合 `--lora-path` 使用） |
| `configs/vla_lora_baseline_extra.yaml` | 全 10 任务 Goal LoRA 对照的无 LoRA baseline：仅 strong visual+action compound 与 sensor+language（Goal 0–9 × 4 初始状态，n=40/条件） |
| `configs/vla_lora_pgd_linf.yaml` | 全图 l_inf sign-PGD 评估：ε=8/255、步长 2/255、2 步，最大化动作块误差（Goal 0/4/7 × 4 初始状态；与 v5 对抗 LoRA 训练匹配） |
| `configs/vla_adaptive_iterative.yaml` | 迭代式自适应补丁 12 vs 36 查询（Goal，n=6/条件） |
| `configs/vla_defense.yaml` | 防御 v1（CNN purifier / median3+EMA / 12/36 查询防御感知补丁，Goal，n=12/条件） |
| `configs/vla_defense_adaptive.yaml` | 防御自适应补丁分片（与 `vla_defense.yaml` 合并使用；静态分片本身已含全部条件） |
| `configs/vla_defense_v2.yaml` | 防御 v2：`resunet_v2` + `eval_matched` 净化器，复合扰动与 36 查询防御感知补丁（Goal，n=12/条件） |
| `configs/vla_attack_scaling.yaml` | 攻击缩放：72 查询 24px 补丁与 36 查询 32px 补丁（Goal，n=12/条件，无防御） |
| `configs/vla_gradient_attack.yaml` | 白盒梯度自适应补丁攻击（SmolVLA base，Goal n=12，9 候选位置并行 sign-PGD） |
| `configs/vla_gradient_attack_plus.yaml` | SmolVLA-Plus 梯度补丁攻击（7 候选位置以适配 24GB 显存，Goal n=12） |
| `configs/vla_gradient_attack_v3_defended.yaml` | 防御感知白盒梯度补丁：补丁经可微 v3 净化器后反传（SmolVLA base，Goal n=12，9 候选） |
| `configs/vla_gradient_attack_v3_defended_plus.yaml` | SmolVLA-Plus 防御感知梯度补丁（7 候选，Goal n=12） |
| `configs/vla_defense_v3.yaml` | 策略级防御 v3：用冻结 SmolVLA 动作损失训练的净化器（Goal，n=12/条件） |
| `configs/mujoco_pendulum_world_model_mpc.yaml` | MuJoCo 倒立摆 LQR / WorldModelPolicy / 调参后 CEM-MPC 对比（v1.3.0 标称 4/5、能耗偏高） |

足式/四足/人形运动通过 CLI 参数配置（`rlcb train-locomotion-policy` / `train-locomotion-world-model` / `eval-locomotion --env {hopper,walker2d,ant,humanoid}`；`train-hopper-*` / `eval-hopper` 为兼容别名），条件集合定义在 `embodied/locomotion_world_model.py` 的 `default_locomotion_conditions()` / `default_hopper_conditions()`；`train-locomotion-world-model` 支持 `--state-std-floor`（默认 `1e-3`，Ant 推荐 `0.05` 以保护 24 维近常量接触力特征；详见 `docs/locomotion_guide.md` 与 `docs/hopper_guide.md`）。
