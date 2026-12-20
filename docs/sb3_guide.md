# Stable-Baselines3 训练与接入

## 安装

```bash
# CPU 版 PyTorch（有 CUDA 的环境可按 PyTorch 官方方式安装）
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[rl]"
# 如要同时训练 MuJoCo 倒立摆小车：
pip install -e ".[rl,mujoco]"
```

本项目在 Python 3.14、torch 2.16.0+cpu、stable-baselines3 2.9.2、mujoco 4.2.0 上验证过训练、保存、加载与评测回环。

## 训练 PPO / SAC / TD3 / DDPG

```bash
rlcb train-sb3 --algo ppo  --env double_integrator --timesteps 50000 --seed 0 --out models/ppo_double_integrator.zip
rlcb train-sb3 --algo sac  --env double_integrator --timesteps 50000 --seed 0 --out models/sac_double_integrator.zip
rlcb train-sb3 --algo td3  --env double_integrator --timesteps 50000 --seed 0 --out models/td3_double_integrator.zip
rlcb train-sb3 --algo ddpg --env double_integrator --timesteps 50000 --seed 0 --out models/ddpg_double_integrator.zip
```

训练默认值见 `training/sb3.py`：小型 MLP `[64, 64]`、`device="auto"`（有 CUDA 时自动使用 GPU，也可用 `--device cuda` / `--device cpu` 显式指定），可通过 `--algo-kwargs` 覆盖，例如：

```bash
# 在 4090 服务器上显式使用 GPU
rlcb train-sb3 --algo ppo --env double_integrator --timesteps 100000 --device cuda \
  --algo-kwargs '{"n_steps": 1024, "batch_size": 128, "learning_rate": 0.0005}'
```

评测加载模型时同样会自动选择设备；在 YAML 中也可以写 `device: cuda`（或 `cpu`）。

`--env-kwargs` 用于传入对象参数，例如 `'{"target": 1.0, "mass": 1.2}'`。

在 MuJoCo 倒立摆小车上训练：

```bash
rlcb train-sb3 --algo ppo --env mujoco_inverted_pendulum --timesteps 50000 --seed 0 --out models/ppo_mujoco_inverted_pendulum.zip
rlcb train-sb3 --algo sac --env mujoco_inverted_pendulum --timesteps 50000 --seed 0 --out models/sac_mujoco_inverted_pendulum.zip
rlcb run --config configs/mujoco_pendulum_rl.yaml --out runs/mujoco-pendulum-rl --overwrite
```

该对象观测为 4 维 `[cart_error, cart_velocity, pole_angle, pole_velocity]`，动作为归一化力 `[-1, 1]`（映射到 ±300 N），Gymnasium `InvertedPendulum-v5` 的健康终止条件被改造为 `fell` 标记，回合保持固定 5 s 时域。

## 在鲁棒性评测中使用 RL 模型

`configs/sb3_comparison.yaml` 演示了把四个 SB3 模型与 PID/LQR 放在一起评测。模型按 `model_path` 加载；`envs` 字段限制模型只作用于训练它的对象。

```yaml
policies:
  - name: pid
  - name: lqr
  - name: ppo
    model_path: models/ppo_double_integrator.zip
    envs: [double_integrator]
  - name: sac
    model_path: models/sac_double_integrator.zip
    envs: [double_integrator]
```

运行：

```bash
rlcb run --config configs/sb3_comparison.yaml --out runs/sb3-comparison --overwrite
```

## 关于训练预算的说明

- SB3 训练结果高度依赖预算与超参数。仓库的冒烟验证使用很小步数确认接口可用，不代表最终性能。
- 评测平台的职责是**测量**策略在标称与扰动工况下的差异，而不是保证某个算法收敛。训练不足的策略出现稳态偏差、超调或高控制能耗，正是评测应暴露的现象。
- 建议为每个算法记录训练配置与模型路径，并在报告中同时给出种子数、训练步数与成功率，避免只比较单一均值。

## 轻量 CEM 基线（无需 PyTorch）

`training/cem.py` 移植了原延迟控制原型的 CEM 搜索，用于没有深度学习依赖时的学习型策略演示：

```bash
rlcb train-cem --out models/cem_double_integrator.npz --seeds 0,1,2 --generations 14
```

在配置中以如下方式接入：

```yaml
policies:
  - name: cem
    weights_path: models/cem_double_integrator.npz
    envs: [double_integrator]
```

## 与 Gymnasium / MuJoCo 的关系

- 所有内置对象都继承或实现 `gymnasium.Env` 的观测/动作空间接口，因此可直接交给 Stable-Baselines3 训练。
- 三个基础对象为纯 NumPy 物理模型，保证普通笔记本与 CI 上可复现；`mujoco_inverted_pendulum` 已通过 Gymnasium MuJoCo `InvertedPendulum-v5` 接入，使用可选 `[mujoco]` 依赖，支持 LQR 与 SB3 策略、延迟/噪声/质量摄动评测，并出现在 `configs/mujoco_pendulum.yaml` 与 `configs/mujoco_pendulum_rl.yaml` 中。
- 更复杂的 MuJoCo 足式/人形环境（如 Hopper、HalfCheetah、宇树 G1/GO2 风格任务）需要生存时间、速度跟踪等 locomotion 指标族，计划在后续版本通过扩展适配器接入，见 [roadmap.md](roadmap.md)。
