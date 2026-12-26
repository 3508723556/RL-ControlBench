# 架构与扩展方式

## 数据流

```text
YAML / Python ExperimentConfig
        │
        ├── condition_from_dict ──> ConditionSpec (delay/noise/disturbance/perturbation)
        │
        └── run_experiment
              ├── make_env(env_id, ...) ──> ControlEnv
              ├── RobustControlEnv(env, condition)
              ├── make_policy(spec, env) ──> Policy (PID / LQR / CEM / SB3)
              ├── run_episode ──> EpisodeRecord (metadata, metrics, trajectory)
              └── summarize_episodes ──> summary DataFrame (mean, std, 95% CI)
                        │
                        ├── episodes.csv / summary.csv / trajectories.npz
                        ├── config.resolved.json / manifest.json
                        └── build_outputs
                              ├── generate_all_plots ──> plots/*.png, *.pdf, .html
                              └── report.{pdf,xlsx,tex,html}
```

## 关键模块

| 路径 | 职责 |
|---|---|
| `envs/base.py` | `ControlEnv`：固定时域 Gymnasium 环境，统一观测 `[error, rate]`、归一化动作、奖励与信息字典 |
| `envs/*.py` | 三个物理对象；提供 `linearize()`、`equilibrium_control()`、`default_pid_params()`、`default_lqr_weights()` |
| `envs/mujoco_pendulum.py` | 可选 MuJoCo 适配器：包装 Gymnasium `InvertedPendulum-v5`，输出四维观测与归一化力输入，支持质量/阻尼/执行器摄动与解析线性化 |
| `embodied/perturbations.py` | 具身策略的图像（亮度/对比度/噪声/模糊/遮挡/相机丢失）、语言（改写/错字/干扰/指令劫持/截断）与动作（FIFO 延迟/噪声）扰动 |
| `embodied/vla_eval.py` | 通用 LeRobot VLA 闭环评测（SmolVLA / SmolVLA-Plus / pi0）：策略工厂加载、相机键重映射、跨套件参数覆盖、分片合并、跨模型对比，输出 CSV/JSON/PNG/HTML |
| `embodied/vla_scorecard.py` | VLA 鲁棒性评分卡：标称成功、平均扰动成功、最差条件、性能下降与保持率，输出 CSV/PNG/HTML |
| `embodied/vla_stats.py` | 匹配种子配对统计：严格键匹配、聚类 bootstrap 95% CI、双侧符号翻转置换检验，输出 CSV/森林图/HTML |
| `embodied/world_model.py` | 动力学集成网络训练/保存/加载与实验性 CEM/MPC 规划器 `WorldModelMPCPolicy` |
| `embodied/world_model_policy.py` | 在动力学模型内用可微 rollout 训练的 `WorldModelPolicy`（model-based policy optimization） |
| `embodied/world_model_eval.py` | 世界模型多步开环 rollout 误差评测：观测噪声、动作噪声、动作延迟、质量摄动，输出 CSV/HTML/PNG |
| `embodied/locomotion_world_model.py` | MuJoCo Hopper 足式运动：质量摄动包装器、SAC 策略训练、动力学世界模型、rollout 误差与 survival/velocity/return/energy 评测 |
| `controllers/base.py` | `Policy` 协议：`reset(seed=None)` 与 `act(observation) -> shape-(1,)` |
| `controllers/pid.py` | 条件积分抗饱和 PID；微分项直接使用观测中的速率 |
| `controllers/lqr.py` | 连续时间 CARE 求增益；含平衡点前馈 `u_eq` |
| `controllers/sb3_adapter.py` | `SB3Policy` 与模型加载；仅在调用时导入可选依赖 |
| `controllers/mlp.py` | 4H 参数 tanh 策略与 `.npz` 读写 |
| `robustness/config.py` | `DisturbanceSpec`、`ConditionSpec` 与字典解析 |
| `robustness/wrapper.py` | `RobustControlEnv`：扰动采样、延迟队列、噪声与扰动注入、信息透传 |
| `evaluation/metrics.py` | 指标公式与边界处理 |
| `evaluation/aggregation.py` | 按采样方式分组，比例用 Wilson 区间，连续量用 Student-t 区间 |
| `evaluation/runner.py` | 实验循环、公共随机数、落盘与 manifest |
| `evaluation/outputs.py` | 从运行目录生成图与报告，可由 `rlcb report` 单独调用 |
| `plotting/` | 论文风格设置、鲁棒性曲线、对比柱状图、Pareto 图、轨迹带、Plotly |
| `reporting/` | PDF（Matplotlib PdfPages）、Excel（openpyxl）、LaTeX（booktabs/vector PDF）、HTML |
| `training/` | CEM 向量化搜索与 Stable-Baselines3 训练包装 |
| `web/` | FastAPI 只读与演示运行 API、自包含仪表盘 HTML |
| `presets.py` | `build_demo_config`：与 `configs/demo.yaml` 等价的程序化演示 |

## 扩展一个新被控对象

1. 在 `envs/` 新建类继承 `ControlEnv`，实现：
   - `default_parameters()` 与 `_validate_parameters()`
   - `_integrate(state, action_norm, dt)`（精确离散化或 RK4）
   - `linearize()` 与 `equilibrium_control()`
   - 可选 `tracking_error()`、`is_fallen()`、`reward_weights()`、`default_pid_params()`、`default_lqr_weights()`
2. 在 `envs/__init__.py` 的 `ENV_REGISTRY` 中注册。
3. 在 `tests/test_envs.py` 补充接口、动力学与线性化测试。

## 扩展一个新控制器

实现 `Policy.reset`（有内部状态时）与 `Policy.act`，返回归一化动作；在 `controllers/__init__.py` 的 `make_policy` 中注册名称。若为外部模型，建议像 `SB3Policy` 一样把重依赖延迟到加载时导入，保证核心包轻量。

## 扩展一种扰动

- 若为输入通道扰动：扩展 `DisturbanceSpec` 的 `kind` 与 `value_at(t)`。
- 若为观测/动作通道算子：在 `RobustControlEnv.step/reset` 中按固定顺序接入，并在 `episodes.csv` 增加对应元数据列。

当前执行顺序：`策略动作 → 限幅 → 动作噪声 → 延迟（固定或抖动） → 外扰叠加 → 限幅 → 被控对象 → 观测噪声`。

MuJoCo 适配器与 `ControlEnv` 采用相同的鸭子类型协议（`observation_space`、`action_space`、`dt`、`n_steps`、`tolerance`、`settle_dwell_s`、`parameters/set_parameters`、`reset/step`、`linearize/default_lqr_weights`），因此无需改动运行器与报告层即可接入；PID 仍只读取前两维 `[error, rate]`，对四维小车对象默认不保证稳定，MuJoCo 示例配置使用 LQR 与 RL 策略。

## 确定性约定

- 每个回合的种子由 `(replicate_seed, env_index, condition_index)` 生成，不含策略索引，保证策略间公共随机数。
- `SeedSequence` 再派生环境种子、扰动种子、噪声种子；扰动因子在区间内均匀采样，固定倍率时不使用随机数。
- `manifest.json` 记录配置 SHA-256、种子列表、版本、时间与平台，可用于核对复现条件。
- 浮点结果的最后几位可能因平台（NumPy/BLAS 版本）略有差异；同一环境下结果可逐位复现。
