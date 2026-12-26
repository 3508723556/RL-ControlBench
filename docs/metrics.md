# 指标定义

设一个回合约有 `T` 个控制步，采样周期为 `dt`，记录 `T+1` 个误差样本 `e_0, ..., e_T`（含 `t=0`）与 `T` 个实际作用于对象的物理控制量 `u_0, ..., u_{T-1}`（经过延迟、噪声、扰动与限幅之后）。

误差定义：`e_k = x_k - target`；内置倒立摆为归一化摆角 `wrap(theta_k - target)`，`target` 固定为 0（直立）。MuJoCo 倒立摆小车以**小车位置误差** `x_k - target` 作为标量跟踪误差，杆角超过 0.2 rad 记为 `fell`；即使跌倒也继续仿真到固定时域，从而保证不同策略的 RMSE 使用同样长度的轨迹。MuJoCo 的观测噪声会同时加到 `[cart_error, cart_velocity, pole_angle, pole_velocity]` 四个通道，噪声标准差以各通道自身单位解释。

| 指标 | 字段名 | 定义 |
|---|---|---|
| RMSE | `rmse` | `sqrt(mean(e_1^2, ..., e_T^2))`，不包含初始样本 `e_0` |
| IAE | `iae` | `sum(\|e_1\|, ..., \|e_T\|) * dt` |
| 超调量 | `overshoot_pct` | `100 * max(0, max_k(-sign(e_0) * e_k)) / \|e_0\|`，`k=1..T`；分母是初始偏差，`e_0 = 0` 时记 0 |
| 调节时间 | `settling_time_s` | 进入容差带 `\|e\| <= tolerance` 并保持 `settle_dwell_s` 的最早时刻；不满足时为空值 |
| 控制能耗 | `control_energy` | `sum(u_k^2) * dt`，单位为物理控制单位的平方秒 |
| 控制变化量 | `control_variation` | `sum(\|u_k - u_{k-1}\|)`，`u_{-1}=0` |
| 峰值控制 | `max_abs_control` | `max_k \|u_k\|` |
| 最终误差 | `final_abs_error` | `\|e_T\|` |
| 是否稳定 | `settled` | 存在 `s <= T - dwell_steps`，使所有 `k >= s` 满足 `\|e_k\| <= tolerance` |
| 是否成功 | `success` | `settled and not fell and not diverged` |
| 跌倒 | `fell` | 倒立摆任一时刻 `abs(wrap(theta)) > pi/2`，MuJoCo 小车按杆角阈值判定 |
| 发散 | `diverged` | 状态、误差或控制量出现非有限值 |

## 调节时间的边界条件

`dwell_steps = round(settle_dwell_s / dt)`。令 `last_outside` 为最后一个 `|e_k| > tolerance + 1e-12` 的下标，`s = last_outside + 1`（若不存在则为 0）。仅当 `s <= T - dwell_steps` 时判定稳定，调节时间为 `s * dt`。

这意味着误差必须从 `s` 一直保持在容差带内直到回合结束，覆盖至少 `dwell_steps` 个采样间隔。

## 聚合与置信区间

开启[多容差敏感性分析](sensitivity.md)后，逐回合表另存 `dwell_peak_abs_error`、`dwell_steps`、`dt_s` 与 `base_tolerance`。末段峰值用于同一持续时间下的容差复评，原始成功率与控制指标第 2 版的定义保持一致。

按 `env × policy × condition` 分组。自控制指标第 2 版起，`manifest.json` 标有 `control_metrics_version: 2`。每个指标的均值只用有限值，样本标准差用 `ddof=1`，不足两个值时留空。

- `n` 是运行次数，`*_n` 是该指标的有效记录数。分组的 `n_effective` 反映实验设计中的独立场景数，不能跨策略或工况直接相加。
- `sampling=fixed` 表示没有启用随机源。重复运行可用于检查复现性，每组按一个场景计，所有置信区间留空。固定延迟、常值或正弦扰动、固定质量倍率本身都不引入随机性。
- `sampling=randomized` 表示初态、噪声、延迟抖动、参数区间或策略中有随机源。每组按不同种子计数。仅凭 RMSE 或成功标记相同，无法判定为重复采样。
- 对独立随机回合，`success`、`settled`、`fell`、`diverged` 使用 Wilson 95% 区间。3/5 的区间约为 23.07%～88.24%，5/5 约为 56.55%～100%。连续量至少有两个有效值才计算 `mean ± t_{0.975, n−1} × std / sqrt(n)`，这里的 n 取该指标的有效记录数。
- 区间列为 `*_ci95_low`、`*_ci95_high`。同一初态下的策略结果相互配对，单组区间不能替代配对差异检验。
- `control_variation` 从零输入开始计数。例如 `[1, 1]` 的总变化量是 1。旧版多步轨迹漏算了首次变化。重绘旧报告会保留旧统计量，请重跑实验后再比较。

`settling_time_s` 在未稳定的回合为空，因此它的均值是**条件均值**（仅在稳定回合上的平均）；请同时参考 `success_mean`，不要把它误读为所有回合都达到该调节时间。

## 解读建议

- RMSE 与超调量反映动态品质；控制能耗反映执行代价；成功率与调节时间反映任务完成度。
- 对倒立摆，成功判定同时要求稳定与未跌倒；仅用最终误差无法区分“中途跌倒后回到直立”的情况。
- 比较策略时应同时查看 `summary.csv` 的置信区间宽度与 `success_mean`；种子数较少时区间较宽。
