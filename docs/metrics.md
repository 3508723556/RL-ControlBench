# 指标定义

设一个回合约有 `T` 个控制步，采样周期为 `dt`，记录 `T+1` 个误差样本 `e_0, ..., e_T`（含 `t=0`）与 `T` 个实际作用于对象的物理控制量 `u_0, ..., u_{T-1}`（经过延迟、噪声、扰动与限幅之后）。

误差定义：`e_k = x_k - target`；内置倒立摆为归一化摆角 `wrap(theta_k - target)`，`target` 固定为 0（直立）。MuJoCo 倒立摆小车以**小车位置误差** `x_k - target` 作为标量跟踪误差，杆角超过 0.2 rad 记为 `fell`；即使跌倒也继续仿真到固定时域，从而保证不同策略的 RMSE 使用同样长度的轨迹。MuJoCo 的观测噪声会同时加到 `[cart_error, cart_velocity, pole_angle, pole_velocity]` 四个通道，噪声标准差以各通道自身单位解释。

| 指标 | 字段名 | 定义 |
|---|---|---|
| RMSE | `rmse` | `sqrt(mean(e_1^2, ..., e_T^2))`，不包含初始样本 `e_0` |
| IAE | `iae` | `sum(|e_1|, ..., |e_T|) * dt` |
| 超调量 | `overshoot_pct` | `100 * max(0, max_k(-sign(e_0) * e_k)) / |e_0|`，`k=1..T`；分母是初始偏差，`e_0 = 0` 时记 0 |
| 调节时间 | `settling_time_s` | 进入容差带 `|e| <= tolerance` 并保持 `settle_dwell_s` 的最早时刻；不满足时为空值 |
| 控制能耗 | `control_energy` | `sum(u_k^2) * dt`，单位为物理控制单位的平方秒 |
| 控制变化量 | `control_variation` | `sum(|u_k - u_{k-1}|)`，`u_{-1}=0` |
| 峰值控制 | `max_abs_control` | `max_k |u_k|` |
| 最终误差 | `final_abs_error` | `|e_T|` |
| 是否稳定 | `settled` | 存在 `s <= T - dwell_steps`，使所有 `k >= s` 满足 `|e_k| <= tolerance` |
| 是否成功 | `success` | `settled and not fell and not diverged` |
| 跌倒 | `fell` | 倒立摆任一时刻 `|wrap(theta)| > pi/2`；其余对象恒为 False |
| 发散 | `diverged` | 状态、误差或控制量出现非有限值 |

## 调节时间的边界条件

`dwell_steps = round(settle_dwell_s / dt)`。令 `last_outside` 为最后一个 `|e_k| > tolerance + 1e-12` 的下标，`s = last_outside + 1`（若不存在则为 0）。仅当 `s <= T - dwell_steps` 时判定稳定，调节时间为 `s * dt`。

这意味着误差必须从 `s` 一直保持在容差带内直到回合结束，覆盖至少 `dwell_steps` 个采样间隔。

## 聚合与置信区间

对每个 `env × policy × condition` 分组、按 `seeds` 聚合：

- `*_mean`：非空样本均值
- `*_std`：样本标准差（`ddof=1`）
- `*_ci95_low` / `*_ci95_high`：`mean ± t_{0.975, n-1} * std / sqrt(n)`
- `n`：该组回合数；`*_n`：该指标的非空样本数

`settling_time_s` 在未稳定的回合为空，因此它的均值是**条件均值**（仅在稳定回合上的平均）；请同时参考 `success_mean`，不要把它误读为所有回合都达到该调节时间。

## 解读建议

- RMSE 与超调量反映动态品质；控制能耗反映执行代价；成功率与调节时间反映任务完成度。
- 对倒立摆，成功判定同时要求稳定与未跌倒；仅用最终误差无法区分“中途跌倒后回到直立”的情况。
- 比较策略时应同时查看 `summary.csv` 的置信区间宽度与 `success_mean`；种子数较少时区间较宽。
