# 自动识别控制器失效边界

[交互报告](https://3508723556.github.io/RL-ControlBench/showcase/boundary/boundary.html) · [边界表](showcase/boundary/boundaries.csv) · [逐点计数](showcase/boundary/boundary_points.csv) · [论文插图 PDF](showcase/boundary/plots/boundary.pdf)

在报告中选质量倍率 1×，点击整定后的 LQR。200 ms 时 100 组初态全部通过，250 ms 时全部未通过。将质量倍率改为 0.8×，首次未达标提前到 200 ms。点击相应色块，可以检查该工况的成功数、区间和失败表现。

## 先试跑，再复现

```bash
python -m pip install rl-controlbench==1.14.0
python -m rl_controlbench boundary --out runs/quick-limits
```

打开 `runs/quick-limits/boundary.html`。默认 PID 和 LQR 各试 4 组参数，校准和评测各用 5 个不同的种子。每格按照实测通过率是否达到 90% 判定，适合确认流程能否跑通。要复现本页结果，请改用以下命令。

```bash
python -m rl_controlbench boundary --seeds 100 --tune-budget 8 --tune-seeds 10 --min-success 0.9 --criterion wilson --out runs/limits
```

打开 `runs/limits/boundary.html`。结果目录必须为空或尚未创建。保留原始文件后可以用 `python -m rl_controlbench report --run runs/limits` 重新生成报告，无需重新仿真。

## 参考结果

下表单位为毫秒。每格为从零开始连续达标的最后一个采样点。0 表示只在零延迟达标。

| 控制器 | 0.8 kg | 1.0 kg | 1.2 kg |
| --- | ---: | ---: | ---: |
| 默认 PID | 0 | 0 | 0 |
| 默认 LQR | 0 | 50 | 50 |
| 固定 CEM | 100 | 100 | 150 |
| 整定 PID（PD） | 150 | 200 | 200 |
| 整定 LQR | 150 | 200 | 200 |

在 1 kg、100 ms 时，CEM、整定 PD 和整定 LQR 均为 100/100。三者平均 RMSE 分别为 0.3209、0.3417、0.3419 m，平均控制输入平方积分分别为 13.67、6.63、6.60 N²·s。CEM 在此点跟踪误差更小，两种整定控制器的控制投入更低。两条整定曲线有重合，具体数值见逐点计数表。

## 如何得到这些数字

- 使用双积分器，采样周期 50 ms，时长 4 秒，动作延迟从 0 到 300 ms 逐档扫描。未跌倒、未发散且最后 0.5 秒内的 11 个采样点绝对误差均不超过 0.02 m，才算该回合成功。对照[配置](showcase/boundary/config.resolved.json)与[逐回合结果](showcase/boundary/episodes.csv)。
- 校准阶段用种子 300–309，每种控制器家族有 8 组固定候选，含默认参数。每组跑 3 种质量 × 7 档延迟 × 10 个初态，共计 3,360 回合。按成功总数优先、平均 RMSE 次之、平均控制输入平方积分再次之、最后按预设顺序选择。每个家族在全部工况共用一组入选参数。固定 CEM 不参与这轮整定，历史训练成本没有纳入比较。
- [整定记录](showcase/boundary/tuning.csv)中入选的两组均为 141/210。PID 的 Kp=0.8、Ki=0、Kd=0.55，实际采用 PD 控制律。LQR 的 Q=diag(0.64, 0.04)、R=1。可下载[校准集](showcase/boundary/calibration/episodes.csv)复核。
- 评测使用种子 400–499。每个种子的初态在 5 种控制器、21 个工况间配对，共 10,500 回合。留出的是初态，质量和延迟网格与校准阶段相同。没有评估对新系统或未见工况的泛化。
- 完整实验使用双侧 Wilson 95% 区间。下限至少 90% 为达标，上限低于 90% 为未达标，其余为证据不足。固定初态的确定性重复没有独立区间，使用 Wilson 判据时标为证据不足。区间逐格计算，没有多重比较或整条边界的同时覆盖保证。

## 怎样读边界和失败类型

| 输出字段 | 含义 |
| --- | --- |
| `prefix_limit_ms` | 从零开始连续达标的最后一档。零档未达标或证据不足时留空。 |
| `first_break_ms`、`break_status` | 首个未达标或证据不足的点及其状态。全部达标则时间留空，状态为 `scan_end`。 |
| `first_fail_ms` | 第一个明确未达标点，证据不足不会计作失败。 |
| `largest_pass_ms`、`reentry`、`passing_bands_ms` | 最远达标点、中断后是否重新达标、所有相邻达标采样段。 |

扫描逐点检查整个网格，不假设成功率随延迟单调下降。[参数范围表](showcase/boundary/regions.csv)按固定延迟反查另一个参数的达标采样段。[JSON](showcase/boundary/boundary.json)包含设置、逐点数据与区间。200 ms 达标、250 ms 未达标，无法推断 225 ms 的表现，也不能证明真机稳定性。

逐回合 `failure_mode` 优先记录数值发散、跌倒或成功。剩余轨迹先检查末段窗口是否足够，再检查最后约一秒中超出容差带的误差符号是否至少切换三次。符合时记为反复振荡，其他轨迹按终点在容差带内外分别记为未保持或跟踪偏差。该分类描述观测现象，无法判定物理根因。

## 修改实验

```bash
python -m rl_controlbench boundary --mass-factors 0.9 1.0 1.1 --max-delay-steps 8 --tolerance 0.01 --tune-budget 0 --out runs/custom
```

也可复制[配置模板](../src/rl_controlbench/templates/boundary.yaml)，用 `--config path/to/grid.yaml` 指定。每次只用一个被控对象和完整的双因素数值网格，`delay_steps` 必须从 0 开始连续取整数且不含抖动，另一轴至少取两个不同值。自定义配置直接在 YAML 中改网格。默认关闭整定，只有随机初态双积分器可显式指定每个家族 1–8 组候选。边界始终依据当前任务容差，额外的容差比较见 `sensitivity.html`。
