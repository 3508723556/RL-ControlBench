# RL-ControlBench v1.14.0 · 自动识别控制器失效边界

[打开交互报告](https://3508723556.github.io/RL-ControlBench/showcase/boundary/boundary.html) · [下载中文试用包](https://github.com/3508723556/RL-ControlBench/releases/download/v1.14.0/RL-ControlBench-1.14.0-trial.zip) · [查看方法与数据](https://github.com/3508723556/RL-ControlBench/blob/v1.14.0/docs/boundary.md)

## 快速试跑

```bash
python -m pip install rl-controlbench==1.14.0
python -m rl_controlbench boundary --out runs/limits
```

打开 `runs/limits/boundary.html`，点击控制器名称跳到首次中断点。选择不同质量和延迟，查看逐点成功率、Wilson 区间和失败表现。默认按 5 组初态的实测通过率判定。

## 新增功能

- 扫描所有延迟档位，区分连续达标上限、首次中断、首次明确失败和后续恢复。可反查固定延迟下另一参数的达标采样段。
- PID 和 LQR 支持等候选数、等回合数的校准。评测使用单独的配对初态。固定 CEM 直接参与评测。
- 可选实测比例或 Wilson 判据，提供离线 HTML、CSV、JSON、PNG、PDF 及逐回合失败分类。旧版成功判据保持不变。

## 复现完整结果

```bash
python -m rl_controlbench boundary --seeds 100 --tune-budget 8 --tune-seeds 10 --min-success 0.9 --criterion wilson --out runs/full
```

双积分器实验包含 3,360 个校准回合和 10,500 个评测回合。各工况 Wilson 95% 区间下限至少为 90% 才算达标。质量 1 kg 时，默认 PID、默认 LQR、固定 CEM 分别连续达标到 0、50、100 ms。入选 PID 的积分增益为零，实际为 PD。它与整定 LQR 都在 200 ms 达标，250 ms 未达标。结果只覆盖采样工况，无法据此推断连续时间稳定性或真机安全裕度。

[边界表](https://3508723556.github.io/RL-ControlBench/showcase/boundary/boundaries.csv) · [逐点结果](https://3508723556.github.io/RL-ControlBench/showcase/boundary/boundary_points.csv) · [PDF](https://3508723556.github.io/RL-ControlBench/showcase/boundary/plots/boundary.pdf) · [PyPI](https://pypi.org/project/rl-controlbench/1.14.0/)
