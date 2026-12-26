# RL-ControlBench v1.13.0

## 误差容差收紧 1 cm，结论会变吗？

[打开交互热力图](https://3508723556.github.io/RL-ControlBench/showcase/sensitivity/sensitivity.html) · [下载中文试用包](https://github.com/3508723556/RL-ControlBench/releases/download/v1.13.0/RL-ControlBench-1.13.0-trial.zip) · [查看评测设计](https://github.com/3508723556/RL-ControlBench/blob/v1.13.0/docs/sensitivity.md)

在 1 kg 双积分器上施加 100 ms 执行延迟。当末段位置误差容限从 2 cm 收紧到 1 cm，本次固定 CEM 权重的通过数从 100/100 降至 0/100。示例 PD 在两档均为 100/100。2 cm 判据下，CEM 的平均控制输入平方积分比示例 PD 低约 31%。这些结果取决于参数、初态分布和权重。

## 本地复现

Python 3.10+，只需 CPU。若已下载本页 wheel，也可以用本地文件安装。

```bash
python -m pip install rl-controlbench==1.13.0
python -m rl_controlbench sensitivity --out runs/grid
```

打开 `runs/grid/sensitivity.html`，切换容差和工况。默认使用 5 组初态，共 300 回合。用 `python -m rl_controlbench sensitivity --seeds 100 --out runs/full` 复现展示页中的 6,000 回合。每个初态在 60 个组合间复用。

- 支持二维参数网格、多容差复评、离线交互报告和 CSV、PNG、PDF 导出。
- 安装包内置双积分器的 CEM 权重，运行记录新增其 SHA-256。
- 原有的 `quickstart`、`run` 和控制指标第 2 版保持兼容。未保存末段数据的旧实验需要重跑才能得到容差分析。

[反馈试用体验](https://github.com/3508723556/RL-ControlBench/issues/new?template=trial.yml)
