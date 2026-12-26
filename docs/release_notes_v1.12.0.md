# RL-ControlBench v1.12.0

## 用自己的控制器做一次延迟对照

下载本次发布的 **RL-ControlBench-1.12.0-trial.zip**，完整解压后打开 `START_HERE.html`。中文页面支持离线比较四档延迟。首次安装依赖需要联网，控制实验可在 CPU 上运行。

使用 Python 3.10+ 从 [PyPI](https://pypi.org/project/rl-controlbench/1.12.0/) 安装即可运行基础实验。已下载 wheel 的用户可在下载目录将第一条命令换成 `python -m pip install ./rl_controlbench-1.12.0-py3-none-any.whl`。

```bash
python -m pip install rl-controlbench==1.12.0
python -m rl_controlbench quickstart --out runs/first
```

打开 `runs/first/report.html` 查看 40 回合结果。在试用包根目录运行 `python examples/custom_policy.py --out runs/mine` 即可加入自己的控制律。自定义策略通过 Python 工厂注册，配置文件只接受内置策略。

## 新实验

- 1,200 回合、100 组配对初态下，50 ms 延迟时默认 PID 通过 66 组，LQR 和 CEM 各通过 100 组。
- 更换为另外 100 组初态并加入 PD 后，1,600 回合复核显示 100 ms 延迟时 PD 和 CEM 都通过 100 组。结果取决于控制参数、初态分布与固定权重。

[第一批报告](https://3508723556.github.io/RL-ControlBench/showcase/cem_randomized/report.html) · [第二批报告](https://3508723556.github.io/RL-ControlBench/showcase/pd_holdout/report.html)

## 统计口径与兼容性

控制指标第 2 版将固定场景复跑标记为 `fixed`，区间留空。随机回合的比例使用 Wilson 区间。连续均值在有效样本数至少为 2 时使用 Student-t 区间。交互图按上下界分别绘制误差线。控制变化量从零输入开始累计。

旧 CSV 可继续重绘，更新指标需要重新运行实验。附带的参考结果生成于 1.12.0.dev0，正式版沿用相同的评测代码和控制指标口径。

[完整使用指南](https://github.com/3508723556/RL-ControlBench/blob/main/docs/quickstart.md) · [反馈使用体验](https://github.com/3508723556/RL-ControlBench/issues/new?template=trial.yml)
