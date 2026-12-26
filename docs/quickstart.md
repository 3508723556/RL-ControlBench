# 第一次用 RL-ControlBench

给控制器加 100 ms 的执行延迟，看看它还能不能跟踪目标。全程使用 CPU，运行时无需下载模型。下面的 `quickstart` 和自定义策略对照从 v1.12.0 开始提供。v1.11.0 用户仍可通过 `python -m rl_controlbench demo` 运行旧基准。

## 1. 先跑通一个小实验

建议在新的 Python 3.10+ 虚拟环境中使用 [PyPI 正式版](https://pypi.org/project/rl-controlbench/1.14.0/)。在任意可写目录打开终端，无需下载源码。

```bash
python -m pip install rl-controlbench==1.14.0
python -m rl_controlbench --version
python -m rl_controlbench quickstart --out runs/first
```

终端应输出 `Episodes: 40 | Summary rows: 8`。用浏览器打开 `runs/first/report.html`。每个延迟步长为 50 ms，在 **Success by condition** 中找到 `delay_steps=2`，与 `delay_steps=0` 比较。看完成功率，再比较均方根误差 RMSE。

如果本机没有 `python` 命令，Windows 可试 `py`，macOS 或 Linux 可试 `python3`。安装依赖和运行实验请使用同一解释器。已有结果默认受保护，重跑时换一个输出目录即可。

### 找到控制器第一次未达标的位置

```bash
python -m rl_controlbench boundary --out runs/limits
```

打开 `runs/limits/boundary.html`，选质量倍率 1×，点击 CEM。查看从零开始连续达标的最后一档，再点下一格看误差表现。默认用 5 组评测初态快速试跑。要复现 100 组初态和 Wilson 判据的公开结果，请看[失效边界实验](boundary.md)。

### 只用安装包试一次热力图

```bash
python -m rl_controlbench sensitivity --out runs/grid
```

打开 `runs/grid/sensitivity.html`，选 CEM、质量倍率 1× 和执行延迟 100 ms。在 0.02 m 与 0.01 m 间切换，比较 CEM 和示例 PD。默认 5 组初态用于试跑。复现完整数据、修改第二个扰动或换容差请看[敏感性分析](sensitivity.md)。

## 2. 让你的控制器参加同一场对照

第 2–4 步需要额外的示例脚本、配置和 CEM 权重。[下载 v1.14.0 中文试用包](https://github.com/3508723556/RL-ControlBench/releases/download/v1.14.0/RL-ControlBench-1.14.0-trial.zip)并解压，进入包含 `START_HERE.html` 的目录，沿用上一步的 Python 环境。已有对应版本源码的用户也可以在仓库根目录运行。

```bash
python examples/custom_policy.py --out runs/mine
python examples/custom_policy.py --kp 3 --kd 1.2 --out runs/mine-v2
```

打开两个目录的 `report.html`，对比 `my_pd`、PID、LQR。每次是 3 种策略 × 4 档延迟 × 5 组配对初态，共 60 回合。对比 `summary.csv` 中的 `success_mean`、`rmse_mean` 和 `control_energy_mean`，观察改增益后能耗如何变化。

在 [custom_policy.py](../examples/custom_policy.py) 中替换 `my_action` 的返回表达式。输入是位置误差（当前位置减目标，单位 m）和速度（m/s），输出为一个有限的归一化动作，范围为 −1 到 1。默认双积分器将它乘以 6 N。接入训练好的模型时请核对观测顺序、归一化方式和执行频率。

需要内部状态的策略请继承 `Policy` 并实现 `reset(seed=...)`、`act(observation)`。有随机采样时设 `stochastic = True` 并用传入的种子重置随机数生成器。通过 Python 的 `policy_factories` 注册工厂，框架每回合调用一次。自定义函数代码不会写入配置，请随结果保存脚本及模型版本。YAML 只支持内置策略。

## 3. 从试跑到复现实验

5 个样本的成功率区间很宽。若要检验对初态的敏感性，用仓库内附的 CEM 权重运行 100 组配对初态。

```bash
python -m rl_controlbench run --config configs/cem_randomized_starts.yaml --out runs/paired
```

- 在 `episodes.csv` 筛选同一个 `seed`，12 条记录应共享同一个 `initial_state`。改变 `seed` 后初态随之变化。
- 在 `summary.csv` 查看 `sampling` 和 `n_effective`。固定场景复跑只计一个场景。核对[对照结果](demo_results.md)和[指标定义](metrics.md)。
- 保留 `config.resolved.json`、`manifest.json` 和两张 CSV。要重绘图表可用 `python -m rl_controlbench report --run runs/paired`，旧统计口径需要重跑才能更新。

## 4. 用新初态检查结论

在选好控制参数后，可用第二批种子 100–199，加入示例 PD 再对照一次。

```bash
python examples/custom_policy.py --holdout --out runs/holdout
```

默认 PD（比例系数 2，微分系数 1）和 CEM 在 100 ms 下均通过 100/100。再比较它们的 RMSE 和控制能耗，就能看到同样的通过率下仍然存在差异。详见[第二批对照报告](showcase/pd_holdout/report.html)。用这批数据调参后，请换新种子做下一次验证。

## 5. 留下一个真实的使用观察

[反馈试用体验](https://github.com/3508723556/RL-ControlBench/issues/new?template=trial.yml)时，告诉我们做到哪一步、哪里卡住，或报告帮你做了什么判断。未跑通也很有用。没有 GitHub 账号时可把[简短反馈](user_feedback_template.md)交给邀请你试用的人。请移除个人路径、私有数据和凭据，公开引用反馈需要另行征得同意。
