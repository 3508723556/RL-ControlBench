# 邀请试用 RL-ControlBench

我在做一个开源控制策略评测工具，想邀请做控制或强化学习的同学试试。给控制器加上执行延迟，再把允许误差从 2 cm 收紧到 1 cm，原本通过的策略还能通过吗？

[直接打开交互热力图](https://3508723556.github.io/RL-ControlBench/showcase/sensitivity/sensitivity.html) 即可试用。选 CEM、质量倍率 1×、执行延迟 100 ms，然后切换容差，跟示例 PD 比一比。

如果你愿意在自己的电脑上跑一次，只需要 Python 3.10+ 和 CPU。

```bash
python -m pip install rl-controlbench==1.13.0
python -m rl_controlbench sensitivity --out runs/grid
```

打开 `runs/grid/sensitivity.html` 就能看结果。也可以[下载中文试用包](https://github.com/3508723556/RL-ControlBench/releases/download/v1.13.0/RL-ControlBench-1.13.0-trial.zip)，把你自己的控制律放进 `examples/custom_policy.py`。

我最想听听你用它解决了什么问题，或者哪一步让你卡住了。直接回复我就可以，也欢迎[在 GitHub 自愿反馈](https://github.com/3508723556/RL-ControlBench/issues/new?template=trial.yml)。公开反馈请去掉个人路径、凭据和私有数据。引用反馈前我会征得你的同意。谢谢！
