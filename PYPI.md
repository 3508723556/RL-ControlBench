# RL-ControlBench

Compare feedback controllers and learned policies on the same starting states. Sweep action delays, observation noise and parameter changes, then inspect success rates, tracking error and control effort in a local report.

## Try it on a CPU

Python 3.10 or newer is required. The first experiment uses no pretrained weights or GPU.

```bash
python -m pip install rl-controlbench
python -m rl_controlbench quickstart --out runs/first
```

Open **runs/first/report.html**. PID and LQR share five initial states at four delays on a double integrator. Each step adds 50 ms. Try comparing zero delay with two steps of delay. For a second run, choose a new output directory to preserve previous results.

- **episodes.csv** records the initial state, seed, condition and outcome of each rollout.
- **summary.csv** distinguishes fixed replays from randomized trials. Rates use Wilson intervals. Continuous means use Student-t intervals when at least two valid samples are available.
- **config.resolved.json** and **manifest.json** record the settings and metrics version.

## Bring your own policy

Download the [trial kit](https://github.com/3508723556/RL-ControlBench/releases/tag/v1.12.0) for the Python controller example, a trained CEM checkpoint, and two sets of matched reference trials. The [quickstart guide](https://github.com/3508723556/RL-ControlBench/blob/v1.12.0/docs/quickstart.md) explains the observation order, normalized actions and seeded resets.

For the full CPU demo with three plants and 840 episodes, run `python -m rl_controlbench demo --out runs/demo`. Optional extras include `interactive`, `web`, `rl`, `mujoco` and `vla`. The heavier experiments require additional dependencies and model files.

[Project website](https://3508723556.github.io/RL-ControlBench/) · [Source and documentation](https://github.com/3508723556/RL-ControlBench) · [Feedback](https://github.com/3508723556/RL-ControlBench/issues/new?template=trial.yml)
