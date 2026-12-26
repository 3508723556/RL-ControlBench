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

## Find the first interrupted delay step

```bash
python -m rl_controlbench boundary --out runs/limits
```

Open **runs/limits/boundary.html**. Select a controller to see the last consecutive pass, the first failure and any later recoveries. The quick run uses five starts and observed rates. To reproduce the [published scan](https://3508723556.github.io/RL-ControlBench/showcase/boundary/boundary.html), add `--seeds 100 --tune-budget 8 --tune-seeds 10 --min-success 0.9 --criterion wilson`. Calibration and evaluation use disjoint seeds. Each verdict covers one sampled condition. See the [method and limitations](https://github.com/3508723556/RL-ControlBench/blob/v1.14.0/docs/boundary.md).

## Explore mass, delay and error tolerance

Run a 300-episode CPU example with the bundled CEM checkpoint and four classical controller configurations.

```bash
python -m rl_controlbench sensitivity --out runs/grid
```

Open **runs/grid/sensitivity.html**. Pick a cell to compare controllers under the same conditions, then change the error tolerance. For the [6,000-episode example](https://3508723556.github.io/RL-ControlBench/showcase/sensitivity/sensitivity.html), use `--seeds 100` and a fresh directory. The report includes CSV and printable PNG/PDF heatmaps.

## Bring your own policy

Download the [trial kit](https://github.com/3508723556/RL-ControlBench/releases/tag/v1.14.0) for the Python controller example, a trained CEM checkpoint, and two sets of matched reference trials. The [quickstart guide](https://github.com/3508723556/RL-ControlBench/blob/v1.14.0/docs/quickstart.md) explains the observation order, normalized actions and seeded resets.

For the full CPU demo with three plants and 840 episodes, run `python -m rl_controlbench demo --out runs/demo`. Optional extras include `interactive`, `web`, `rl`, `mujoco` and `vla`. The heavier experiments require additional dependencies and model files.

[Project website](https://3508723556.github.io/RL-ControlBench/) · [Source and documentation](https://github.com/3508723556/RL-ControlBench) · [Feedback](https://github.com/3508723556/RL-ControlBench/issues/new?template=trial.yml)
