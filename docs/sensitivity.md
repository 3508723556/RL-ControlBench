# 同一批轨迹在不同容差下能通过多少？

[交互热力图](https://3508723556.github.io/RL-ControlBench/showcase/sensitivity/sensitivity.html) · [逐回合记录](showcase/sensitivity/episodes.csv) · [容差统计](showcase/sensitivity/sensitivity.csv) · [PDF 图](showcase/sensitivity/plots/sensitivity.pdf)

## 先试 300 回合，再复现 6,000 回合

```bash
python -m pip install rl-controlbench==1.13.0
python -m rl_controlbench sensitivity --out runs/grid
python -m rl_controlbench sensitivity --seeds 100 --out runs/full
```

打开 `runs/full/sensitivity.html`。切换控制器后点击热力图色块，比较同工况下的成功率、RMSE 和控制投入。修改上方容差时，误差和控制投入均保持不变。仅需 CPU，报告离线可读。

## 一组会改变结论的对照

参考实验使用质量 1 kg 的双积分器、目标位置 1 m、最大力 ±6 N、步长 50 ms 和时长 4 s。三个质量倍率分别为 0.8、1.0、1.2，执行延迟为 0、50、100、150 ms。初始位置与速度从均值为零、标准差分别为 0.2 m 与 0.1 m/s 的正态分布独立采样。100 组初态的种子为 200–299，每组用于 5 种控制器配置和 12 种工况。

固定 1 kg 和 100 ms，同一批轨迹在不同容差下的通过数如下，每格分母为 100。

| 控制器 | 1 cm | 2 cm（默认） | 3 cm | 5 cm | RMSE（m） | ∫u²dt（N²·s） |
|---|---:|---:|---:|---:|---:|---:|
| 默认 PID | 0 | 0 | 0 | 0 | 0.3134 | 121.67 |
| 低增益 PID | 0 | 8 | 73 | 100 | 0.3152 | 19.72 |
| 示例 PD | 100 | 100 | 100 | 100 | 0.3153 | 19.91 |
| LQR | 0 | 0 | 0 | 0 | 0.3139 | 110.39 |
| CEM | 0 | 100 | 100 | 100 | 0.3241 | 13.75 |

两组 PID 的 (Kp, Ki, Kd) 分别是 (12, 0.2, 5) 和 (2, 0.2, 1)，PD 使用 (2, 0, 1)。LQR 按标称模型和默认权重设计。CEM 使用安装包内固定的双积分器权重，运行时在 `manifest.json` 记录 SHA-256。各控制器均按标称对象构造，再施加质量扰动。

CEM 和示例 PD 在 2 cm 时全部通过。CEM 的控制输入平方积分低约 31%，PD 的跟踪误差更小。∫u²dt 描述控制投入，不能直接解释为耗电量。未进行等预算整定、多训练种子或真机复核。

## 换判据或参数

```bash
python -m rl_controlbench sensitivity --tolerances 0.01 0.015 0.025 --out runs/fine
python -m rl_controlbench init-config --out configs
python -m rl_controlbench run --config configs/sensitivity.yaml --out runs/edited
python -m rl_controlbench report --run runs/edited
```

在 [sensitivity.yaml](../src/rl_controlbench/templates/sensitivity.yaml) 中修改 `sweep.factors` 和 `output.tolerances`。必须是完整的二维数值网格，每个轴至少两个不同值，第一项为行，第二项为列。可把 `perturbation.mass` 换成 `obs_noise_std: [0.0, 0.02, 0.05]`。含噪实验的初态跨工况配对，噪声序列在同一工况的控制器之间共享。自定义网格请检查扰动与所选对象是否匹配。

容差必须为正数，单位与对象的跟踪误差相同。始终保留原始容差作为对照。命令行的 `--seeds N` 从配置的首个种子起连续取 N 个。若需非连续种子，直接在 YAML 中指定 `seeds`，并省略该参数。

## 复评规则和边界

每回合保存末尾 `round(settle_dwell_s / dt) + 1` 个采样点的最大绝对误差 `dwell_peak_abs_error`。本实验检查最后 0.5 秒的 11 个点。只要窗口完整、没有跌倒或数值发散，并且峰值不超过容差加 1e-12，就判为通过。程序逐回合核对原始判据与 [success 定义](metrics.md) 是否一致。

`sensitivity.csv` 的每行对应一个对象、控制器、工况和容差。各容差复用同一批轨迹。固定重放的有效场景数为 1，不给区间。随机组使用 Wilson 95% 区间，未通过也在分母中。100/100 的下限约为 96.3%。单组区间无法代替配对差异检验。

- `plots/sensitivity.png` 和 `plots/sensitivity.pdf` 展示默认判据，受 `output.heatmap` 控制。交互页面依赖 HTML 输出。
- 保存的末段峰值足以重建同一持续时间的容差统计，不能还原完整轨迹。更换持续时间或为旧版未记录峰值的实验补充数据时需要重跑。
- 6,000 个回合只对应 100 组配对初态。热力图展示网格点的仿真结果，不能据此确定连续失效边界或真机稳定性。
