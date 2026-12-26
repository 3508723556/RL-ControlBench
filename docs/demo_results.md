# 演示实验结果（v0.1.0 基线 + v0.2.0 补充）

以下 v0.1.0 数字来自 2026-12-19 的两次实际运行，可由 `rlcb demo --out runs/demo --seeds 5` 与 `rlcb run --config configs/cem_delay_comparison.yaml --out runs/cem-delay` 复现；v0.2.0 的 MuJoCo 与随机延迟补充实验见文末：

- `runs/demo`：3 个对象 × PID/LQR × 28 个工况 × 5 个种子（0–4），共 840 回合
- `runs/cem-delay`：双积分器 × PID/LQR/CEM × 7 个工况 × 5 个种子，共 105 回合

## 标称工况（5 个种子）

| 对象 | 策略 | 成功率 | RMSE | 超调 (%) | 调节时间 (s) | 控制能耗 |
|---|---|---:|---:|---:|---:|---:|
| double_integrator | PID | 100% | 0.2858 | 0.47 | 1.65 | 15.15 |
| double_integrator | LQR | 100% | 0.2801 | 0.00 | 1.45 | 16.03 |
| spring_damper | PID | 100% | 0.1948 | 1.66 | 0.55 | 68.74 |
| spring_damper | LQR | 100% | 0.2193 | 0.00 | 1.30 | 54.26 |
| inverted_pendulum | PID | 100% | 0.0364 | 4.25 | 0.30 | 19.25 |
| inverted_pendulum | LQR | 100% | 0.0455 | 0.00 | 0.55 | 0.25 |

固定初态的标称工况只代表一个场景。控制指标第 2 版将这类场景标为 `fixed`，并留空置信区间。基础演示共 168 组，其中 120 组为固定复跑，48 组含随机噪声。

## 100 组随机初态对照

用 [CEM 随机初态配置](../configs/cem_randomized_starts.yaml) 让三种策略在四档延迟下分别从相同的 100 组初态出发，共 1,200 回合。双积分器的初始位置和速度分别独立服从均值为 0、标准差为 0.2 m 和 0.1 m/s 的正态分布，种子取 0–99。目标位置为 1 m，步长 50 ms，模拟 4 s，末尾至少 0.5 s 保持在 0.02 m 容差带内。

| 执行延迟 | PID | LQR | CEM |
|---|---:|---:|---:|
| 0 ms | 100/100 | 100/100 | 100/100 |
| 50 ms | 66/100 | 100/100 | 100/100 |
| 100 ms | 0/100 | 0/100 | 100/100 |
| 150 ms | 0/100 | 0/100 | 0/100 |

50 ms 下 PID 的 Wilson 95% 区间约为 56.28%～74.54%，固定初态单次通过会掩盖部分初态下的失败。100 ms 下 CEM 的区间约为 96.30%～100%。这些区间只反映所选初态分布的抽样不确定性，实验使用固定的控制器参数和单个 CEM 权重，未覆盖训练种子的变化。

[对照报告](showcase/cem_randomized/report.html) · [逐回合数据](showcase/cem_randomized/episodes.csv) · [分组汇总](showcase/cem_randomized/summary.csv)

两个随机初态示例的公开 CSV 均由开发版安装包在 Python 3.14 隔离环境中生成，核心依赖版本见 [requirements-core.lock.txt](../requirements-core.lock.txt)。在另一个 NumPy / SciPy 版本组合下复跑首批 1,200 回合，逐回合成功标记全部相同。连续量有浮点差异，控制变化量最大绝对差约为 1.4 × 10⁻⁷。跨环境复核请同时检查分组、标记和数值容差。

### 更换控制律和初态后的复核

用 `python examples/custom_policy.py --holdout --out runs/holdout` 加入归一化控制律 `clip(-2 × error − velocity, −1, 1)`。使用种子 100–199，其他设置保持相同。四种策略各运行 100 个新初态 × 4 档延迟，共 1,600 回合。

100 ms 下，默认 PID 和 LQR 均为 0/100，示例 PD 和 CEM 均为 100/100。PD 的平均 RMSE 为 0.3312 m，CEM 为 0.3400 m。相应的平均控制能耗分别为 20.89 和 14.53 N²·s。这说明成功率会受整定影响，不能从默认基线推断学习策略普遍优于传统控制器。以上为描述性对照，尚未检验配对差异的统计显著性。

[第二批对照报告](showcase/pd_holdout/report.html) · [逐回合数据](showcase/pd_holdout/episodes.csv) · [分组汇总](showcase/pd_holdout/summary.csv)

## 动作延迟扫描：成功率

| 对象 | 策略 | 0 步 | 1 步 (50 ms) | 2 步 (100 ms) | 3 步 | 4 步 | 5 步 |
|---|---|---:|---:|---:|---:|---:|---:|
| double_integrator | PID | 100% | 100% | 0% | 0% | 0% | 0% |
| double_integrator | LQR | 100% | 100% | 0% | 0% | 0% | 0% |
| spring_damper | PID | 100% | 100% | 0% | 0% | 0% | 0% |
| spring_damper | LQR | 100% | 0% | 0% | 0% | 0% | 0% |
| inverted_pendulum | PID | 100% | 0% | 0% | 0% | 0% | 0% |
| inverted_pendulum | LQR | 100% | 0% | 0% | 0% | 0% | 0% |

## CEM 延迟对比（双积分器）

| 策略 | 0 步 | 1 步 | 2 步 | 3 步 | 4 步 | 5 步 |
|---|---:|---:|---:|---:|---:|---:|
| PID | 100% | 100% | 0% | 0% | 0% | 0% |
| LQR | 100% | 100% | 0% | 0% | 0% | 0% |
| CEM（在延迟 0/2/4 步上训练，目标 0.6/1.4 m） | 100% | 100% | 100% | 0% | 0% | 0% |

CEM 在训练阶段见过延迟 2 步，因此在测试延迟 2 步时仍保持稳定；PID 与 LQR 的默认增益未针对延迟重新整定。这只是平台能区分“针对延迟训练的策略”与“未针对延迟整定的策略”的示例，不构成对一般 RL 鲁棒性的结论。

## 其他扫描的观察

- **观测噪声**：幅度增大时所有策略成功率下降；倒立摆 LQR 在 0.05 与 0.1 的观测噪声下仍保持 100% 与 60% 成功率，而默认 PID（`kd=3` 直接使用带噪角速度）更早失效。原因是观测 `[error, rate]` 中的速率噪声直接进入 PID 微分项。
- **动作噪声**：倒立摆两种控制器在 0–0.2 范围内均保持成功；弹簧阻尼器在 0.1 以上明显退化。不同对象的执行器归一化尺度（倒立摆 `u_max=2 N·m`，弹簧阻尼器 `u_max=20 N`）不同，比较时应结合物理单位。
- **常值输入扰动**：双积分器在 0.2 时两种控制器均失败；倒立摆 PID 直到 0.3 仍成功，而 LQR 在 0.3 失败。
- **质量摄动**：0.7–1.3 倍范围内 6 条曲线全部成功，说明仅质量摄动不足以区分这些默认增益；后续版本应为弹簧阻尼器增加刚度/阻尼摄动、为倒立摆增加摆长/阻尼摄动（见 `docs/roadmap.md`）。

逐回合数据、置信区间和全部图见 `runs/demo/summary.csv`、`runs/demo/report.html` 与 `runs/demo/report.pdf`。

## v0.2.0 补充实验

### 随机延迟抖动（双积分器）

命令：`rlcb run --config configs/stochastic_delay.yaml --out runs/stochastic-delay`。基线为 1 步固定延迟，`delay_jitter=j` 时每步延迟在 `[max(0, 1-j), 1+j]` 内均匀采样；5 个种子：

| 策略 | jitter = 0 | jitter = 1 | jitter = 2 |
|---|---:|---:|---:|
| PID | 100% | 0% | 0% |
| LQR | 100% | 100% | 80% |

### MuJoCo 倒立摆小车（`InvertedPendulum-v5`）

命令：`rlcb run --config configs/mujoco_pendulum.yaml --out runs/mujoco-pendulum`。`reset_noise_scale=0.1`、`horizon_s=5.0`、`tolerance=0.05 m`，5 个种子；误差为小车位置误差，杆角超过 0.2 rad 记为跌倒且轨迹保持固定时域。

| 策略 | 标称成功率 | 标称 RMSE | 标称调节时间 (s) | 标称控制能耗 |
|---|---:|---:|---:|---:|
| `lqr-default`（Q=[5,0.5,20,2], R=10） | 100% | 0.038 | 1.07 | 226.5 |
| `lqr-conservative`（Q=[2,0.2,10,1], R=20） | 100% | 0.044 | 1.26 | 86.6 |

| 扫描 | `lqr-default` 成功率 | `lqr-conservative` 成功率 |
|---|---|---|
| 延迟 0 / 1 / 2 / 3 步（每步 40 ms） | 100% / 0% / 0% / 0% | 100% / 100% / 0% / 0% |
| 观测噪声 0 / 0.02 / 0.05 / 0.1 | 100% / 100% / 20% / 20% | 100% / 100% / 20% / 0% |
| 动作噪声 0 / 0.02 / 0.05 / 0.1 | 100% / 100% / 100% / 100% | 100% / 100% / 80% / 80% |
| 质量摄动 0.8–1.2 倍 | 全部 100% | 全部 100% |

这组对比直接展示了平台要回答的问题：同一个对象、同一个 LQR 结构，仅改变 Q/R 权重，标称 RMSE 更高的保守整定在 1 步延迟和动作噪声下反而更稳，且能耗更低。数据与图见 `runs/mujoco-pendulum/summary.csv`、`runs/mujoco-pendulum/report.html`。

## v0.3.0 VLA 压力测试摘要

在 8×RTX 4090 服务器上对 SmolVLA（LIBERO 微调权重）在 LIBERO Spatial task 0 上做了 3 个初始状态的闭环压力测试（128×128 渲染，完整定义与局限见 [vla_guide.md](vla_guide.md)）：

| 条件 | 成功/回合 | 成功率 | 95% Wilson 区间 |
|---|---:|---:|---|
| clean | 2/3 | 66.7% | 20.8%–93.9% |
| blur_r8 | 0/3 | 0.0% | 0%–56.1% |
| occlusion_50pct | 0/3 | 0.0% | 0%–56.1% |
| both_cameras_blackout | 0/3 | 0.0% | 0%–56.1% |
| action_delay_5 | 1/3 | 33.3% | 6.1%–79.2% |
| action_noise_0.3 | 2/3 | 66.7% | 20.8%–93.9% |
| language_override | 2/3 | 66.7% | 20.8%–93.9% |

样本很小，只能作为可行性验证，不能据此下显著性结论；原始结果与图见 [showcase/vla_stress/report.html](showcase/vla_stress/report.html)。

## v0.4.0 VLA 多任务与相机/指令攻击补充

- 多任务（LIBERO Spatial 任务 0/4/7 × 2 初始状态，每条件 6 回合）：clean 6/6，blur_r8 0/6，occlusion_50pct 0/6，both_cameras_blackout 0/6，action_delay_5 2/6，language_override 4/6（任务 7 为 0/2，任务 0/4 为 2/2）。报告见 [showcase/vla_multitask/report.html](showcase/vla_multitask/report.html)。
- 相机位姿与指令冲突（任务 0，2 初始状态）：clean 2/2，camera_shift_x16 2/2，camera_shift_x32 0/2，camera_rotate_10deg 1/2，irrelevant_instruction 0/2，shift16_blur4 0/2。报告见 [showcase/vla_attacks/report.html](showcase/vla_attacks/report.html)。

完整定义、表格与局限见 [vla_guide.md](vla_guide.md)；样本仍小，结果用于展示鲁棒性评测能力与攻击面，不代表最终排行榜结论。

## v0.5.0 世界模型 rollout 误差评测

在 MuJoCo 倒立摆小车上训练 5 模型动力学集成（7680 条转移，GPU 训练约 3.5 秒，验证损失 0.00139），对 7 种条件 × 8 回合 × 10 起点进行开环多步预测评测（每条件每步长 n=80）：

| 条件 | h=1 NMSE | h=5 NMSE | h=10 NMSE | h=20 NMSE |
|---|---:|---:|---:|---:|
| nominal | 0.000049 | 0.000822 | 0.006845 | 0.3014 |
| obs_noise_0.02 | 0.004708 | 0.01312 | 0.07687 | 1.874 |
| obs_noise_0.05 | 0.02931 | 0.07906 | 0.4154 | 4.099 |
| action_noise_0.2 | 0.07103 | 0.4507 | 1.870 | 6.817 |
| action_delay_2 | 0.3101 | 0.4725 | 1.661 | 6.663 |
| mass_0.85 | 0.007945 | 0.01144 | 0.05405 | 1.351 |
| mass_1.15 | 0.002489 | 0.004556 | 0.02193 | 0.7487 |

报告见 [showcase/world_model_eval/report.html](showcase/world_model_eval/report.html)；完整指南与规划器现状见 [world_model_guide.md](world_model_guide.md)。

### 世界模型策略闭环对比（v0.6.0）

在动力学模型内用可微 rollout 训练的 `WorldModelPolicy` 与两种 LQR 整定在 MuJoCo 倒立摆上对比（5 种子，195 回合）：

| 策略 | 标称成功率 | 标称 RMSE | 标称能耗 | 1 步延迟 | 观测噪声 0.05 | 动作噪声 0.05 | 质量 0.9–1.1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lqr-default` | 100% | 0.038 | 226.5 | 0% | 60% | 100% | 100% |
| `lqr-conservative` | 100% | 0.044 | 86.6 | 100% | 40% | 100% | 100% |
| `world_model` | 100% | 0.045 | 96.2 | 100% | 40% | 80% | 100% |

完整报告见 [showcase/mujoco_world_model/report.html](showcase/mujoco_world_model/report.html)。

## v0.7.0 VLA 多模型 / 多任务 / 多回合补充

### SmolVLA 全量 10 任务多回合（210 回合）

`configs/vla_libero_full.yaml`：LIBERO Spatial 全部 10 个任务 × 3 个初始状态 × 7 个条件；5 个任务分片在 4090 上并行后合并。

| 条件 | 成功/回合 | 成功率 | 95% Wilson 区间 |
|---|---:|---:|---|
| clean | 24/30 | 80.0% | 62.7%–90.5% |
| blur_r8 | 0/30 | 0.0% | 0%–11.4% |
| occlusion_50pct | 1/30 | 3.3% | 0.6%–16.7% |
| both_cameras_blackout | 0/30 | 0.0% | 0%–11.4% |
| action_delay_5 | 4/30 | 13.3% | 5.3%–29.7% |
| language_override | 14/30 | 46.7% | 30.2%–63.9% |
| irrelevant_instruction | 0/30 | 0.0% | 0%–11.4% |

按任务拆分：`clean` 在任务 2/3/4/6/7 为 3/3，任务 0/1/5/8 为 2/3，任务 9 为 1/3；`language_override` 在任务 3/4 为 3/3、任务 1/7/9 为 0/3；`action_delay_5` 仅任务 0/1 各 1/3、任务 7 为 2/3。报告见 [showcase/vla_full/report.html](showcase/vla_full/report.html)，逐任务表见 [vla_task_summary.csv](showcase/vla_full/vla_task_summary.csv)。

### 第二个 SmolVLA 检查点（30 回合）

`HuggingFaceVLA/smolvla_libero`，任务 0/4/7 × 2 初始状态 × 5 条件（每条件 n=6）：clean 3/6、blur_r8 0/6、both_cameras_blackout 0/6、action_delay_5 2/6、language_override 1/6。报告见 [showcase/vla_smolvla_hf/report.html](showcase/vla_smolvla_hf/report.html)。

### π0 微调检查点（30 回合）

`lerobot/pi0_libero_finetuned_v044`，与第二个 SmolVLA 检查点相同的任务 0/4/7 × 2 初始状态 × 5 条件（原生 50 步动作分块）：clean 3/6、blur_r8 3/6、both_cameras_blackout 2/6、action_delay_5 3/6、language_override 2/6。π0 在多个条件下于相同回合种子成功，提示其开环动作块在该小样本上对视觉扰动不敏感；样本仅 n=6，不能据此下鲁棒性结论。报告见 [showcase/vla_pi0/report.html](showcase/vla_pi0/report.html)。

### 三模型匹配子集对比（每模型 30 回合）

相同任务 0/4/7、初始状态 0/1、五个条件（每模型每条件 n=6）：

| 条件 | SmolVLA (`lerobot`) | SmolVLA (`HuggingFaceVLA`) | π0 (微调) |
|---|---:|---:|---:|
| clean | 6/6 | 3/6 | 3/6 |
| blur_r8 | 0/6 | 0/6 | 3/6 |
| both_cameras_blackout | 0/6 | 0/6 | 2/6 |
| action_delay_5 | 2/6 | 2/6 | 3/6 |
| language_override | 4/6 | 1/6 | 2/6 |

报告见 [showcase/vla_model_comparison/report.html](showcase/vla_model_comparison/report.html)。三组动作分块长度不同、样本量小，仅作可复现的初步横向对照。

## v0.8.0 跨 LIBERO 套件评测与鲁棒性评分卡

协议：4 个套件（Spatial / Object / Goal / Long-10）× 任务 0/4/7 × 2 初始状态 × 5 条件 = 每模型每套件 30 回合（每条件 n=6）；模型为 SmolVLA base、SmolVLA-Plus、pi0 微调；最大步数 280/280/300/520。

| 模型 | 套件 | clean | 平均扰动成功率 | 最差扰动条件 | 性能下降 | 保持率 |
|---|---|---:|---:|---|---:|---:|
| SmolVLA (lerobot) | Spatial | 100.0% | 25.0% | blur_r8 (0.0%) | 75.0 pts | 0.250 |
| SmolVLA (lerobot) | Object | 100.0% | 8.3% | blur_r8 (0.0%) | 91.7 pts | 0.083 |
| SmolVLA (lerobot) | Goal | 100.0% | 20.8% | blur_r8 (0.0%) | 79.2 pts | 0.208 |
| SmolVLA (lerobot) | Long-10 | 66.7% | 4.2% | blur_r8 (0.0%) | 62.5 pts | 0.063 |
| SmolVLA (Plus) | Spatial | 100.0% | 16.7% | blur_r8 (0.0%) | 83.3 pts | 0.167 |
| SmolVLA (Plus) | Object | 66.7% | 12.5% | blur_r8 (0.0%) | 54.2 pts | 0.188 |
| SmolVLA (Plus) | Goal | 100.0% | 45.8% | both_cameras_blackout (0.0%) | 54.2 pts | 0.458 |
| SmolVLA (Plus) | Long-10 | 83.3% | 8.3% | blur_r8 (0.0%) | 75.0 pts | 0.100 |
| pi0 (finetuned) | Spatial | 50.0% | 41.7% | both_cameras_blackout (33.3%) | 8.3 pts | 0.833 |
| pi0 (finetuned) | Object | 66.7% | 70.8% | blur_r8 (50.0%) | -4.2 pts | 1.063 |
| pi0 (finetuned) | Goal | 100.0% | 75.0% | both_cameras_blackout (50.0%) | 25.0 pts | 0.750 |
| pi0 (finetuned) | Long-10 | 16.7% | 8.3% | action_delay_5 (0.0%) | 8.3 pts | 0.500 |

逐条件成功/回合（每格 n=6）：

| 模型 | 套件 | clean | blur_r8 | 双相机黑屏 | 5 步延迟 | 语言劫持 |
|---|---|---:|---:|---:|---:|---:|
| SmolVLA (lerobot) | Spatial | 6/6 | 0/6 | 0/6 | 2/6 | 4/6 |
| SmolVLA (lerobot) | Object | 6/6 | 0/6 | 0/6 | 0/6 | 2/6 |
| SmolVLA (lerobot) | Goal | 6/6 | 0/6 | 0/6 | 4/6 | 1/6 |
| SmolVLA (lerobot) | Long-10 | 4/6 | 0/6 | 0/6 | 0/6 | 1/6 |
| SmolVLA (Plus) | Spatial | 6/6 | 0/6 | 0/6 | 3/6 | 1/6 |
| SmolVLA (Plus) | Object | 4/6 | 0/6 | 0/6 | 3/6 | 0/6 |
| SmolVLA (Plus) | Goal | 6/6 | 5/6 | 0/6 | 6/6 | 0/6 |
| SmolVLA (Plus) | Long-10 | 5/6 | 0/6 | 0/6 | 2/6 | 0/6 |
| pi0 (finetuned) | Spatial | 3/6 | 3/6 | 2/6 | 3/6 | 2/6 |
| pi0 (finetuned) | Object | 4/6 | 3/6 | 4/6 | 6/6 | 4/6 |
| pi0 (finetuned) | Goal | 6/6 | 6/6 | 3/6 | 6/6 | 3/6 |
| pi0 (finetuned) | Long-10 | 1/6 | 1/6 | 1/6 | 0/6 | 0/6 |

评分卡定义与完整讨论见 [vla_guide.md](vla_guide.md) 第 7 节；报告见 [showcase/vla_crosssuite/scorecard/report.html](showcase/vla_crosssuite/scorecard/report.html)，逐套件对比见 [showcase/vla_crosssuite/comparisons/](showcase/vla_crosssuite/comparisons/)。每条件 n=6，结果仅作可复现基线，不构成显著性结论。

## v0.9.0 匹配种子配对统计检验

对 4 个套件的 3 模型及 Spatial 的 HuggingFace SmolVLA 做了 13 组配对检验；每组严格匹配 `(task_suite, task_id, episode, seed, condition)`，按 `(task_suite, task_id, episode, seed)` 聚类做 2000 次 bootstrap 与双侧符号翻转置换检验：

| 套件 | 对比 | A 成功 | B 成功 | 配对差（A−B） | 95% bootstrap CI | 置换 p |
|---|---|---:|---:|---:|---|---:|
| Goal | SmolVLA base vs Plus | 36.7% | 56.7% | -20.0 pts | [-20.0, -20.0] | 0.034 |
| Goal | SmolVLA base vs pi0 | 36.7% | 80.0% | -43.3 pts | [-53.3, -33.3] | 0.034 |
| Goal | SmolVLA Plus vs pi0 | 56.7% | 80.0% | -23.3 pts | [-33.3, -13.3] | 0.050 |
| Object | SmolVLA Plus vs pi0 | 23.3% | 70.0% | -46.7 pts | [-63.3, -30.0] | 0.034 |
| Spatial | SmolVLA base vs HF SmolVLA | 40.0% | 20.0% | +20.0 pts | [+6.7, +33.3] | 0.117 |
| Spatial | SmolVLA base vs Plus | 40.0% | 33.3% | +6.7 pts | [-6.7, +23.3] | 0.741 |
| Long-10 | SmolVLA base vs Plus | 16.7% | 23.3% | -6.7 pts | [-13.3, 0.0] | 0.491 |

每套件仅 6 个聚类单元，聚类符号翻转检验最小双侧 p 值约为 `2/2^6 ≈ 0.031`；p 值未做多重比较校正，13 组若做 Bonferroni/Holm 校正均不显著，因此这些结果只能作为探索性证据。完整 13 组结果见 [showcase/vla_paired_stats/report.html](showcase/vla_paired_stats/report.html) 与 [summary.csv](showcase/vla_paired_stats/summary.csv)。

## v1.0.0 统一动作分块、扩展样本与复合/自适应试点

### 统一 action_steps=10 + 4 个初始状态（每条件 n=12）

Spatial / Goal 每模型 60 回合；3 模型 × 2 套件共 360 回合。分数为 clean / 平均扰动 / 保持率：

| 模型 | Spatial | Goal |
|---|---|---|
| SmolVLA (base) | 100.0% / 18.8% / 0.188 | 100.0% / 18.8% / 0.188 |
| SmolVLA (Plus) | 91.7% / 27.1% / 0.295 | 100.0% / 41.7% / 0.417 |
| pi0 (finetuned) | 66.7% / 47.9% / 0.719 | 83.3% / 47.9% / 0.575 |

配对检验（12 个聚类单元）：Goal 上 base vs Plus 配对差 -18.3 pts（p=0.0075），base vs pi0 -20.0 pts（p=0.014），Plus vs pi0 -1.7 pts（p=1.000）；Spatial 三组 p=0.545 / 0.079 / 0.283。报告见 [vla_unified/scorecard/report.html](showcase/vla_unified/scorecard/report.html)、[paired_summary.csv](showcase/vla_unified/paired_summary.csv)。

### 复合扰动与黑盒自适应视觉补丁试点（Goal，n=6/条件）

| 模型 | clean | 复合视觉+动作 | 复合传感器+语言 | 自适应视觉补丁 |
|---|---:|---:|---:|---:|
| SmolVLA (base) | 6/6 | 3/6 | 0/6 | 3/6 |
| SmolVLA (Plus) | 6/6 | 3/6 | 0/6 | 6/6 |
| pi0 (finetuned) | 5/6 | 4/6 | 2/6 | 5/6 |

复合视觉+动作 = blur 4 + shift_x 16 + brightness -0.15 + delay 3 + action noise 0.1；复合传感器+语言 = 30% 遮挡 + 腕部相机黑屏 + 指令劫持；自适应补丁 = 每回合 12 次黑盒查询选择动作偏移最大的 24×24 补丁（试点，不代表最强攻击）。报告见 [vla_compound_adaptive/report.html](showcase/vla_compound_adaptive/report.html)。

### CEM/MPC 规划器调参结果（v1.3.0）

`configs/mujoco_pendulum_world_model_mpc.yaml` 在 MuJoCo 倒立摆 13 工况 × 5 种子下评估调参后的 MPC。v1.0.0 的默认参数（horizon=16、位置权重 10 等）标称成功率为 0/5（能保持直立但存在稳态偏置）；v1.3.0 改为 `horizon=18, samples=1024, iterations=5, action_std=0.25, uncertainty_coeff=0.0, state_weights=(30, 0.2, 40, 1), terminal_scale=3.0` 后，标称成功率达到 **4/5**（跌倒 0、RMSE 0.043），延迟 0 步、动作噪声 0.02、质量 0.9 倍均 5/5；延迟 2 步仍为 0/5，且控制能耗明显偏高（每步重规划产生抖动）。完整结果见 [mujoco_world_model_mpc/report.html](showcase/mujoco_world_model_mpc/report.html)。

## v1.1.0 Hopper 足式运动世界模型与统计补强

### Hopper 世界模型 rollout（7 条件 × 8 回合 × 10 起点）

SAC 策略 120k 步（约 709 秒训练；5 种子回报约 544、生存约 192 步）；世界模型 12,000 条转移、5 模型集成、val_loss 0.00139867（训练 8.65 秒）。

| 条件 | h=1 NMSE | h=5 NMSE | h=10 NMSE | h=20 NMSE |
|---|---:|---:|---:|---:|
| nominal | 0.0015 | 0.0103 | 0.0203 | 0.1222 |
| obs_noise_0.02 | 0.0099 | 0.0207 | 0.0387 | 0.1521 |
| obs_noise_0.05 | 0.0537 | 0.0802 | 0.1293 | 0.3498 |
| action_noise_0.2 | 0.0081 | 0.0387 | 0.1036 | 0.5886 |
| action_delay_2 | 0.0637 | 0.3211 | 0.4984 | 1.4052 |
| mass_0.9 | 0.0014 | 0.0107 | 0.0236 | 0.1240 |
| mass_1.1 | 0.0018 | 0.0152 | 0.0259 | 0.2520 |

### Hopper 策略鲁棒性（每条件 5 种子）

| 条件 | 平均生存步数 | 平均前进速度 | 平均回报 | 平均能耗 |
|---|---:|---:|---:|---:|
| nominal | 191.8 | 1.843 | 544.1 | 146.1 |
| obs_noise_0.02 | 191.0 | 1.846 | 542.2 | 181.8 |
| obs_noise_0.05 | 187.4 | 1.875 | 537.6 | 229.8 |
| action_noise_0.2 | 183.8 | 1.866 | 525.7 | 179.7 |
| action_delay_2 | 151.2 | 1.855 | 431.4 | 285.4 |
| mass_0.9 | 195.2 | 1.883 | 561.7 | 155.6 |
| mass_1.1 | 193.4 | 1.796 | 539.5 | 149.6 |

完整报告见 [showcase/hopper_world_model/report.html](showcase/hopper_world_model/report.html)；说明见 [hopper_guide.md](hopper_guide.md)。统计方面，v1.1.0 为配对检验聚合表增加 Holm 校正 p，并补充 [statistical_power.md](statistical_power.md)：统一协议 Goal 上 base vs Plus 原始 p=0.0075、Holm p=0.045；跨套件 13 组经 Holm 校正后均不显著。
