# RL-ControlBench v1.7.0 Release Notes

发布日期：2026-12-21

v1.7.0 继续针对 v1.6.0 之后的局限补强：给世界模型增加 5 成员深度集成不确定性与 h=1–100 长时域校准评测；给 VLA 评测增加动作平滑度、饱和率、分位延迟和峰值显存遥测，并完成 3 模型 × 6 条件 × n=12 的运行遥测审计；同时新增 CPU Docker 镜像、CI 构建冒烟测试与 GHCR 发布工作流。

## 1. 世界模型深度集成不确定性与 h=1–100 长时域

- `embodied/world_model_eval.py`：`evaluate_rollouts` 改为让 5 个集成成员各自独立滚动（不再每步对增量取均值），预测均值用于 NMSE/RMSE/max error，新增 `ensemble_std_norm`（标准化状态空间成员标准差 RMS）、`ensemble_std_raw`（原始状态单位）与 `n_models`；`summarize_world_model_rows` 同步汇总均值与 95% CI。
- 新增 `scripts/evaluate_world_model_uncertainty.py` → `docs/showcase/world_model_uncertainty/`（报告、`long_horizon_summary.csv`、`calibration_summary.csv`、`long_horizon_rollouts.csv` 与两张图）。
- 规模：Walker2d / Ant（`state_std_floor=0.05`）/ Hopper / Humanoid × 7 条件 × 8 episode × 10 起点 × horizon=1/5/10/20/50/100。偶数 episode 上按矩估计残差方差，奇数 episode 上留出评估各向同性高斯 NLL 与卡方区间覆盖率。
- 标称 h=50/h=100 NMSE：Walker2d 0.737 / 9.406，Ant 0.442 / 0.652，Hopper 0.250 / 58.954，Humanoid 1.257 / 400.972；观测噪声 0.02 下 h=100：Walker2d 8.871、Ant 0.729、Hopper 187.5、Humanoid 1.55×10⁶。
- 标称条件下留出 episode 的 90% 卡方区间实际覆盖率仅 **0%–87.5%**（名义 90%），说明“集成分歧 + 各向同性残差校准”不足以覆盖跨轨迹难度差异；集成分歧与误差的 Spearman ρ 在 Walker2d 为 0.70–0.88、Hopper h=100 为 0.972，但 **Ant 标称 h=100 为 −0.307**，Humanoid 在 action-noise 0.2/h=100 为 0.998。
- 结论：成员方差对部分环境/时域有误差排序价值，但不能直接当作规划安全约束或可靠置信区间；该审计是重要的边界/阴性结果，下一步需异方差概率世界模型或更好的校准。

## 2. VLA 运行遥测审计（Goal，3 模型 × 6 条件 × n=12 = 216 回合）

- `embodied/vla_eval.py` 新增每回合遥测字段：`mean_action_l2`、`mean_action_delta_l2`、`action_saturation_frac`、`policy_step_ms_mean`、`policy_step_ms_p50`、`policy_step_ms_p95`、`peak_gpu_memory_mb`；既有 `preprocess_time_s`、`policy_forward_time_s`、`policy_step_ms_mean` 保持兼容。新增纯函数 `summarize_action_telemetry` 与单元测试。
- 新增 `configs/vla_operational_audit.yaml`（包内模板共 18 个）、`scripts/analyze_vla_operational.py` → `docs/showcase/vla_operational_audit/`（报告、按模型/条件汇总 CSV、逐回合明细与图）。
- 条件（Goal 任务 0/4/7 × 4 初始状态，`action_steps=10`，seed=1000）：clean、blur_r8、action_delay_5、language_override、compound_visual_action_strong、compound_sensor_language。
- 成功数/12：SmolVLA base **12 / 0 / 8 / 1 / 1 / 0**（总体 30.6%）；SmolVLA-Plus **12 / 9 / 8 / 3 / 6 / 0**（52.8%）；pi0 **10 / 7 / 6 / 7 / 2 / 4**（50.0%）。
- 运行遥测（跨 72 回合/模型）：
  - 策略前向 P95 延迟约 **156.2 / 208.4 / 211.4 ms**（base / Plus / pi0），P50 约 1.22 / 1.22 / 1.64 ms（P50 对应动作块缓存步，P95 对应模型前向步）；共享 RTX 4090 受其他任务竞争影响，不能当作纯推理基准。
  - 峰值显存（`torch.cuda.max_memory_allocated`）约 **923 / 937 / 8617 MB**。
  - 强视觉+动作复合扰动下相邻动作变化 L2 从 clean 的 **0.099 / 0.107 / 0.106** 升到 **0.611 / 0.586 / 0.543**，显示明显动作抖动/振荡。
  - 动作饱和率（|a|≥0.99）整体为 7.7% / 7.0% / 10.4%，clean 反而更高（13.3% / 10.0% / 10.7%）；没有回合达到“饱和率≥0.5”，因此饱和率不能区分这些失败。
  - 高动作变化（>2×clean 均值）在失败回合中占比：base **40.0%**（20/50）、Plus **58.8%**（20/34）、pi0 **30.6%**（11/36）；成功回合中仅 9.1% / 21.1% / 5.6%。这是启发式运行描述符，不是语义失败原因。
  - 所有失败均为超时，未出现 early termination；仍缺任务进度、轨迹偏差和约束违反等需要环境内部状态的连续指标。
- 说明：该批运行使用 v1.7.0 工作树代码（运行时版本字符串在发版前仍显示 1.6.0，manifest 记录为 1.6.0）；`vla_episodes.csv` 已包含上述新遥测列。

## 3. Docker CPU 镜像与工程

- 新增根目录 `Dockerfile`、`.dockerignore` 与 `.github/workflows/docker.yml`：CPU 镜像安装核心包与 `[web,interactive]`（不含 PyTorch/MuJoCo/VLA GPU 栈），在每次 push/PR 构建并运行 `rlcb --version`、`rlcb init-config` 与 `rlcb validate` 冒烟测试；版本 tag 触发 GHCR 发布（`ghcr.io/3508723556/rl-controlbench:<tag>` 与 `:latest`）。
- 版本更新为 **1.7.0**；pytest 为 **97 项**；`scripts/check_docs_numbers.py` 新增世界模型不确定性、VLA 运行遥测、Docker/GHCR 与模板数量断言（总断言数 **105 条**）。
- 文档同步：README/README_EN、CHANGELOG、technical report、benchmark baseline、vla guide、world-model guide、locomotion guide、safety card、config reference、reproducibility、publishing、roadmap、landing/showcase/leaderboard。

## 4. 仍未完成 / 局限

- **VLA 任务与模型覆盖**：统一协议仍是每套件 6/10 个非随机任务、每模型单检查点；任务层级精确检验 0/12 Holm 显著，不能外推到未测任务。
- **防御与攻击**：仍未做策略权重对抗微调/LoRA；防御只是输入净化器；pi0 未做梯度反传；无迁移/集成攻击、多补丁联合优化、语言/投毒/后门攻击或认证鲁棒性。
- **运行遥测深度**：已有动作平滑度、饱和率、分位延迟、峰值显存与启发式运行描述符，但仍缺任务进度、轨迹偏差、约束违反、算力/显存时间序列和系统失败模式分类；共享 4090 计时不能替代专用延迟基准。
- **运动控制与世界模型**：Walker2d 3 种子、Ant 5 种子、Hopper 3 种子、Humanoid 仍单种子；Walker2d 延迟 2 步与 Hopper 种子方差仍大；无 locomotion 模型内策略或 MPC。世界模型长时域审计显示 h=100 误差大且集成不确定性欠覆盖，尚未实现异方差概率世界模型或长时域规划。
- **工程与社区**：完整 VLA 仍需 Linux GPU、本地权重和特定环境，未进入普通 hosted CI；已提供构建验证的 CPU Docker 镜像，但没有 GPU VLA 镜像；未上传 PyPI；仍无外部真实用户、外部 issue/PR、独立红队审计或跨仿真器/真机验证。
