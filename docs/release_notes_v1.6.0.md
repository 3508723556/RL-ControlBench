# RL-ControlBench v1.6.0 Release Notes

发布日期：2026-12-21

v1.6.0 针对 v1.5.0 之后的局限继续改进：为 VLA 结果补充任务随机截距混合模型与连续/运行指标，增加官方 LeRobot/LIBERO clean 流程对齐检查；把梯度/防御感知攻击和复合扰动强度对照扩展到多种子或三档强度；将 Ant 运动策略扩到 5 个种子、Hopper 补到 3 个种子；并补齐运行计时字段、CLI `--seed` 覆盖与可复现展示脚本。与此同时，任务覆盖、策略权重级防御、pi0 梯度反传、Humanoid 多种子和外部社区证据等局限仍明确保留。

## 1. VLA 方法学与连续指标

- **任务随机截距混合模型**（`scripts/analyze_vla_mixed_effects.py` → `docs/showcase/vla_unified_tasks6/extended/mixed_effects_report.html`）：
  - 每个 LIBERO 套件拟合 Bernoulli-logit 混合模型：`success ~ model + condition + (1 | task_id)`，使用 `statsmodels.BinomialBayesMixedGLM`，共 720/720/360/360 个观测（Spatial/Goal/Object/Long-10），每套件 6 个任务。
  - 任务随机截距 SD：Spatial 0.368、Goal 0.320、Object 0.323、Long-10 0.734。
  - 相对 SmolVLA base、跨条件平均 OR：Goal Plus 1.60 [1.23, 2.09]、pi0 3.73 [2.86, 4.87]；Object Plus 1.06 [0.74, 1.53]、pi0 3.69 [2.56, 5.34]；Spatial Plus 1.31 [1.00, 1.73]、pi0 2.40 [1.84, 3.13]；Long-10 Plus 1.41 [0.96, 2.07]、pi0 1.30 [0.88, 1.92]。
  - 该模型是精确任务级符号翻转检验（仍为 0/12 Holm 显著）的参数化补充，不能替代任务层级推断，也不能把 6 个非随机任务外推到未测任务。
- **连续与运行指标**（`scripts/analyze_vla_continuous.py` → `docs/showcase/vla_unified_tasks6/extended/continuous_metrics_report.html`）：
  - Goal 全条件超时率：base 68.3%、Plus 56.3%、pi0 37.1%；Long-10：80.8% / 70.0% / 71.7%。
  - Goal 平均成功步数：base 113.3、Plus 109.9、pi0 105.1；Long-10：242.4 / 275.6 / 273.0。
  - 平均回合 wall time 约 8.6–19.3 秒；`max_abs_action` 几乎全部饱和到 1.0，区分度低。
  - 新运行的 `vla_episodes.csv` 增加 `preprocess_time_s`、`policy_forward_time_s`、`policy_step_ms_mean`；已提交的旧 6 任务 CSV 没有这些遥测列，文档已注明。
- **官方 LeRobot/LIBERO clean 流程对齐**（`docs/showcase/vla_official_alignment/report.html`）：
  - 使用官方 `lerobot-eval` 对 Goal 任务 0/4/7 × 4 个初始状态（n=12）、`n_action_steps=10`、seed=1000 做无扰动评测。
  - SmolVLA base：官方 12/12 vs 本平台 12/12；SmolVLA-Plus：12/12 vs 12/12；pi0：11/12 vs 10/12。
  - 36 个逐回合结果中 **35/36 一致**；唯一差异为 pi0 任务 4 episode 2（本平台失败、官方成功）。官方流程只覆盖 clean，鲁棒性扰动仍属本平台扩展协议。

## 2. 攻击、防御与复合扰动

- **梯度/防御感知攻击 3 种子重复**（seeds 1000/1001/1002 → `docs/showcase/vla_gradient_policy_defense/multiseed_attack_report.html`）：
  - 每种子 n=12，成功数/12：无防御梯度 base **4.33±1.15**（池化 13/36）、Plus **9.00±1.00**（27/36）；防御感知梯度 base **6.33±0.58**（19/36）、Plus **6.67±0.58**（20/36）。
  - seed 1000 同防御 clean 为 11/12；v3 对 base 固定补丁有部分缓冲，对 Plus 反而降低成功，仍不能称“防御解决”。
  - 单种子 n=12 配对检验在 Holm 后均不显著；防御仍是测试时输入净化器，策略权重完全冻结，未做策略权重对抗微调/LoRA。
- **复合扰动强度对照**（`configs/vla_compound_strength.yaml` → `docs/showcase/vla_compound_strength/report.html`）：
  - Goal n=12/条件，mild / medium / strong 视觉+动作组合（`blur 2/4/6`、`shift 8/16/24`、`delay 2/3/4`、`action noise 0.05/0.1/0.15`）与 sensor+language。
  - 成功数/12：base 6/5/1/0，Plus 12/5/6/0，pi0 7/6/2/4。
  - strong vs mild：base −41.7 pts（raw p=0.125，Holm 0.833）、Plus −50.0 pts（p=0.032，Holm 0.352）、pi0 −41.7 pts（p=0.075，Holm 0.650）；12 组 Holm 后均不显著，且 Plus 的强度响应不单调（medium 5 < strong 6）。

## 3. 运动控制与世界模型

- **Ant 扩到 5 个种子**（seed 0–4，80k SAC，每条件 10 回合）：标称生存 **653.6±152.3**、fall 0.50±0.20，观测噪声 0.02 生存 **410.6±104.2**（fall 0.74），延迟 2 步 296.3±128.0。相比 3 种子估计（757.8±38.0 / 212.9±30.1），5 种子显示小种子数会明显偏移结论；策略本身在观测噪声下仍系统性降级。
- **Ant 世界模型鲁棒归一化**：`state_std_floor=0.05` 下 h=20 obs0.02 NMSE **0.694±0.116**（旧非鲁棒版 115.93±1.48），raw RMSE 0.662 与标称 0.660 基本持平；状态噪声增广仍是负结果。
- **Hopper 补到 3 个种子**（120k SAC，每条件 10 回合）：标称生存 **532.5±418.8**（seed 0/1/2 为 191.8/1000.0/405.6），延迟 2 步 72.3±56.1；单种子 191.8 不具代表性，种子方差仍极大。
- **Walker2d 保持 3 个种子**（300k SAC，每条件 10 回合）：标称生存 602.0±164.6、fall 0.57±0.29、延迟 2 步 173.1±282.5（seed 1/2 仅 10 步即跌倒）。
- **Humanoid 仍为单种子探索基线**（250k SAC，10 回合标称 220.2 步，fall 1.0；世界模型质量摄动下仍失效）。
- 完整逐种子 CSV 与图见 `docs/showcase/locomotion_multiseed/report.html`；历史单环境与 3 种子结果继续保留作对照。

## 4. 工程、复现与文档

- CLI `rlcb vla-eval --seed` 可覆盖配置中的 `seed`，便于攻击/防御多种子运行；新增 `tests/test_cli.py::test_vla_eval_seed_override`。
- `requirements-core.lock.txt` 增加 `statsmodels==0.14.6`、`patsy==1.0.2`；`pyproject.toml` 的 `dev` 依赖增加 `statsmodels>=0.14`。
- 新增模板 `configs/vla_compound_strength.yaml` 与包内副本（共 17 个配置模板）。
- `scripts/check_docs_numbers.py` 扩展到约 85 条断言，覆盖混合模型、连续指标、官方对齐、3 种子攻击、复合强度和 Ant 5 种子/Hopper 3 种子等数字。
- 展示聚合脚本纳入 `scripts/`：`build_showcase_multiseed.py`、`build_showcase_attack_seeds.py`、`build_showcase_compound_strength.py`、`build_showcase_official_alignment.py`；`build_leaderboard.py` 支持单种子条目的 `(1 seed)` 显示，避免 `nan±nan`。
- 版本号更新为 1.6.0；pytest 为 **96 项**；文档同步更新 README/README_EN、CHANGELOG、technical report、benchmark baseline、statistical power、vla guide、locomotion guide、safety card、config reference、roadmap、publishing、landing/showcase/leaderboard。

## 5. 仍未完成 / 局限

- **VLA 任务覆盖与非随机抽样**：统一协议仍只有每套件 6/10 个任务（0/1/4/5/7/8），且非随机抽取；任务层级精确检验 0/12 Holm 显著，混合模型只是参数化补充，不能证明对未测任务成立。
- **样本量与模型混杂**：攻击/防御/复合强度仍主要是 Goal n=12 的试点；单检查点、无 VLA 检查点/训练种子方差，模型间训练数据、规模、预处理和相机配置不同，不能归因于架构本身。
- **攻击与防御深度不足**：pi0（3B）未做梯度反传；无迁移/集成攻击、多补丁联合优化、语言攻击、投毒/后门、动作层自适应攻击或认证鲁棒性；未做策略权重对抗微调、LoRA、对抗数据混合或多攻击联合训练；防御感知梯度下仍显著低于同防御 clean，21 组防御配对 Holm 后均不显著。
- **运动控制短板**：Walker2d（3 种子）延迟 2 步方差极大；Hopper 多种子方差极大；Humanoid 仍为单种子弱基线（约 220 步）；无 locomotion 模型内策略或 locomotion MPC；倒立摆 CEM/MPC 仅标称 4/5、能耗高、2 步延迟 0/5；世界模型仍只做到开环 h=20，没有长时域规划、概率不确定性或复合分布偏移。
- **连续指标不完整**：已有超时率、成功步数、回合耗时和新增的预处理/前向计时字段，但仍缺轨迹偏差、任务进度、约束违反、显存/算力开销与系统失败模式分类；旧 6 任务 CSV 无新遥测列。
- **模型覆盖与真实场景**：没有 Octo、OpenVLA、GR00T、π0.5、DreamerV3、TD-MPC2，也无论文级跨仿真器或真实机器人验证。
- **工程与社区**：完整 VLA 复现仍依赖 Linux GPU、本地权重和特定环境，未进入普通 hosted CI；无构建验证的 Docker 镜像；未上传 PyPI；仍无外部真实用户、外部 issue/PR、独立红队审计或外部代码审查；英文 README 仍以中文文档为主、缺短视频演示与正式论文。
