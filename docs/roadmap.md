# 竞赛里程碑与用户计划

本项目面向 2026–2027 年度开源安全奖励计划「原创开源软件」赛道。各校报名时间和提交方式以本校通知为准。西安交通大学校内报名截止时间为 2026 年 12 月 29 日 24:00。项目计划在 2027 年 3 月 15 日前提交初始数据与固定项目链接，并跟踪到 5 月 31 日。实际安排以主办方通知为准。

## v1.14.0 自动识别失效边界（2026-12-26）

新增[延迟扫描与等预算整定](boundary.md)，公开校准、评测和失败分类数据。下一步用独立用户的控制器和其他被控对象检验适用范围。

## v1.13.0 多参数评测（2026-12-26）

新增[交互热力图](showcase/sensitivity/sensitivity.html)与[复现步骤](sensitivity.md)。五种控制器配置在 100 组配对初态上组合质量和延迟。下一步收集独立使用反馈，补充等预算整定与跨模型检验。

## v1.12.0 发行记录（2026-12-26）

[PyPI 正式版](https://pypi.org/project/rl-controlbench/1.12.0/) 与 [GitHub Release](https://github.com/3508723556/RL-ControlBench/releases/tag/v1.12.0) 已发布。已在全新环境核对安装、CPU 快速实验和自定义策略示例，详见[发布验证记录](publishing.md)。这些维护者自测不计为外部用户采用。

## 历史版本记录（2026-12-22，v1.11.0）

已完成并验证：

- 三个纯 NumPy 物理对象 + 可选 MuJoCo `InvertedPendulum-v5` 倒立摆小车适配器
- PID/LQR（任意状态维数）、CEM 轻量学习策略、SB3 四算法训练与加载适配
- 固定延迟、随机抖动延迟（`delay_jitter`）、观测/动作噪声、参数摄动、常值/正弦/脉冲扰动
- 多随机种子、公共随机数、OFAT/网格扫描、95% 置信区间
- 论文图（PNG/PDF）、Plotly 交互页、PDF/Excel/LaTeX/HTML 报告
- FastAPI 仪表盘与 JSON API、CLI、**103 项** pytest 测试 + CI 文档链接/JSON/关键数字一致性校验与 CPU Docker 镜像构建冒烟（含 SB3、MuJoCo、世界模型、Hopper/Walker2d/Ant/Humanoid、VLA 多任务/合并/跨模型/评分卡/配对统计/**完整 10 任务协议与 10 任务精确任务级检验**/迭代与缩放自适应补丁/白盒与防御感知梯度补丁/防御 v1–v3/世界模型噪声增广与 `state_std_floor`/**深度集成不确定性**/**VLA 运行遥测**/CEM-MPC 测试）
- **具身/VLA 评测（四套件完整 10 任务 / 防御感知梯度 / 任务层级推断 / 策略权重级 LoRA）**：通用 LeRobot 策略加载（SmolVLA、SmolVLA-Plus、pi0）、统一 `--action-steps` 与 `--episode-start` 增量扩样、`vla-merge`/`vla-compare`/`vla-scorecard`/`vla-paired`、复合多扰动、迭代式黑盒自适应视觉补丁（12/36/72 查询、24/32px）、白盒梯度补丁（SmolVLA base 9 候选 / Plus 7 候选）、防御感知梯度补丁（经可微 v3 净化器再反传）、`cnn_purify` 三代净化器（v1 残差卷积、v2 `resunet_v2` + `eval_matched`、v3 策略动作损失训练 `train-vla-defense`）/中值滤波/动作 EMA 与防御感知评估、**策略权重级 LoRA 适配**（`train-vla-lora`，留出任务、clean/corrupt 双视图、clean 预算惩罚与 `--lora-path` 闭环）；完成四套件 **完整 10 任务统一协议（0–9；Spatial/Goal 80 聚类，Object/Long-10 40 聚类，共 3600 回合）**、单元级 9/12 与**任务层级精确检验 4/12 Holm 显著**、10 任务混合模型与连续指标、Goal n=12 梯度/防御感知梯度/防御 v3/LoRA v1–v3 对比；静态排行榜见 `docs/leaderboard.html`
- **发布**：v1.11.0 GitHub Release 附 wheel/sdist；**尚未上传 PyPI**（需维护者 PyPI token/Trusted Publisher，见 `docs/publishing.md`）；提供 `requirements-core.lock.txt`、`requirements-vla.lock.txt` 与 [可复现指南](reproducibility.md)，并新增 CI 构建/冒烟验证的 CPU Docker 镜像与 GHCR 发布工作流（不含 PyTorch/MuJoCo/VLA GPU 栈）
- **世界模型评测**：自包含动力学集成网络（倒立摆 7680 条转移，验证损失 0.00139）与多步开环 rollout 鲁棒性评测；**WorldModelPolicy** 在 MuJoCo 倒立摆内训练并对比（195 回合）；**CEM/MPC 重新调参后标称成功 4/5、跌倒 0、RMSE 0.043**（延迟 2 步仍 0/5、能耗偏高）；**Hopper（120k，3 种子 × 10 回合）/ Walker2d（300k，3 种子 × 10 回合）/ Ant（80k，5 种子 × 10 回合，`state_std_floor=0.05` 鲁棒归一化 + 300k 对照）/ Humanoid（250k 单种子探索）** 运动世界模型与 SAC 策略鲁棒性评测（7 条件 rollout + survival/velocity/return/energy 指标；Ant 世界模型观测噪声 h=20 NMSE 115.9→0.694，策略仍对观测噪声降级；Walker2d 延迟 2 步种子方差大；Hopper 多种子方差极大；Humanoid 10 回合标称 220.2 步、世界模型质量摄动失效；状态噪声增广仍为负结果）
- `pip install -e .` 可安装的包结构与复现 manifest
- 演示与展示结果：`runs/demo`（840 回合）、`runs/cem-delay`（105 回合）、`runs/mujoco-pendulum`（180 回合）、`runs/stochastic-delay`（30 回合）；VLA、防御、运动与世界模型报告在 `docs/showcase/`（`vla_unified_tasks10`、`vla_lora_policy_defense`、`vla_unified_tasks6`、`vla_gradient_policy_defense`、`locomotion_multiseed`、`vla_unified24`、`vla_unified12_other`、`vla_adaptive_iterative`、`vla_defense`、`vla_attack_defense_v2`、`mujoco_world_model_mpc`、`walker2d_world_model`、`ant_world_model`、`humanoid_world_model`、`hopper_world_model` 等）

## 报名与首次使用

- [ ] 依本校通知核对报名表、签名和提交回执。
- [x] 公开仓库、首个 Release 与演示报告。
- [x] 发布[中文试用包](https://github.com/3508723556/RL-ControlBench/releases/download/v1.12.0/RL-ControlBench-1.12.0-trial.zip)并在独立环境中核对流程。
- [x] 增加 CPU 快速上手、配对随机初态实验和自定义策略对照示例，见[试用指南](quickstart.md)。
- [ ] 邀请一位非开发者独立安装并替换控制律，记录是否跑通、首个卡点和是否继续使用。

## 2027-01-15 前的方法学与可复现实验

- [x] 增加 MuJoCo `InvertedPendulum-v5` 外部环境适配层（4 维观测、归一化力输入、跌倒记录、质量/阻尼/执行器摄动、解析线性化）。
- [x] 增加 SmolVLA + LIBERO 闭环 VLA 评测（图像/语言/动作扰动，4090 实测）。
- [x] 扩展 VLA 多模型/多任务/多回合：通用 LeRobot 策略加载、逐任务统计与热力图、分片合并、跨模型对比；完成 10 任务 210 回合、第二个 SmolVLA 检查点与 π0 微调检查点对比。
- [x] 跨 LIBERO 套件（Spatial/Object/Goal/Long-10）评测、SmolVLA-Plus 检查点、鲁棒性评分卡与展示报告（v0.8.0）。
- [x] 匹配种子配对统计检验（聚类 bootstrap + 符号翻转置换）、`docs/benchmark_baseline.md` 与项目主页（v0.9.0）。
- [x] 统一动作分块 + Spatial/Goal 扩展样本（n=12）、复合多扰动、黑盒自适应视觉补丁试点、静态排行榜、v1.0.0 wheel/sdist 发布（v1.0.0）。
- [x] Hopper 足式运动环境、SAC 策略、动力学世界模型、rollout 误差与 survival/velocity/return/energy 指标（v1.1.0）；人形/四足完整控制策略仍待接入。
- [x] Holm 多重比较校正、统计功效与样本量说明、`rlcb init-config`、英文 README、安全卡与 CI 文档校验（v1.1.0）。
- [x] Spatial/Goal 扩到 24 聚类（8 个初始状态，n=24/条件）、迭代式自适应补丁（12/36 查询）、CNN 图像净化/中值滤波/动作 EMA 防御与防御感知评估、Walker2d/Ant 运动世界模型（v1.2.0）；策略级防御训练与梯度攻击仍待完成。
- [x] 四套件统一协议补齐（Object/Long-10 n=12）、攻击缩放（72 查询、32px）、`resunet_v2` + `eval_matched` 防御 v2、CEM/MPC 调参（标称 4/5）、Walker2d 300k 策略与 24k 世界模型、Ant 300k 对照与 40k 消融、Humanoid-v5 探索性基线（v1.3.0）。
- [x] 四套件扩到每套件 6 个任务（Spatial/Goal 48 聚类、Object/Long-10 24 聚类）、白盒梯度自适应补丁（SmolVLA base/Plus）、策略级防御训练 v3（`train-vla-defense`，验证动作 MSE 0.3447→0.1671，闭环仍无显著净收益）、Walker2d/Ant 3 随机种子与 Ant 世界模型噪声增广消融（v1.4.0）。
- [x] 任务层级 bootstrap 与精确任务级符号翻转（6 任务下 0/12 通过 12 组 Holm）+ 任务级功效表、防御感知白盒梯度补丁（base/Plus 均 7/12，clean+v3 11/12）、Ant `state_std_floor=0.05` 归一化修复（obs0.02 h=20 NMSE 115.9→0.733）、Walker2d/Ant 3 种子 × 10 回合评测、版本化排行榜/层级分析脚本、关键数字一致性检查、环境 lock 文件与社区模板（v1.5.0）。
- [x] 任务随机截距 Logistic 混合模型 + 连续指标 + 官方 LeRobot clean 流程对齐（35/36 逐回合一致）、防御感知梯度/复合扰动强度 3 种子与三档参数对照、Ant 5 种子 + Hopper 3 种子 × 10 回合评测、VLA 预/后处理与策略前向计时字段、CLI `--seed` 覆盖（v1.6.0）。
- [x] 世界模型 5 成员深度集成不确定性与 h=1–100 长时域校准审计（标称 h=100 NMSE 0.65–400.97，留出 90% 覆盖率 0%–87.5%）、VLA 动作平滑度/饱和率/分位延迟/峰值显存遥测（216 回合审计）、CI 构建验证的 CPU Docker 镜像与 GHCR 发布工作流（v1.7.0）。
- [x] 四套件完整 10 任务统一 VLA 协议（0–9；Spatial/Goal 80 聚类、Object/Long-10 40 聚类，共 3600 回合）、单元级 9/12 与任务层级精确检验 4/12 Holm 显著、10 任务混合模型/连续指标、`--showcase` 通用分析脚本与 10 任务精确符号翻转单测（v1.8.0）。
- [x] 策略权重级 LoRA 防御（v1.9.0）：冻结 SmolVLA 的 33 个 action-expert/动作投影线性层，v1 同任务单视图试点出现 clean 崩溃（base 12/12→6/12）；v2/v3 改为留出任务 1/2/3/5/6/8/9（评测 0/4/7）、clean/corrupt 双视图、留出验证帧与 clean 预算惩罚/梯度裁剪，两模型 clean 保持 12/12，Plus blur/strong compound/delay 与 base 自适应梯度补丁仅有 +1 回合点估计且各自组内 Holm 均不显著；101 项 pytest、19 个模板、排行榜/报告/数字断言更新。
- [x] LoRA 全 10 任务确认、3 seed 方差与 v4 多视图消融（v1.10.0）：Goal 0–9 × 4 初始状态（n=40/条件）12 组配对单元级与 10 任务任务级 Holm 均为 0/12 显著（base clean 36→35/40、delay 20→18/40、梯度 11→15/40；Plus delay 14→15、梯度 18→19）；seed 1/2 复核显示 3 任务 +1 不稳健；v4 `--corrupt-views 2 --corruption-aggregation max` 验证 MSE 略降但闭环仍不显著；101→102 项 pytest、新配置/检查点/报告/遥测/多种子 CSV。
- [x] 端到端 PGD 对抗式 LoRA v5 与全图 l_inf 评估（v1.11.0）：`train-vla-lora` 支持随机起点 2 步全图 l_inf PGD 对抗训练；`VLACondition` 新增 `gradient_linf` 评估（逐相机 int8 delta ≤8 像素、每帧叠加）与 `configs/vla_lora_pgd_linf.yaml`。结果为阴性：v5 base 退回 step 0 恒等，Plus 梯度补丁 7/12（baseline 10），PGD-linf 下 Plus baseline/v3/v5 均为 9/12（n=12，p=1.0）；103 项 pytest。仍未做更大预算对抗微调、pi0、跨仿真器/真机、Humanoid 多种子、异方差概率世界模型与 locomotion MPC。
- [x] 自包含动力学集成世界模型训练与多步 rollout 鲁棒性评测（4090 实测，2240 条 rollout 样本）；CEM/MPC v1.3.0 调参后标称 4/5（能耗偏高、2 步延迟仍 0/5）。
- [x] 增加足式/四足/人形 MuJoCo 环境（Hopper / Walker2d / Ant / Humanoid）的 locomotion 指标族（速度、生存时间、跌倒率、回报、能耗）与适配示例（v1.1–v1.3）；Humanoid 仅 250k 探索性基线，成熟人形策略仍待训练。
- [ ] 增加基准回归：`configs/` 中提供可一键复现的延迟、噪声、摄动、扰动四组实验。
- [x] 增加参数摄动扫描（`configs/spring_damper_parameters.yaml` 覆盖刚度/阻尼/质量，`configs/inverted_pendulum_parameters.yaml` 覆盖摆长/阻尼/重力，`configs/mujoco_pendulum.yaml` 覆盖质量）。
- [x] 增加固定延迟与随机抖动延迟（`delay_jitter`）选项。
- [ ] 用 5–10 个种子跑出稳定基线结果，写入 `docs/benchmark_baseline.md`。

## 2027-02-15 前的真实科研使用与论文级输出

- [ ] 邀请 3–5 位同学/课题组真实用户安装使用，记录 issue 与使用反馈，不虚构用户数据。
- [ ] 根据用户反馈修复安装、配置、导出问题；补齐 `CHANGELOG.md`。
- [ ] 提供一篇可复现实验报告（含 LaTeX 源码与图），作为示例论文附录。
- [ ] 完成一次外部代码审查（至少 1 名非作者贡献者提交 PR 并被合并）。
- [x] GitHub Actions 覆盖核心测试矩阵与可选 RL 测试。

## 2027-03-15 前：冻结项目链接与初始数据

- [ ] 确认最终项目地址并提交初始数据；此后不更换项目链接与参赛者。
- [x] 通过 GitHub Actions 可信发布上传 PyPI，并从正式索引验证安装。
- [ ] 录制 3 分钟演示视频：从安装、运行实验到查看报告与仪表盘。

## 2027-03-16 至 2027-05-31：积累采用量与质量证据

- [ ] 持续迭代与回应 issue，每周至少一次维护记录。
- [ ] 分开记录仓库关注、下载次数、明确反馈的独立试用者和实际复用案例。去重后按月归档，引用前征得同意。
- [ ] 完成版本文档与最终提交材料，确保所有图表和数字可从 `manifest.json` 追溯。
- [ ] 遵守 AI 辅助开发披露与署名规范；提交代码由本人理解、审核并负责。

## 风险与应对

| 风险 | 应对 |
|---|---|
| 评分细则未拿到，方向偏差 | 在 12 月下旬前向联系老师确认实际评价指标、AI 规定与提交格式 |
| RL 模型训练不收敛或依赖过重 | 核心评测不依赖 GPU；SB3 为可选扩展，内置 CEM 与经典控制器保证基线可运行 |
| 功能铺得太开、缺少深度 | 以「延迟 vs 鲁棒性」为主实验叙事，其他扰动作为对照；优先把可复现报告与真实用户做扎实 |
| 用户数不足 | 从课题组和课程助教场景切入，提供真实可用的安装与报告生成流程，记录真实反馈而非夸大 |
| 平台/依赖兼容 | 锁定 Python 3.10+，CI 覆盖核心路径；可选依赖延迟导入 |
