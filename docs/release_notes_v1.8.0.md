# RL-ControlBench v1.8.0 Release Notes

发布日期：2026-12-21

v1.8.0 针对 v1.6–v1.7 最大的方法学局限继续推进：把 VLA 统一协议从每套件 6 个任务扩展到 **四个 LIBERO 套件完整 10 个任务（0–9）**，在相同 5 条件、统一 `action_steps=10`、3 个模型下完成 **3600 回合**确认性评测，并重新运行单元级配对检验、10 任务精确任务级符号翻转、任务随机截距混合模型和连续指标。10 任务覆盖让任务级精确检验首次具备通过 12 组 Holm 校正的分辨率（最小双侧 p=2/1024=0.001953 < 0.00417），并实际得到 **4/12 组任务级 Holm 显著**。

## 1. 完整 10 任务统一 VLA 协议

- 新增运行：三个模型（SmolVLA base / SmolVLA-Plus / pi0 微调）在四套件新增任务 **2/3/6/9**，与已有任务 0/1/4/5/7/8 合并；合并后每套件任务 0–9 全 10 个。
- 规模：
  - Spatial / Goal：10 任务 × 8 初始状态 × 5 条件 = **80 聚类、n=80/条件**（400 回合/模型/套件）；
  - Object / Long-10：10 任务 × 4 初始状态 × 5 条件 = **40 聚类、n=40/条件**（200 回合/模型/套件）；
  - 每模型 1200 回合，三模型共 **3600 回合**；seed=1000，`action_steps=10`。
- 展示：`docs/showcase/vla_unified_tasks10/`（总览、评分卡、逐套件对比、12 组配对、逐条件配对、任务明细、10 任务层级分析、混合模型与连续指标）；构建脚本 `scripts/build_showcase_tasks10.py`。
- 现有 `scripts/analyze_vla_hierarchy.py`、`analyze_vla_mixed_effects.py`、`analyze_vla_continuous.py` 均支持 `--showcase vla_unified_tasks10`，并保留默认 6 任务历史结果。

## 2. 主要结果

### 2.1 评分卡（clean / 平均扰动 / 保持率）

| 模型 | Spatial | Goal | Object | Long-10 |
|---|---|---|---|---|
| SmolVLA base | 90.0% / 16.6% / 0.184 | 90.0% / 10.9% / 0.122 | 87.5% / 17.5% / 0.200 | 70.0% / 12.5% / 0.179 |
| SmolVLA-Plus | 97.5% / 25.6% / 0.263 | 96.3% / 21.3% / 0.221 | 97.5% / 25.6% / 0.263 | 77.5% / 18.8% / 0.242 |
| pi0 微调 | 67.5% / 46.3% / 0.685 | 86.3% / 57.5% / 0.667 | 87.5% / 63.1% / 0.721 | 42.5% / 35.6% / 0.838 |

pi0 在标称 clean 上仍低于 SmolVLA-Plus（Spatial/Long-10 明显），但扰动下平均成功率和保持率显著更高；最差条件上 pi0 为 action_delay_5（Spatial/Goal/Object/Long-10 的 2.5%/26.3%/15.0%/15.0%），SmolVLA 两模型在 blur/blackout 上常降到 0%。

### 2.2 单元级聚类配对检验（12 组，Holm 校正）

**9/12 组通过 Holm 显著**（6 任务时为 6/12）：

- Spatial：base−Plus −8.8 pts（Holm 0.006）、base−pi0 −19.3 pts（0.006）、Plus−pi0 −10.5 pts（0.022）；
- Goal：base−Plus −9.5 pts（0.006）、base−pi0 −36.5 pts（0.006）、Plus−pi0 −27.0 pts（0.006）；
- Object：base−Plus −8.5 pts（0.032）、base−pi0 −36.5 pts（0.006）、Plus−pi0 −28.0 pts（0.006）；
- Long-10：三组均不显著（base−Plus −6.5 pts，Holm 0.184；base−pi0 −13.0 pts，Holm 0.129；Plus−pi0 −6.5 pts，Holm 0.256）。

### 2.3 任务层级精确检验（10 任务，1024 种符号模式）

10 任务下任务级最小双侧 p=0.001953，小于 12 组 Holm 首门槛 0.00417；实际 **4/12 组任务级 Holm 显著**：

| 套件 | 对比 | 配对差 | 任务级精确 p | Holm p |
|---|---|---:|---:|---:|
| Spatial | base − pi0 | −19.3 pts | 0.0039 | **0.039** |
| Goal | base − pi0 | −36.5 pts | 0.0020 | **0.023** |
| Object | base − pi0 | −36.5 pts | 0.0020 | **0.023** |
| Object | Plus − pi0 | −28.0 pts | 0.0039 | **0.039** |

其余 8 组未通过 Holm：Goal base−Plus 任务级 p=0.039、Holm 0.125；Goal Plus−pi0 p=0.016、Holm 0.109；Spatial base−Plus p=0.0098、Holm 0.078；Object base−Plus p=0.0195、Holm 0.117；Long-10 三组均不显著。任务层级 CI 明显宽于单元级，但仍支持“pi0 在 Spatial/Goal/Object 的总体扰动鲁棒性优于 base”的跨任务结论；该结论限于 LIBERO 四套件的 10 任务全集，不应外推到其他机器人/任务分布。

### 2.4 任务随机截距混合模型（10 任务）

任务随机截距 SD：Spatial 0.508 [0.326, 0.790]、Goal 0.454 [0.291, 0.708]、Object 0.333 [0.212, 0.523]、Long-10 0.673 [0.435, 1.041]。相对 SmolVLA base 的跨条件平均 OR：Spatial Plus 1.52 [1.22, 1.90]、pi0 2.59 [2.09, 3.22]；Goal Plus 1.53 [1.23, 1.91]、pi0 5.54 [4.48, 6.85]；Object Plus 1.30 [0.97, 1.74]、pi0 4.46 [3.31, 5.99]；Long-10 Plus 1.25 [0.92, 1.70]、pi0 1.71 [1.27, 2.30]。与 6 任务版本相比，Goal pi0 OR 从 3.73 升到 5.54、Spatial 从 2.40 升到 2.59，说明此前 6 任务估计对任务抽样较敏感。

### 2.5 连续指标（10 任务，全条件）

超时率（base / Plus / pi0）：Spatial 68.8% / 60.0% / 49.5%，Goal 73.3% / 63.8% / 36.8%，Object 68.5% / 60.0% / 32.0%，Long-10 76.0% / 69.5% / 63.0%。平均成功步数：Spatial 104.8 / 123.2 / 108.1，Goal 119.8 / 119.5 / 120.1，Object 157.2 / 159.6 / 139.4，Long-10 263.0 / 280.4 / 274.3。平均回合 wall time 约 8.7–18.0 秒。

## 3. 工程、测试与文档

- 新增 `scripts/build_showcase_tasks10.py`；现有层级/混合/连续脚本支持 `--showcase` 参数；新增 `tests/test_vla_hierarchy.py::test_exact_task_signflip_resolution_at_ten_tasks`（验证 10 任务精确最小 p=2/1024 且小于 0.05/12）。
- 版本更新为 **1.8.0**；pytest 为 **98 项**；`scripts/check_docs_numbers.py` 增加 10 任务协议、评分卡、单元级/任务级检验、混合模型、连续指标与 98 测试徽章断言。
- 文档同步：README/README_EN、CHANGELOG、technical report、benchmark baseline、statistical power、vla guide（新增第 15 节）、config reference、reproducibility、safety card、roadmap、landing/showcase/leaderboard、release notes。
- 完整 10 任务实验 CSV、配对报告与合并配置已提交到 `docs/showcase/vla_unified_tasks10/`（约 13.6 MB，192 个文件）；6 任务结果保留为历史对照。

## 4. 仍未完成 / 局限

- **模型覆盖**：仍只评测 3 个检查点（SmolVLA base/Plus、pi0 微调），训练数据/规模/预处理不同，不能把差异归因于架构；没有 Octo、OpenVLA、GR00T、π0.5、DreamerV3、TD-MPC2。
- **攻击与防御**：仍是黑盒/白盒/防御感知梯度补丁与输入净化器，未做策略权重对抗微调/LoRA；pi0 未做梯度反传；无迁移/集成攻击、多补丁联合优化、语言/投毒/后门攻击或认证鲁棒性。
- **遥测与真实场景**：运行遥测只做了 Goal 216 回合审计，仍缺任务进度、轨迹偏差、约束违反与语义失败模式分类；无跨仿真器/真实机器人验证。10 任务仍是仿真 LIBERO 任务全集，不代表真实开放世界。
- **运动控制与世界模型**：Humanoid 仍单种子；Walker2d 延迟 2 步与 Hopper 种子方差大；无 locomotion 模型内策略/MPC；世界模型 h=1–100 审计显示集成不确定性明显欠覆盖。
- **工程与社区**：CPU Docker 镜像已 CI 构建并发布 GHCR；完整 VLA GPU 镜像仍不提供；未上传 PyPI；仍无外部真实用户、外部 PR、独立红队审计或外部代码审查。
