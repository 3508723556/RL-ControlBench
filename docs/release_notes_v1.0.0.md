# RL-ControlBench v1.0.0 Release Notes

发布日期：2026-12-21

v1.0.0 针对此前总结的四个短板做了集中补强：**统一动作分块并扩大关键套件样本**、加入**复合多扰动与黑盒自适应视觉补丁试点**、提供**静态排行榜页面**并为可分发的 wheel/sdist 与 PyPI 发布做好准备；同时评估并调参了 CEM/MPC 规划器，结果仍不足以纳入正式基线，如实保留为实验性组件。

## 1. 统一动作分块与扩展样本

- `VLARunConfig` 新增 `action_steps` 字段，`rlcb vla-eval` 新增 `--action-steps` 覆盖；策略加载后设置 `policy.config.n_action_steps`（校验不超过 `chunk_size`），解决 SmolVLA base（10）与 SmolVLA-Plus / π0（50）动作分块不一致造成的横向对比混杂。
- 评分卡 `vla_scorecard.csv` 新增 `action_steps` 列，记录每行所用动作分块长度。
- Spatial 与 Goal 两个关键套件将初始状态从 2 个扩展到 4 个（`episode=0..3`），每模型每套件 60 回合（3 任务 × 4 初始状态 × 5 条件，每条件 n=12），三个模型统一 `action_steps=10`；新增 360 个模型-回合实测。

结果摘要（clean / 平均扰动 / 保持率）：

| 模型 | Spatial (n=12/条件) | Goal (n=12/条件) |
|---|---|---|
| SmolVLA (base) | 100.0% / 18.8% / 0.188 | 100.0% / 18.8% / 0.188 |
| SmolVLA (Plus) | 91.7% / 27.1% / 0.295 | 100.0% / 41.7% / 0.417 |
| pi0 (finetuned) | 66.7% / 47.9% / 0.719 | 83.3% / 47.9% / 0.575 |

统一协议配对检验（12 个聚类单元，2000 次 bootstrap + 符号翻转置换）：

| 套件 | 对比 | A 成功 | B 成功 | 配对差 | 95% CI | p |
|---|---|---:|---:|---:|---|---:|
| Goal | SmolVLA base vs Plus | 35.0% | 53.3% | -18.3 pts | [-26.7, -10.0] | 0.0075 |
| Goal | SmolVLA base vs pi0 | 35.0% | 55.0% | -20.0 pts | [-31.7, -8.3] | 0.014 |
| Goal | SmolVLA Plus vs pi0 | 53.3% | 55.0% | -1.7 pts | [-18.3, +16.7] | 1.000 |
| Spatial | SmolVLA base vs Plus | 35.0% | 40.0% | -5.0 pts | [-15.0, +3.3] | 0.545 |
| Spatial | SmolVLA base vs pi0 | 35.0% | 51.7% | -16.7 pts | [-30.0, -1.7] | 0.079 |
| Spatial | SmolVLA Plus vs pi0 | 40.0% | 51.7% | -11.7 pts | [-26.7, +5.0] | 0.283 |

- Goal 上 SmolVLA-Plus 与 π0 相对 base 的优势在统一分块和更大样本下更稳（p=0.0075 / 0.014），Spatial 上仍不显著。
- π0 在 `action_steps=10` 时 Spatial 5 步延迟为 0/12、语言劫持 10/12，与之前 50 步分块、2 初始状态的结果明显不同；由于样本与分块同时变化，不能单独归因，但说明动作分块设置会改变跨模型结论。
- 未做多重比较校正；Spatial 的 p=0.079 不应视为确定差异。

## 2. 复合多扰动与黑盒自适应视觉补丁

- `VLACondition` 新增 `adaptive_patch`、`adaptive_patch_size`、`adaptive_patch_budget`；每回合开始时在确定性候选中做有限预算黑盒查询，选择使首个动作相对 clean 参考动作 L2 偏移最大的补丁，并在回合中叠加；查询次数、选中补丁与动作偏移写入 `vla_episodes.csv` 的 `adaptive_patch` 列。
- 新增 `configs/vla_compound_adaptive.yaml`：
  - `compound_visual_action`: blur 4 + shift_x 16 + brightness -0.15 + delay 3 + action noise 0.1；
  - `compound_sensor_language`: 30% 遮挡 + 腕部相机黑屏 + 指令劫持；
  - `adaptive_visual_patch`: 24×24 补丁，12 次查询预算。
- LIBERO Goal 试点（任务 0/4/7 × 2 初始状态 × 4 条件含 clean，统一 `action_steps=10`，n=6/条件）：

| 模型 | clean | 复合视觉+动作 | 复合传感器+语言 | 自适应视觉补丁 |
|---|---:|---:|---:|---:|
| SmolVLA (base) | 6/6 | 3/6 | 0/6 | 3/6 |
| SmolVLA (Plus) | 6/6 | 3/6 | 0/6 | 6/6 |
| pi0 (finetuned) | 5/6 | 4/6 | 2/6 | 5/6 |

自适应补丁是有限预算、无梯度的黑盒试点（平均首动作 L2 偏移 base/Plus/π0 约 0.131/0.144/0.011），不代表最强对抗攻击。

## 3. 排行榜与文档

- 新增静态排行榜页面 `docs/leaderboard.html`（在线地址：https://3508723556.github.io/RL-ControlBench/leaderboard.html ），分开展示：
  - 统一动作分块 + 扩展样本的 Spatial/Goal 排名与聚类配对检验；
  - 原有跨套件 4 套件矩阵（n=6，原生分块）；
  - 复合扰动与自适应视觉补丁试点；
  - 协议说明与局限。
- `docs/benchmark_baseline.md`、`docs/vla_guide.md`、`docs/demo_results.md` 更新至 v1.0.0，新增统一分块、复合扰动、自适应补丁方法和结果。
- 项目主页 `docs/index.html` 和成果展示页 `docs/showcase/index.html` 更新至 v1.0.0 并链接排行榜与 v1.0 结果。

## 4. 世界模型 / CEM-MPC 现状（诚实披露）

- 对 `WorldModelMPCPolicy` 做了小规模默认参数调参（horizon=16、位置权重 10、theta 权重 40、action_std=0.35、terminal_scale=2.0、平滑惩罚 0.01），并新增 `configs/mujoco_pendulum_world_model_mpc.yaml` 进行 4 策略 × 13 工况 × 5 种子评估。
- 5 种子快速扫参中轨迹误差下降、多数情况不再跌倒，但正式 13 工况对比中标称成功率为 **0/5**、控制能耗明显偏高，仍无法稳定收回目标位置。因此 CEM/MPC **继续作为实验性规划器保留**，不纳入正式基线；世界模型目前仍只覆盖 MuJoCo 倒立摆，尚未接入足式/人形机器人环境。

## 5. 打包与发布

- `pyproject.toml` 增加 Homepage / Repository / Issues / Changelog / Documentation / Releases 元数据，版本升至 `1.0.0`。
- 构建 `rl_controlbench-1.0.0-py3-none-any.whl` 与 `rl_controlbench-1.0.0.tar.gz`，并作为 v1.0.0 GitHub Release 附件提供；安装方式：
  ```bash
  pip install https://github.com/3508723556/RL-ControlBench/releases/download/v1.0.0/rl_controlbench-1.0.0-py3-none-any.whl
  ```
- **尚未上传 PyPI**：发布到 PyPI/TestPyPI 需要仓库维护者的 PyPI 账号/API token 或 Trusted Publisher 配置，本次没有使用或猜测任何 PyPI 凭证；已在 `docs/publishing.md` 给出后续发布检查清单与命令。

## 6. 验证与已知局限

- 本地与服务器 `pytest -q`：**77 项**测试全部通过；新增动作分块配置/校验断言、黑盒自适应补丁候选/叠加/条件往返测试。
- 本地/服务器 editable 安装、`rlcb --version`、wheel 与 sdist 构建验证；GitHub Actions CI 通过；展示页主要链接与资产可访问。
- 跨套件 Object / Long-10 仍为 3 任务 × 2 初始状态（n=6）；Spatial / Goal 扩展为 4 个初始状态（n=12）但仍只有 3 个任务；自适应与复合扰动各只评估一种参数设置，属于试点级证据，不能替代完整排行榜或显著性定论。
- 尚未接入足式/人形机器人环境或世界模型策略，也未做优化对抗补丁/自适应迭代攻击搜索。
