# RL-ControlBench v0.8.0 Release Notes

发布日期：2026-12-21

本版本把 VLA 鲁棒性评测从单一 `libero_spatial` 套件扩展到 **LIBERO Spatial / Object / Goal / Long-10 四个套件**，新增统一的 **鲁棒性评分卡**，并接入在 LIBERO-Plus 上微调的 **SmolVLA-Plus** 检查点。核心改动是让多模型、多任务评测不仅比较各条件成功率，还能汇总为标称成功、平均扰动成功、最差扰动条件、性能下降与保持率等可审计指标。

## 新增能力

### 1. 鲁棒性评分卡

- 新增 `src/rl_controlbench/embodied/vla_scorecard.py`：从每个 run 的 `vla_episodes.csv` 计算 `(model, task_suite)` 级别的评分卡。
- 新增 CLI：`rlcb vla-scorecard --inputs ... [--labels ...] --out ... [--clean-condition clean] [--overwrite]`。
- 输出 `vla_scorecard.csv`、`plots/vla_scorecard.png`、自包含 `report.html`、`manifest.json`。
- 指标定义：
  - `nominal_success`：`clean` 条件成功率（保留 `nominal_n` 与 Wilson 95% 区间）；
  - `mean_perturbed_success`：所有非 clean 条件成功率的等权平均；
  - `worst_condition` / `worst_condition_success`：最差非 clean 条件及其成功率；
  - `performance_drop = nominal_success - mean_perturbed_success`；
  - `robustness_retention = mean_perturbed_success / nominal_success`（`nominal_success=0` 时为 `n/a`）；
  - `worst_task_id` / `worst_task_nominal_success`：clean 条件下最差任务及成功率；
  - `max_episode_steps`：该套件使用的最大回合步数。

### 2. 跨 LIBERO 套件评测

- `rlcb vla-eval` 新增配置覆盖参数：`--task-suite`、`--max-steps`、`--name`、`--model-path`，可用同一配置评测 `libero_spatial`、`libero_object`、`libero_goal`、`libero_10`。
- 新增通用相机键重映射：读取策略的视觉特征键，通过 LeRobot preprocessor 的 `rename_observations_processor` 自动把 LIBERO 规范键 `observation.images.image/image2` 映射到检查点期望的 `camera1/camera2` 等键；已在 SmolVLA-Plus 上验证。
- 新增 `scripts/prepare_smolvla_offline.py`：把 SmolVLA 检查点的 `vlm_model_name` 与 tokenizer 指向本地 SmolVLM2 目录（离线环境必需，不修改权重）。
- 新增配置：
  - `configs/vla_libero_plus.yaml`：`lerobot/smolvla_libero_plus`（LIBERO-Plus 微调，原生 `n_action_steps=50`）；
  - `configs/vla_crosssuite_smolvla.yaml`：`lerobot/smolvla_libero`（base，`n_action_steps=10`）。

### 3. 跨套件实测与展示

统一协议：每个套件取任务 0/4/7 × 2 个初始状态（`episode=0/1`）× 5 个条件（`clean`、`blur_r8`、`both_cameras_blackout`、`action_delay_5`、`language_override`）= 30 回合/模型/套件（每条件 n=6）；最大步数 Spatial/Object 280、Goal 300、Long-10 520。模型为 SmolVLA base、SmolVLA-Plus、pi0 微调（`lerobot/pi0_libero_finetuned_v044`）。

评分卡摘要：

| 模型 | 套件 | clean | 平均扰动 | 最差扰动条件 | 性能下降 | 保持率 |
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

关键观察（每条件仅 n=6，仅作假设生成）：

- SmolVLA-Plus 在 Goal 套件上相对 base 有明显提升：`blur_r8` 从 0/6 到 5/6，`action_delay_5` 从 4/6 到 6/6；但在 Spatial/Object 上并非全面更优（例如 Object clean 4/6 对 6/6），说明扰动微调收益依套件/条件而异。
- Long-10 对三个模型都最难：clean 下 SmolVLA base 4/6、Plus 5/6、π0 1/6，扰动后平均成功率均降到 4.2%–8.3%。
- π0 与 SmolVLA 的行为差异明显：Spatial clean 仅 3/6、Long-10 仅 1/6，但在 Object/Goal 的平均扰动成功率为 70.8%/75.0%，且 Object 出现负的性能下降（-4.2 pts）。这与小样本、50 步开环动作块和任务选择有关，不能解释为扰动普遍有益。

展示产物位于 `docs/showcase/vla_crosssuite/`：

- `scorecard/`：总评分卡报告、CSV、PNG、manifest；
- `comparisons/{spatial,object,goal,libero10}/`：逐套件跨模型对比报告（Spatial 含 4 个模型，其余 3 个）；
- `experiments/`：12 个基础运行的逐回合 CSV、逐任务 CSV、自包含 HTML 与图。

## 方法学披露与局限

- 本版本跨套件评测每个套件只取任务 0/4/7、2 个初始状态（每条件 n=6），不是各套件全 10 任务排行榜；不可直接与 SmolVLA-Plus 官方 `eval_info.json` 的 10 任务 × 10 回合协议比较。
- 动作分块不同：SmolVLA base 与 HuggingFace SmolVLA 为 `n_action_steps=10`；SmolVLA-Plus 原生为 50；π0 微调检查点为 50。跨模型差异混合了架构、训练数据、动作分块与本地评测配置的影响。
- SmolVLA-Plus 使用 `camera1/camera2` 输入键；本地离线准备只修改 VLM/tokenizer 路径，评测循环通过 preprocessor 重映射相机键，未修改模型权重。
- 评分卡为描述性汇总：不替代逐条件 Wilson 区间或显著性检验；`robustness_retention` 在标称成功率为 0 时无定义。
- 扰动仍为确定性图像/语言/动作规则扰动，尚未包含优化对抗补丁、自适应攻击、复合多扰动或世界模型策略。

## 验证

- 本地 `pytest -q`：74 项测试全部通过（新增评分卡指标/报告测试与相机键重映射测试）。
- 本地构建 `rl_controlbench-0.8.0-py3-none-any.whl` 成功；本地/服务器 editable 安装与 `rlcb --version` 验证通过。
