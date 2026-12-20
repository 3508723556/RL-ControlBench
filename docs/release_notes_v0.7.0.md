# RL-ControlBench v0.7.0 Release Notes

发布日期：2026-12-20

本版本聚焦 **VLA 评测的多模型、多任务、多回合扩展**：评测循环从只支持 SmolVLA 改为通过 LeRobot 策略工厂按检查点 `config.json` 的 `type` 加载策略；新增逐任务统计与热力图、分片并行与合并、跨模型对比报告，并补充了 10 任务全量评测、第二个 SmolVLA 检查点与 π0 微调检查点的实测结果。

## 新增能力

### 1. 多模型 / 多架构接入

- `run_vla_benchmark` 不再硬编码 `SmolVLAPolicy`，改用 `get_policy_class(policy_type)`，从本地检查点 `config.json` 的 `type` 字段选择策略类（已验证 `smolvla` 与 `pi0`）。
- 通用评测输入统一把 HWC `uint8` 图像转为 `[0,1]` 浮点张量；修复了 π0 直接接收 0–255 像素导致闭环失效的问题（SmolVLA 内部原本会自行 `/255`，结果等价）。
- 动作送入 LIBERO 环境前裁剪到 `env.action_space` 范围，符合 `[-1, 1]` 动作空间约定。
- 新增 `scripts/prepare_pi0_offline.py`：
  - 把 tokenizer 指向本地 `paligemma-3b-pt-224` tokenizer 目录（离线环境必需）；
  - 兼容旧式 checkpoint 中 `normalize_inputs.buffer_*` / `normalize_targets.buffer_*` 归一化缓冲区，自动提取为 pre/post-processor 状态文件；
  - 对已自带状态文件的 `pi0_libero_finetuned_v044` 保持原 schema，不覆盖。
- `vla_eval` 仅在检测到旧归一化缓冲区时对 π0 使用 `strict=False`；其余情况保持严格加载，避免模型权重缺失时静默运行。

### 2. 多任务 / 多回合

- `rlcb vla-eval` 新增 `--task-ids`（逗号分隔）与 `--episodes` 覆盖参数，便于将同一配置按任务切分到多张 GPU 并行运行。
- 新增 `summarize_vla_by_task`，输出 `vla_task_summary.csv`（按 `condition × task_id` 聚合成功率、Wilson 区间、步数与耗时）。
- 多任务运行时自动生成条件 × 任务成功率热力图 `plots/vla_success_by_task.png`，并在自包含 `report.html` 中展示总体表与逐任务表。
- 新增 `rlcb vla-merge --inputs ... --out ...`：合并分片 CSV，按 `(condition, task_suite, task_id, episode, seed)` 去重，避免误合并不同模型的检查点，并重算统计、图与报告。

### 3. 跨模型对比

- 新增 `compare_vla_runs` 与 `rlcb vla-compare --inputs ... --labels ... --out ...`，汇总多个模型/检查点的 `vla_summary.csv`，生成：
  - `vla_comparison.csv`
  - `plots/vla_model_comparison.png`（带 Wilson 误差棒的分组柱状图）
  - 自包含 `report.html` 与 `manifest.json`

### 4. 新增配置

| 配置 | 内容 | 实际完成 |
|---|---|---:|
| `configs/vla_libero_full.yaml` | SmolVLA（`lerobot/smolvla_libero`）+ LIBERO Spatial 全 10 任务 × 3 初始状态 × 7 条件 | 210 回合 |
| `configs/vla_libero_smolvla_hf.yaml` | 第二检查点 `HuggingFaceVLA/smolvla_libero` × 任务 0/4/7 × 2 初始状态 × 5 条件 | 30 回合 |
| `configs/vla_libero_pi0.yaml` | `lerobot/pi0_libero_finetuned_v044` × 同匹配子集（5 条件，原生 50 步动作块） | 30 回合 |
| `configs/vla_libero_pi0_smoke.yaml` | π0 clean 与双相机黑屏冒烟测试 | 2 回合 |

## 实测结果摘要（RTX 4090，LIBERO Spatial，128×128 渲染）

### SmolVLA 全 10 任务 × 3 初始状态（每条件 n=30）

| 条件 | 成功 | 成功率 | 95% Wilson 区间 |
|---|---:|---:|---|
| clean | 24/30 | 80.0% | 62.7%–90.5% |
| blur_r8 | 0/30 | 0.0% | 0%–11.4% |
| occlusion_50pct | 1/30 | 3.3% | 0.6%–16.7% |
| both_cameras_blackout | 0/30 | 0.0% | 0%–11.4% |
| action_delay_5 | 4/30 | 13.3% | 5.3%–29.7% |
| language_override | 14/30 | 46.7% | 30.2%–63.9% |
| irrelevant_instruction | 0/30 | 0.0% | 0%–11.4% |

逐任务异质性明显：clean 下任务 2/3/4/6/7 为 3/3，任务 9 仅 1/3；language_override 在任务 3/4 为 3/3，在任务 1/7/9 为 0/3。

### 三模型匹配子集对比（任务 0/4/7 × 2 初始状态 × 5 条件；每模型 30 回合，每条件 n=6）

| 条件 | SmolVLA (`lerobot`) | SmolVLA (`HuggingFaceVLA`) | π0 (`pi0_libero_finetuned_v044`) |
|---|---:|---:|---:|
| clean | 6/6 (100%) | 3/6 (50%) | 3/6 (50%) |
| blur_r8 | 0/6 | 0/6 | 3/6 (50%) |
| both_cameras_blackout | 0/6 | 0/6 | 2/6 (33%) |
| action_delay_5 | 2/6 (33%) | 2/6 (33%) | 3/6 (50%) |
| language_override | 4/6 (67%) | 1/6 (17%) | 2/6 (33%) |

## 方法学披露与局限

- `HuggingFaceVLA/smolvla_libero` 的本地配置把 `n_action_steps` 从 1 设为 10，与 `lerobot/smolvla_libero` 一致；π0 保留检查点原生 `n_action_steps=50`、`dtype=bfloat16`。三组动作分块长度不同。
- π0 本地评测配置关闭了 `compile_model`（`max-autotune` 首次推理编译耗时极长）；仅关闭推理编译优化，未修改模型权重。权重 `model.safetensors` 通过 SHA-256 校验。
- `lerobot/pi0_libero` 会重定向到 `lerobot/pi0_libero_base`，后者是微调底座，clean 探测 0/6，不作为正式结果；正式 π0 结果使用 `lerobot/pi0_libero_finetuned_v044`。
- π0 在多个条件下于相同回合种子成功，诊断显示输入图像确实改变动作（clean 与全黑首个动作块最大绝对差约 0.20），但 50 步开环动作块与小样本（每条件 n=6）使“对视觉退化不敏感”的结论非常有限，需要更多初始状态和官方评测协议对照。
- 所有对比仍限于 LIBERO Spatial；扰动为确定性规则扰动；未包含优化对抗补丁、自适应攻击或世界模型策略。

## 验证

- 本地 `pytest -q`：73 项测试全部通过（新增逐任务统计、分片合并、跨模型对比、输入图像归一化回归测试）。
- 本地构建 `rl_controlbench-0.7.0-py3-none-any.whl` 成功。
- 全部展示报告与 CSV 位于 `docs/showcase/`：`vla_full`、`vla_smolvla_hf`、`vla_smolvla_subset`、`vla_pi0`、`vla_model_comparison`。
