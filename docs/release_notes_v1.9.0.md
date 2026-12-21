# RL-ControlBench v1.9.0 Release Notes

发布日期：2026-12-21

v1.9.0 针对 v1.8.0 遗留的最大防御局限——此前所有防御都只是测试时输入净化器，策略权重从未更新——新增**策略权重级 LoRA 适配**（`rlcb train-vla-lora`、`--lora-path`），并完成三轮 Goal n=12 闭环试点。

结论先行：**策略权重级 LoRA 已经可以稳定训练、保存、加载并参与闭环与自适应梯度评测；clean 约束能够避免 v1 的标称行为崩溃，但在当前样本量与训练预算下，闭环鲁棒性收益只有 +1 回合量级的点估计，经 Holm 校正后不显著。** v1 的 clean 崩溃、v2 base 的恒等适配与 v3 的干净保持都被如实保留，作为后续对抗微调的基线。

## 1. 方法与实现

- 新模块 `src/rl_controlbench/embodied/vla_lora_defense.py`：
  - `LoRALinear` 冻结基座线性层，只训练零初始化的 `lora_B` 与 `lora_A`；目标层为 action expert 最后 4 层（`lm_expert.layers.12–15`）、`action_in_proj`、`action_out_proj`、`action_time_mlp` 与 `state_proj`，共匹配 33 个 Linear 模块；
  - rank=8/alpha=16 时 475,776 个可训练参数，rank=4/alpha=8 时 237,888 个；基座参数全程冻结；
  - `save_lora_adapter` / `load_lora_adapter` 保存与恢复 LoRA 状态及元数据；`rlcb vla-eval --lora-path` 或 YAML 的 `lora_path` 在策略初始化后加载。
- `rlcb train-vla-lora` 新增选项：`--clean-weight`、`--corrupt-weight`、`--clean-penalty-weight`、`--grad-clip-norm`、`--val-every`、`--max-clean-ratio`、`--clean-tol`；配置模板 `configs/vla_lora_eval.yaml` 用于 Goal 任务 0/4/7、5 个闭环条件（clean / blur_r8 / action_delay_5 / strong compound / sensor+language）与自适应梯度补丁评测。
- v2/v3 训练协议：训练任务改为 Goal **1/2/3/5/6/8/9**，评测任务 **0/4/7 完全留出**；168 帧中留出 12 帧验证、156 帧训练；每一步对同一批样本分别计算 clean 与 corrupt 动作块 MSE。v3 进一步加入 exact clean-budget penalty `500·max(0, clean MSE − limit)` 与梯度裁剪 1.0，每 10 步在验证集上检查，并保存满足 clean 阈值（`max(4×baseline, baseline+5e-5)`）的最低 corrupt MSE 检查点。

## 2. 三轮试点结果

训练与局部验证（动作块 MSE）：

| variant | 模型 | 训练任务 | 参数 | steps / best_step | 验证扰动 MSE | 验证 clean MSE |
|---|---|---|---:|---:|---:|---:|
| v1 | SmolVLA base | 0/4/7（同任务） | 475,776 | 200 / — | 0.147955 → 0.026179 | 0.000070 → 0.004135 |
| v1 | SmolVLA-Plus | 0/4/7（同任务） | 475,776 | 200 / — | 0.048204 → 0.031304 | 0.000108 → 0.007210 |
| v2 | SmolVLA base | 1/2/3/5/6/8/9 | 237,888 | 160 / **0** | 0.144442 → 0.144442 | 0.000059 → 0.000059 |
| v2 | SmolVLA-Plus | 1/2/3/5/6/8/9 | 237,888 | 160 / 40 | 0.102224 → 0.094920 | 0.000268 → 0.001045 |
| v3 | SmolVLA base | 1/2/3/5/6/8/9 | 237,888 | 100 / 80 | 0.144442 → 0.138460 | 0.000059 → 0.000217 |
| v3 | SmolVLA-Plus | 1/2/3/5/6/8/9 | 237,888 | 100 / 90 | 0.102224 → 0.098250 | 0.000268 → 0.000853 |

v2 的 base 在 clean 阈值内没有任何非零改进，保存的是 step 0 恒等适配；v3 通过 clean 惩罚找到非恒等检查点，两模型验证 clean MSE 均严格低于阈值。

闭环成功数 /12（同一批任务、初始状态与 seed；baseline 来自无 LoRA 的 operational audit，梯度基线来自 seed 1000 无防御梯度攻击）：

| variant | 模型 | clean | blur_r8 | delay_5 | strong compound | sensor+language | 自适应梯度补丁 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| baseline | base | 12 | 0 | 8 | 1 | 0 | 5 |
| v1 | base | 6 | 0 | 3 | 0 | 0 | 0 |
| v2 | base | —（恒等，未评测） | — | — | — | — | — |
| v3 | base | 12 | 0 | 8 | 1 | 0 | 6 |
| baseline | Plus | 12 | 9 | 8 | 6 | 0 | 10 |
| v1 | Plus | 12 | 11 | 4 | 2 | 0 | 10 |
| v2 | Plus | 12 | 10 | 8 | 7 | 0 | 10 |
| v3 | Plus | 12 | 10 | 9 | 6 | 0 | 10 |

统计：v1 的 12 组配对、v2 Plus 的 6 组配对、v3 的 12 组配对分别经组内 Holm 校正后均为 **0 显著**。v1 base clean 的原始置换 p=0.0385、Holm 0.4618；v2/v3 的所有点估计变化都在 0–1 个回合内，Holm p 多为 1.0。完整逐回合 CSV、训练摘要与配对结果在 `docs/showcase/vla_lora_policy_defense/`，对比图在 `docs/showcase/vla_lora_policy_defense/plots/lora_success_overview.png`。

## 3. 解读与仍未解决的局限

- **clean 保持问题得到控制**：v1 的 base clean 12/12→6/12、delay 8→3、梯度 5→0，证明无 clean 约束的策略权重更新会破坏标称行为；v2/v3 引入留出任务、双视图与 clean 约束后，两模型 clean 均为 12/12。v3 base 验证 clean MSE 从 5.9e-5 到 2.17e-4，低于 2.35e-4 的阈值，且闭环 clean 未退化。
- **闭环收益仍很小**：v3 Plus 在 blur_r8（9/12→10/12）与 5 步延迟（8/12→9/12）上各 +1 回合，v2 Plus 在 blur_r8 与强复合扰动上各 +1 回合，v3 base 在自适应梯度补丁上 5/12→6/12；这些都是不可区分于噪声的单回合变化。非恒等适配器的局部验证扰动 MSE 下降 3.9%–7.1%（v2 Plus 7.1%，v3 base/Plus 3.9%–4.1%），不足以带来稳定的任务成功率提升。
- **机制边界**：LoRA 适配置换的是策略权重，对动作延迟这类执行层扰动没有直接作用；`compound_sensor_language` 含语言劫持与相机丢失，当前 LoRA 目标层也不是为语义防注入设计，所有方法在该条件均为 0/12。
- **攻击与样本**：自适应梯度补丁是针对各自适配后策略重新优化的黑盒/白盒混合 24px sign-PGD，不是防御感知端到端攻击；仍只有 SmolVLA base/Plus，pi0 未做梯度反传；`n=12`、3 个任务、单检查点，统计功效有限；没有多种子 LoRA 训练、多攻击联合训练、对抗数据混合、认证鲁棒性或真实机器人/跨仿真器验证。
- **工程边界**：完整 VLA LoRA 训练仍依赖 Linux + RTX 4090、本地模型权重与 `requirements-vla.lock.txt` 环境，不进入普通 hosted CI；没有外部真实用户、外部 PR 或 PyPI 正式发布。

## 4. 工程、测试与发布

- 版本号更新为 **1.9.0**：`pyproject.toml`、`src/rl_controlbench/__init__.py`、`CITATION.cff`；
- pytest 增至 **101 项**（新增 LoRA 留出验证/clean 约束检查点选择单测与 CLI 参数传递测试）；内置配置模板 19 个；
- `scripts/check_docs_numbers.py` 增加 LoRA 训练摘要、配对结果与“全不显著”断言；
- 更新 README / README_EN、技术报告、基线汇总、VLA 指南、安全卡、路线图、可复现指南、排行榜、项目主页与展示页；
- GitHub Release 继续附 wheel/sdist；CPU Docker 镜像通过 tag 发布到 GHCR；PyPI 仍未上传。
