# RL-ControlBench v1.11.0 Release Notes

发布日期：2026-12-22

v1.11.0 针对 v1.10.0 留下的“只有随机合成扰动自蒸馏、没有端到端梯度对抗训练”和“没有与训练匹配的 PGD 评估”两个缺口，新增：

1. **端到端 PGD 对抗式 LoRA 训练（v5）**：在 `rlcb train-vla-lora` 的训练循环里，对 clean 图像执行随机起点、全图 l_inf 约束的 sign-PGD（2 步、ε=8/255、步长 2/255），通过冻结 SmolVLA 的 `_get_action_chunk` 最大化相对 clean 参考动作块的动作 MSE，再把生成的对抗视图与 clean 视图、随机扰动视图一起训练 LoRA，同时保留 clean 预算惩罚 500 与梯度裁剪 1.0。
2. **全图 l_inf PGD 评估条件（`gradient_linf`）**：`VLACondition` 新增 `adaptive_patch_method: gradient_linf` 与 `adaptive_patch_linf`；评估时在 clean 初始帧上做随机起点 2 步全图 PGD，保存逐相机 int8 扰动（最大 8 个像素），在每个回合的每一帧上叠加，保持环境动力学不被静态整图覆盖。新配置 `configs/vla_lora_pgd_linf.yaml`（Goal 0/4/7 × 4 初始状态，n=12）。

结论先行：**v5 是诚实的阴性结果。** 在当前 LoRA 容量（rank 4、237,888 参数）、100 步训练预算和 clean 约束下，端到端 PGD 对抗训练没有带来稳定收益：

- **训练检查点**：base 在 clean 阈值内没有任何非零检查点（best_step=0，恒等适配）；Plus 选中 step 20，验证扰动动作 MSE 0.102224→0.101831（仅 −0.4%），clean 0.000268→0.000647。base 的验证指标保持不变（0.144442 / 5.9e-5）。
- **3 任务闭环（Goal 0/4/7，n=12/条件）**：v5 base 为恒等适配，与 baseline 相同；v5 Plus clean 12/12、blur_r8 10/12（+1）、delay_5 8/12（持平）、strong compound 5/12（−1）、sensor+language 0/12（持平）、自适应 24px 梯度补丁 7/12（baseline 10/12，−3）。6 组配对经组内 Holm 校正后均为 1.0，无显著结果。
- **全图 l_inf PGD 评估（n=12）**：baseline 与 LoRA 的结果为 base baseline 10/12；Plus baseline 9/12、v3 LoRA 9/12、v5 PGD-LoRA 9/12。Plus 上 v3/v5 相对 baseline 的配对差均为 0.0 pts，未校正置换 p=1.0。也就是说，v5 在自己的训练攻击类型上也没有超过 baseline；v3 在修正后的 8px 扰动下也与此前未修正的初步读数不同，最终以 9/12 的持平结果为准。

## 1. 实现细节

- `src/rl_controlbench/embodied/vla_lora_defense.py`：
  - 新增 `--adversarial-steps`、`--adversarial-epsilon`、`--adversarial-lr`、`--adversarial-weight`；
  - `_adversarial_images` 在 clean 图像上加入随机起点 l_inf 噪声后执行可微 sign-PGD（通过冻结策略反传到图像输入），避免“从 clean 出发 MSE 梯度为零”的退化；
  - `_pgd_ascent_step` 做梯度上升并投影回 `[base−ε, base+ε] ∩ [0,1]`；
  - 元数据记录 `adversarial_steps`、`adversarial_epsilon`、`adversarial_lr`、`adversarial_weight`。
- `src/rl_controlbench/embodied/vla_eval.py`：
  - `VLACondition` 支持 `adaptive_patch_method="gradient_linf"` 与 `adaptive_patch_linf`；
  - `_gradient_linf_attack` 以随机起点执行全图每相机 l_inf PGD，并输出逐相机 int8 `delta_b64`（最大 8 像素，ε=8/255 四舍五入到 8）；
  - `_apply_adaptive_patch` 支持 `delta_b64`：对每帧当前图像叠加 clip 后的扰动，保留观测动态；
  - `configs/vla_lora_pgd_linf.yaml` 提供匹配评估配置。
- 测试：新增 `test_lora_pgd_ascent_projection`，并扩展梯度补丁测试覆盖 `gradient_linf` 配置往返与逐相机 delta 应用；pytest 共 **103 项**。

## 2. 结果与解读

v5 没有产生显著收益，原因可以从结果直接看出：

- 端到端 PGD 训练把大量优化预算用于抵抗 2 步全图扰动（训练日志中 `adv` 项约 0.8–1.9，远高于 clean/随机扰动项），但 LoRA rank 4 与 clean 预算惩罚限制了可塑容量；base 在严格 clean 阈值下直接退回恒等适配，Plus 也仅取得很小验证改善。
- 标准扰动（blur/delay/strong compound）与 24px 梯度补丁并不是全图 l_inf PGD 的同分布测试，v5 在这些条件下反而出现退化（Plus strong −1、梯度补丁 −3）。
- 在匹配的 PGD-linf 评估下，v5 与 baseline 同为 9/12（Plus），没有显示净收益；修正后的评估（扰动幅值严格 8 像素）与 v3 也同为 9/12。

因此 v1.11.0 将“端到端 PGD 对抗式 LoRA 训练 + PGD-linf 评估”作为可复现的阴性基线保留，而不是宣称有效防御。它补上了此前的方法学缺口，也为更大容量 LoRA、更长训练、多步攻击或端到端对抗微调提供了明确的起点。

## 3. 仍未解决的局限

- v5 只做了 2 步 PGD / 100 步 LoRA / rank 4 / 3 任务 n=12 的小预算试点；base 选择恒等适配，Plus 也没有净收益。
- PGD-linf 评估采用“初始帧求一次扰动、后续帧叠加固定 delta”的灰盒协议，不做逐帧重优化的自适应白盒攻击；它是有限预算评估，不是认证鲁棒性。
- 仍只有 SmolVLA base/Plus，pi0（3B）未接入；全 10 任务主实验只覆盖 v3 的 seed 0，v5 尚未扩到 10 任务或多种子。
- 仍未做跨仿真器、真实机器人、外部真实用户/PR、PyPI 正式发布；完整 VLA 重依赖训练仍依赖 Linux + RTX 4090 与本地权重。

## 4. 工程与产物

- 版本更新为 **1.11.0**；pytest 增至 **103 项**；新增 `configs/vla_lora_pgd_linf.yaml`（不增加内置模板数，仍为 19）；
- 新增检查点 `models/vla_lora_smolvla_{base,plus}_v5.pt`；`docs/showcase/vla_lora_policy_defense/` 增加 v5 变体、PGD-linf 汇总/配对 CSV 与 `pgd_linf_report.html`；
- `scripts/build_showcase_lora_pgd.py` 可重建 PGD-linf 报告；`scripts/check_docs_numbers.py` 新增 v5 与 PGD-linf 断言；
- 更新 README / README_EN、技术报告、基线、VLA 指南、安全卡、路线图、可复现指南、配置参考、项目主页、展示页与排行榜。
