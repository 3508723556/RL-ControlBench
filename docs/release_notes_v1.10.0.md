# RL-ControlBench v1.10.0 Release Notes

发布日期：2026-12-22

v1.10.0 直接针对 v1.9.0 留下的四个核心局限推进：**样本只有 Goal 3 任务 n=12、只测单训练 seed、只有单视图自蒸馏、没有把连续/多种子证据补齐**。本轮做了三件事：

1. 把 clean 约束 LoRA v3 的闭环评测扩到 **LIBERO Goal 全部 10 个任务 × 4 个初始状态 = 40 个匹配聚类单元（n=40/条件）**，覆盖 6 个模型×条件配对家族中的 12 组，并同时报告单元级与 10 任务精确任务级符号翻转检验；
2. 用同一 v3 配方训练 **seed 1 / seed 2** 两个新 adapter（加上 seed 0 共 3 个训练 seed），在 3 任务 n=12 试点上量化训练 seed 方差；
3. 新增 **v4 多扰动最坏情况训练**：每步采样 2 个独立 corrupt 视图并取 max 动作块 MSE，再加 clean 预算惩罚与梯度裁剪，补充“不是多攻击训练”的缺口。

结论先行：**更严格的全 10 任务与 3 种子确认性评测给出了诚实的阴性/近零结果。** v3 的 12 组“模型 × 条件”配对经单元级 Holm 与 10 任务任务级精确检验后均为 **0/12 显著**；3 任务上看到的 +1 回合改善在 10 任务和 3 个 seed 上不能稳定复现。clean 约束仍然有效（v3 Plus 10 任务 clean 92.5%→92.5%，base 90.0%→87.5% 的 −1 回合不显著）。v4 双扰动最坏情况训练也没有带来稳定净收益（Plus blur 9→10、梯度 10→11；base 梯度 5→6、delay 8→7）。

## 1. 全 10 任务 Goal n=40 主实验

协议：LIBERO Goal 任务 0–9 × 4 初始状态（episode 0–3，seed=1000），统一 `action_steps=10`、`max_episode_steps=300`。clean / blur_r8 / action_delay_5 的 no-LoRA baseline 复用 v1.8 完整 10 任务协议 episodes 0–3；strong visual+action compound 与 sensor+language baseline 为本次新跑的 10 任务无 LoRA 对照；自适应 24px sign-PGD 梯度补丁在 10 任务上对 baseline 与 LoRA 各自重新优化。v3 adapter 仅在 Goal 1/2/3/5/6/8/9 上训练，因此任务 0/4/7 为严格留出，任务 1/2/3/5/6/8/9 为已见任务。

| 模型 | 条件 | baseline /40 | LoRA v3 /40 | 配对差（LoRA−baseline） | 单元 Holm | 任务级精确 p | 任务级 Holm |
|---|---|---:|---:|---:|---:|---:|---:|
| SmolVLA base | clean | 36 | 35 | −2.5 pts | 1.000 | 1.0000 | 1.000 |
| SmolVLA base | blur_r8 | 0 | 0 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA base | action_delay_5 | 20 | 18 | −5.0 pts | 1.000 | 0.5000 | 1.000 |
| SmolVLA base | strong compound | 1 | 1 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA base | sensor+language | 0 | 0 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA base | 自适应梯度补丁 | 11 | 15 | +10.0 pts | 1.000 | 0.4375 | 1.000 |
| SmolVLA-Plus | clean | 37 | 37 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA-Plus | blur_r8 | 16 | 16 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA-Plus | action_delay_5 | 14 | 15 | +2.5 pts | 1.000 | 1.0000 | 1.000 |
| SmolVLA-Plus | strong compound | 6 | 6 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA-Plus | sensor+language | 0 | 0 | 0.0 | 1.000 | 1.0000 | 1.000 |
| SmolVLA-Plus | 自适应梯度补丁 | 18 | 19 | +2.5 pts | 1.000 | 1.0000 | 1.000 |

要点：

- **单元级和任务级均 0/12 显著。** base 延迟 20→18/40 的单元置换 p=0.5017、任务级 p=0.5000（Holm 1.0）；base 自适应梯度补丁 11→15/40 的单元 p=0.3083、任务级 p=0.4375（Holm 1.0），且该增益主要来自已见任务（seen +17.9 pts，held-out −8.3 pts），不能外推到新任务。
- **留出 vs 已见拆分**：base clean 的 −1 回合全部出现在已见任务（seen −3.6 pts，held-out 0.0）；Plus delay +1 在 held-out 为 +8.3 pts（3 任务 n=12，仅方向性参考），seen 为 0。所有变化都远未达到多重比较校正后的显著标准。
- **连续遥测**：strong compound 与 sensor+language 的 baseline/LoRA 均有完整 n=40 动作遥测；动作变化 L2 基本持平（base strong 0.593→0.600、Plus 0.631→0.629）。策略 P95 在 LoRA 运行中约 172–195 ms，而同期 baseline 约 148–155 ms；LoRA 增加了低秩投影计算，但两次运行不在同一时间段、共享 4090，不能当作纯推理开销结论。
- clean/blur/delay 的 baseline 来自 v1.8 旧协议，未记录动作遥测，因此报告中这几项遥测显示为“—”，不做补零或推断。

## 2. 多种子敏感性（3 任务 n=12/条件）

v3 配方（留出任务 1/2/3/5/6/8/9、clean 预算惩罚 500、梯度裁剪 1.0）训练 seed 0/1/2，在原 Goal 0/4/7 试点上各条件 n=12：

| 模型 | 条件 | 各 seed 成功数 | 3 seed 均值（/12） | LoRA−baseline 均值±标准差 |
|---|---|---|---|---:|
| base | clean | s0 12, s1 11, s2 12 | 11.67 | −0.028±0.048 |
| base | delay_5 | s0 8, s1 7, s2 6 | 7.00 | −0.083±0.083 |
| base | strong compound | 1, 1, 1 | 1.00 | 0.000±0.000 |
| Plus | clean | 12, 12, 12 | 12.00 | 0.000±0.000 |
| Plus | blur_r8 | s0 10, s1 9, s2 9 | 9.33 | +0.028±0.048 |
| Plus | delay_5 | s0 9, s1 8, s2 8 | 8.33 | +0.028±0.048 |
| Plus | strong compound | s0 6, s1 5, s2 5 | 5.33 | −0.056±0.048 |

seed 0 是 3 任务上表现最好的 adapter；seed 1/2 的 Plus blur/delay 回落到与 baseline 相同，strong compound 平均低于 baseline。base 的 clean 在 seed 1 掉 1 回合、delay 从 baseline 8/12 平均降到 7/12。**3 任务上 +1 回合的“改善”落在训练 seed 方差范围内，不是稳健收益。** seed 1/2 只做了 3 任务 n=12 敏感性评测，全 10 任务主结论仍来自 seed 0。

## 3. v4：双扰动最坏情况训练消融

实现：`rlcb train-vla-lora` 新增 `--corrupt-views`（默认 1）与 `--corruption-aggregation {mean,max}`（默认 mean）。v4 设置 `--corrupt-views 2 --corruption-aggregation max`，其余配方与 v3 相同（rank 4、100 步、clean 惩罚 500、梯度裁剪 1.0）。

| 模型 | best step | 验证扰动 MSE | 验证 clean MSE | 3 任务成功数变化（相对 baseline /12） |
|---|---:|---:|---:|---|
| base v4 | 80 | 0.144442 → 0.136888（−5.2%） | 0.000059 → 0.000204 | clean 12→12、blur 0→0、delay 8→7、strong 1→1、sensor 0→0、梯度 5→6 |
| Plus v4 | 90 | 0.102224 → 0.098027（−4.1%） | 0.000268 → 0.000924 | clean 12→12、blur 9→10、delay 8→8、strong 6→6、sensor 0→0、梯度 10→11 |

v4 在局部验证 MSE 上比 v3 略好，但 3 任务闭环仍只有 +1 回合量级（Plus blur/梯度各 +1，base 梯度 +1），且 base delay 退化 1 回合；12 组配对 Holm 后全部不显著。两扰动 max 训练没有解决“局部动作 MSE 少量下降无法转化为任务成功率提升”的核心问题。

## 4. 仍未解决的局限

- 主评测仅 SmolVLA base/Plus；pi0（3B）未接入 LoRA 或梯度反传。
- 全 10 任务中只有 3 个任务（0/4/7）严格留出，其余 7 个训练任务为已见；仍不是完整的 leave-task-out 泛化证明。
- 全 10 任务主实验只用了 seed 0；3 seed 复核仅覆盖 3 任务 n=12。
- v4 的多视图 max 仍是随机合成扰动最坏情况，不是端到端 PGD 对抗微调、多攻击联合优化或防御感知训练；没有认证鲁棒性。
- 仍未做跨仿真器、真实机器人、外部真实用户/PR、PyPI 正式发布；完整 VLA 重依赖训练仍依赖 Linux + RTX 4090 与本地权重。

## 5. 工程、测试与产物

- 版本更新为 **1.10.0**；pytest 增至 **102 项**（新增多视图 corrupt 聚合单测）；CLI 新增 `--corrupt-views` / `--corruption-aggregation`；
- 新配置 `configs/vla_lora_baseline_extra.yaml`（全 10 任务 strong compound 与 sensor+language 的无 LoRA baseline）；
- 新检查点 `models/vla_lora_smolvla_{base,plus}_v3_seed{1,2}.pt` 与 `models/vla_lora_smolvla_{base,plus}_v4.pt`；
- 新展示目录 `docs/showcase/vla_lora_tasks10/`：完整 10 任务配对 CSV、逐任务 CSV、留出/已见拆分、运行遥测、多种子 CSV、2 张对比图与 HTML 报告；v1.9 的 `docs/showcase/vla_lora_policy_defense/` 增加 v4 消融并更新解读；
- 更新排行榜、README / README_EN、技术报告、基线汇总、安全卡、路线图、可复现指南、VLA 指南、配置参考与项目主页；`scripts/check_docs_numbers.py` 增加全 10 任务 LoRA 与多种子断言。
