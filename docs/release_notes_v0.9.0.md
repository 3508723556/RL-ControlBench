# RL-ControlBench v0.9.0 Release Notes

发布日期：2026-12-21

本版本为多模型、跨套件 VLA 评测补充 **配对统计检验**，把此前只有点估计和 Wilson 区间的结果升级为可审计的匹配种子统计比较；同时整理可复现基线文档并新增公开项目主页。

## 新增能力

### 1. 匹配种子配对统计检验（`rlcb vla-paired`）

- 新增 `src/rl_controlbench/embodied/vla_stats.py`：
  - 要求两个 run 的 `(task_suite, task_id, episode, seed, condition)` 键集合完全一致，缺失、重复或不匹配直接报错；
  - 配对差定义为 `model A − model B`（正值表示 A 更好）；
  - 以 `(task_suite, task_id, episode, seed)` 为聚类单元，做 2000 次 percentile cluster bootstrap 得到配对差的 95% CI；
  - 同聚类层级做双侧符号翻转置换检验，给出探索性 p 值，避免把同一初始状态下的多个条件当作独立样本；
  - 同时输出不一致对计数：仅 A 成功 / 仅 B 成功 / 两者都成功 / 两者都失败。
- 新增 CLI：`rlcb vla-paired --inputs RUN_A RUN_B [--labels A B] --out DIR [--resamples 2000] [--seed 0] [--overwrite]`。
- 输出 `vla_paired.csv`、`vla_paired_by_condition.csv`、`plots/vla_paired_forest.png`、自包含 `report.html` 与 `manifest.json`。

### 2. 13 组配对对比实测

基于 v0.8.0 已有的 4 套件 × 3 模型匹配数据（另加 Spatial 的两个 HuggingFace SmolVLA 对比），生成了 13 组配对报告；每套件 30 个匹配回合、6 个聚类单元（3 任务 × 2 初始状态 × 5 条件）：

| 套件 | 对比 | A 成功 | B 成功 | 配对差 | 95% CI | 置换 p |
|---|---|---:|---:|---:|---|---:|
| Goal | SmolVLA base vs Plus | 36.7% | 56.7% | -20.0 pts | [-20.0, -20.0] | 0.034 |
| Goal | SmolVLA base vs pi0 | 36.7% | 80.0% | -43.3 pts | [-53.3, -33.3] | 0.034 |
| Goal | SmolVLA Plus vs pi0 | 56.7% | 80.0% | -23.3 pts | [-33.3, -13.3] | 0.050 |
| Object | SmolVLA Plus vs pi0 | 23.3% | 70.0% | -46.7 pts | [-63.3, -30.0] | 0.034 |
| Spatial | SmolVLA base vs HuggingFace SmolVLA | 40.0% | 20.0% | +20.0 pts | [+6.7, +33.3] | 0.117 |
| Spatial | SmolVLA base vs Plus | 40.0% | 33.3% | +6.7 pts | [-6.7, +23.3] | 0.741 |
| Long-10 | SmolVLA base vs Plus | 16.7% | 23.3% | -6.7 pts | [-13.3, 0.0] | 0.491 |

解读提醒：

- 每套件只有 6 个聚类单元，聚类层级双侧符号翻转检验的最小可达 p 值约为 `2 / 2^6 = 0.031`；零宽度 CI（如 `[-20.0, -20.0]`）表示每个聚类内差值完全一致，不代表总体不确定性为零。
- 上述 p 值**未做多重比较校正**；13 组比较若使用 Bonferroni/Holm 校正，全部不再显著，因此 Goal/Object 上的 p≈0.03–0.05 只能视作小样本探索性信号。
- 配对检验混合了动作分块长度、训练数据与模型规模差异，不能单独归因于某一因素。

### 3. 文档与项目主页

- 新增 `docs/benchmark_baseline.md`：汇总低维控制、MuJoCo 世界模型、VLA 全量 Spatial、跨套件评分卡与配对统计的可复现基线、命令和限制。
- 新增 `docs/index.html`：无外部依赖的项目主页，汇总评测矩阵、实测亮点、报告链接与快速开始，可直接作为 GitHub Pages 首页。
- 在线主页（GitHub Pages，已启用并验证）：https://3508723556.github.io/RL-ControlBench/ ；主页与主要报告/图片均返回 HTTP 200。
- `docs/showcase/vla_paired_stats/` 包含总览报告、总览图、summary.csv 以及 13 组逐对报告。
- 全仓继续避免提交本地绝对路径与敏感配置；展示页中的模型路径统一为 `~/...` 或相对路径。

## 验证

- 本地 `pytest -q`：76 项测试全部通过（新增配对数据匹配校验、聚类 bootstrap/置换 p 值边界与报告输出测试）。
- 本地与服务器 editable 安装、`rlcb --version`、wheel 构建验证通过；GitHub Actions CI 通过。
- 展示链接、图片与 JSON 经自动检查全部可解析；未发现本地绝对路径或凭证泄漏。
