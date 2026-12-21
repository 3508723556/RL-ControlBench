# Contributing to RL-ControlBench

感谢关注！本项目欢迎环境、控制器、鲁棒性算子、指标、绘图与文档方面的贡献。

## 开发环境

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python scripts/check_docs.py
python scripts/check_docs_numbers.py
```

环境锁与完整 VLA 重建流程见 [docs/reproducibility.md](docs/reproducibility.md)。修改 `docs/showcase/` 聚合 CSV 后请运行 `python scripts/build_leaderboard.py` 与 `python scripts/analyze_vla_hierarchy.py`，确保排行榜和任务层级分析同步。安全相关问题请先阅读 [SECURITY.md](SECURITY.md)。

可选扩展的验证：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[rl,mujoco,web,dev]"
pytest -q
```

VLA 相关测试不依赖 LeRobot，使用 mock/纯 NumPy 即可运行；真实 SmolVLA+LIBERO 评测需要 Linux GPU 与 `pip install -e ".[vla]"`，见 [docs/vla_guide.md](docs/vla_guide.md)。

## 贡献流程

1. 先开 issue 描述问题、复现步骤或设计建议。
2. Fork 后基于 `main` 创建分支，保持提交聚焦。
3. 为新功能或缺陷补充测试；运行 `pytest -q`。
4. 提交 PR 时说明动机、实现要点、测试结果与兼容性影响。
5. 使用 AI 辅助编写代码时，请在 PR 中如实披露，并由作者本人理解、审核和验证全部改动。

## 代码约定

- Python 3.10+，核心模块避免引入重依赖；可选依赖在函数内部延迟导入。
- 公共函数写类型标注与简短 docstring；指标与扰动行为变更必须同步更新 `docs/metrics.md` / `docs/config_reference.md`。
- 保持实验确定性：新增随机过程需从回合种子派生，并尽量保持策略间公共随机数。
- 不提交本地 `runs/` 结果或大模型文件；示例结果应能由配置文件复现。

## 新增环境或控制器

参考 [docs/architecture.md](docs/architecture.md)。新增环境后请在 `tests/test_envs.py` 和 `tests/test_controllers.py` 补充闭环与接口测试。
