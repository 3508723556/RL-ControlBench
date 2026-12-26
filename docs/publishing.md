# 打包与发布说明（PyPI / GitHub Release）

## v1.14.0 发行文件

[GitHub Release](https://github.com/3508723556/RL-ControlBench/releases/tag/v1.14.0) 提供 wheel、源码包、中文试用包和校验清单。用 `python -m rl_controlbench boundary --seeds 100 --tune-budget 8 --tune-seeds 10 --min-success 0.9 --criterion wilson --out runs/limits` 验证安装后的独立运行，再对照[参考数据](showcase/boundary/boundaries.csv)。

## v1.12.0 历史发行文件

[PyPI v1.12.0](https://pypi.org/project/rl-controlbench/1.12.0/) 提供 wheel 和源码包。[GitHub Release](https://github.com/3508723556/RL-ControlBench/releases/tag/v1.12.0) 另附中文试用包和 `SHA256SUMS.txt`。两个平台上的 wheel 和源码包已分别核对 SHA-256，结果一致。可查看[本次发布记录](https://github.com/3508723556/RL-ControlBench/actions/runs/51905391867)。

在新的 Python 3.14 环境中从 PyPI 安装后，`pip check` 通过，`quickstart` 生成 40 回合和 8 行汇总，试用包的自定义策略示例生成 60 回合和 12 行汇总。复现步骤见[首次使用指南](quickstart.md)。

## 生成试用包

从当前源码根目录构建。试用包包含 Python 安装包、可离线查看的中文实验页、控制策略示例、CEM 权重和两批配对初态的参考数据。首次安装仍需获取核心依赖。生成过程只写入本地文件。

```bash
python -m pip wheel --no-deps . --wheel-dir runs/trial-build
python scripts/build_trial.py --wheel runs/trial-build/rl_controlbench-1.14.0-py3-none-any.whl --out runs/trial-build/rlcb-trial.zip
```

解压后打开 `START_HERE.html`。试用包生成器默认保护同名 ZIP，重建时请换一个文件名。分享前可使用干净环境按页面指引复现，确认输出包含 40、60、1,200 和 1,600 回合。公开版本与开发版命令有差异，发布前请核对版本号和变更记录。

## 本地构建与检查

```bash
python -m pip install --upgrade build twine
python -m build
python -m twine check dist/*
```

产物应为：

- `dist/rl_controlbench-1.14.0-py3-none-any.whl`
- `dist/rl_controlbench-1.14.0.tar.gz`

在干净虚拟环境中验证 wheel：

```bash
python -m venv /tmp/rlcb-check
source /tmp/rlcb-check/bin/activate     # Windows: .venv\Scripts\activate
pip install dist/rl_controlbench-1.14.0-py3-none-any.whl
rlcb --version
rlcb list
```

wheel 包含内置 YAML 模板、热力图模板及双积分器 CEM 权重。用 `rlcb init-config --out configs` 导出模板。研究用大模型与完整展示资料需另行获取。

## 从 GitHub Release 安装

```bash
pip install https://github.com/3508723556/RL-ControlBench/releases/download/v1.14.0/rl_controlbench-1.14.0-py3-none-any.whl
```

## 从 GHCR 拉取 CPU Docker 镜像

```bash
docker pull ghcr.io/3508723556/rl-controlbench:v1.14.0
docker run --rm ghcr.io/3508723556/rl-controlbench:v1.14.0 --version
docker run --rm --entrypoint sh ghcr.io/3508723556/rl-controlbench:v1.14.0 \
  -c "rlcb init-config --out /tmp/configs && rlcb validate --config /tmp/configs/demo.yaml"
```

镜像由 `.github/workflows/docker.yml` 在版本 tag 上构建并推送；核心 CPU 镜像包含 `[web,interactive]` 依赖，不包含 PyTorch/MuJoCo/VLA GPU 栈。

## 通过 GitHub Actions 发布到 PyPI

首次发布前，使用项目所有者的 PyPI 账号在[可信发布设置](https://pypi.org/manage/account/publishing/)添加 GitHub 发布者。项目已存在时，从该项目的 Publishing 设置添加。请参照 [PyPI 官方指南](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)。

| 字段 | 值 |
|---|---|
| PyPI Project Name | `rl-controlbench` |
| Owner | `3508723556` |
| Repository name | `RL-ControlBench` |
| Workflow name | `publish-pypi.yml` |
| Environment name | `pypi` |

先验证 CI 结果和 GitHub Release 中的 SHA256SUMS.txt。选择 [Publish verified release to PyPI](https://github.com/3508723556/RL-ControlBench/actions/workflows/publish-pypi.yml)，手动运行并选择已发布的版本标签（例如 `v1.14.0`）。普通推送与标签创建均不会触发 PyPI 上传。工作流校验 wheel 和源码包后，将原文件交给受限的发布任务。无需在仓库中保存长期令牌。

发布后在新的虚拟环境中验证。

```bash
python -m pip install --index-url https://pypi.org/simple rl-controlbench==1.14.0
python -m rl_controlbench quickstart --out runs/index-check
```

## 版本发布检查清单

- [ ] 更新 `pyproject.toml`、`src/rl_controlbench/__init__.py`、`CITATION.cff` 的版本号与日期。
- [ ] 更新 `CHANGELOG.md` 与 `docs/release_notes_vX.Y.Z.md`。
- [ ] `pytest -q` 全部通过，GitHub Actions CI 通过。
- [ ] `python -m build` 与 `python -m twine check dist/*` 通过。
- [ ] 在干净虚拟环境安装 wheel 并运行 `rlcb --version` / 快速演示。
- [ ] 创建 GitHub tag 与 Release，附上 wheel 与 sdist。
- [ ] 手动运行 PyPI 发布工作流，核对两个发行文件的校验值。在新环境从正式索引安装并运行示例，检查 README 中的安装命令。
