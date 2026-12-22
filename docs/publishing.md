# 打包与发布说明（PyPI / GitHub Release）

## 当前状态（v1.11.0）

- 已完成：`pyproject.toml` 元数据（含 Homepage / Repository / Issues / Changelog / Documentation / Releases 链接）、可编辑安装、wheel 与 sdist 构建；v1.11.0 的 wheel 与 sdist 作为 GitHub Release 附件提供（v1.6.0 及更早版本的附件保留）；`requirements-core.lock.txt` / `requirements-vla.lock.txt` 提供精确环境快照。
- 已完成 CPU Docker 镜像构建与冒烟测试：根目录 `Dockerfile` 安装核心包与 `[web,interactive]`，`.github/workflows/docker.yml` 在 push/PR 构建并运行 `rlcb --version`、`init-config` 与 `validate`；版本 tag 发布到 `ghcr.io/3508723556/rl-controlbench:<tag>` 与 `:latest`。该镜像不包含 PyTorch/MuJoCo/VLA GPU 栈。
- **未上传 PyPI / TestPyPI**：上传需要维护者本人的 PyPI 账号 API token 或预先配置的 Trusted Publisher；本仓库不含、也不会猜测任何 PyPI 凭证。请在拥有维护者权限的机器上按下面步骤发布。

## 本地构建与检查

```bash
python -m pip install --upgrade build twine
python -m build
python -m twine check dist/*
```

产物应为：

- `dist/rl_controlbench-1.11.0-py3-none-any.whl`
- `dist/rl_controlbench-1.11.0.tar.gz`

在干净虚拟环境中验证 wheel：

```bash
python -m venv /tmp/rlcb-check
source /tmp/rlcb-check/bin/activate     # Windows: .venv\Scripts\activate
pip install dist/rl_controlbench-1.11.0-py3-none-any.whl
rlcb --version
rlcb list
```

注意：示例 YAML 配置（`configs/`）与完整展示报告（`docs/showcase/`）保留在源码仓库中，wheel 只包含 Python 包与 CLI；如需示例配置，请克隆仓库或从 GitHub Release 下载源码包。

## 从 GitHub Release 安装

```bash
pip install https://github.com/3508723556/RL-ControlBench/releases/download/v1.11.0/rl_controlbench-1.11.0-py3-none-any.whl
```

## 从 GHCR 拉取 CPU Docker 镜像

```bash
docker pull ghcr.io/3508723556/rl-controlbench:v1.11.0
docker run --rm ghcr.io/3508723556/rl-controlbench:v1.11.0 --version
docker run --rm --entrypoint sh ghcr.io/3508723556/rl-controlbench:v1.11.0 \
  -c "rlcb init-config --out /tmp/configs && rlcb validate --config /tmp/configs/demo.yaml"
```

镜像由 `.github/workflows/docker.yml` 在版本 tag 上构建并推送；核心 CPU 镜像包含 `[web,interactive]` 依赖，不包含 PyTorch/MuJoCo/VLA GPU 栈。

## 发布到 TestPyPI（推荐先做）

1. 在 https://test.pypi.org/manage/account/token/ 创建 API token；仅在当前 shell 临时设置环境变量，不要写入仓库或 shell 历史：

```bash
export TWINE_USERNAME=__token__
export TWINE_PASSWORD='<你的 TestPyPI token>'
python -m twine upload --repository testpypi dist/*
```

2. 在隔离环境中验证：

```bash
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ rl-controlbench==1.11.0
rlcb --version
```

## 发布到 PyPI

确认 TestPyPI 安装无误后再执行：

```bash
export TWINE_USERNAME=__token__
export TWINE_PASSWORD='<你的 PyPI token>'
python -m twine upload dist/*
```

或使用 PyPI Trusted Publisher（推荐长期方案）：在 PyPI 项目设置中绑定本仓库的 GitHub Actions 工作流，然后由 tag 触发的 CI 任务使用 `pypa/gh-action-pypi-publish` 发布；这一步需要仓库管理员在 PyPI 端完成绑定后才能启用。

## 版本发布检查清单

- [ ] 更新 `pyproject.toml`、`src/rl_controlbench/__init__.py`、`CITATION.cff` 的版本号与日期。
- [ ] 更新 `CHANGELOG.md` 与 `docs/release_notes_vX.Y.Z.md`。
- [ ] `pytest -q` 全部通过，GitHub Actions CI 通过。
- [ ] `python -m build` 与 `python -m twine check dist/*` 通过。
- [ ] 在干净虚拟环境安装 wheel 并运行 `rlcb --version` / 快速演示。
- [ ] 创建 GitHub tag 与 Release，附上 wheel 与 sdist。
- [ ] 如条件允许，上传 TestPyPI 验证后再上传 PyPI，并在 README 添加 PyPI 徽章与安装命令。
