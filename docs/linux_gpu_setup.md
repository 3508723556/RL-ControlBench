# Linux GPU 环境与协作流程

AStudio 只是 Windows 上的开发对话工具，**不是 RL-ControlBench 的运行依赖**。项目本身是标准 Python 包：源码、测试、配置和报告层都不使用 Windows 专属 API，CI 也配置了 `ubuntu-latest`。台式机或服务器装 Linux 后可以直接运行本项目；VLA、世界模型、LIBERO、ManiSkill、MuJoCo EGL 无头渲染反而在 Linux 上更顺。

## 推荐分工

| 机器 | 系统 | 角色 |
|---|---|---|
| 笔记本 RTX 3050 4GB | Windows + AStudio | 写代码、改文档、跑单元测试与轻量 CPU 评测；通过 Git 同步 |
| 台式机 RTX 3080 | Linux | MuJoCo/MetaWorld 调试、小型世界模型训练、SmolVLA/Octo 推理开发 |
| 服务器 RTX 4090 24GB | Linux | VLA 正式评测、OpenVLA-7B 推理/量化或小模型 LoRA、批量攻击与扰动实验 |

不需要、也没必要在 Linux 上安装 AStudio。代码在 Windows 的 AStudio 里写好后推到 GitHub，在 Linux 机器上 `git pull` 运行；或者用 VS Code Remote-SSH 从笔记本连到 Linux 机器。

## 首次安装（Linux GPU 机器）

```bash
# 1. 系统依赖（以 Ubuntu/Debian 为例）
sudo apt-get update
sudo apt-get install -y git python3 python3-venv python3-pip build-essential

# 2. 获取代码
git clone <你的仓库地址> RL-ControlBench
cd RL-ControlBench

# 3. 一键安装（默认使用 cu124 的 PyTorch 源；按显卡驱动选择对应源）
bash scripts/bootstrap_linux.sh
# 如果需要别的 CUDA wheel，例如 cu121：
# bash scripts/bootstrap_linux.sh --torch-index https://download.pytorch.org/whl/cu121

source .venv/bin/activate
export MUJOCO_GL=egl          # 无显示器/远程服务器上的 MuJoCo 渲染后端
pytest -q
rlcb demo --out runs/demo --seeds 5
```

如果机器驱动不支持 `cu124`，先在 [PyTorch 官网](https://pytorch.org/get-started/locally/) 确认匹配的 CUDA wheel 地址，再通过 `--torch-index` 传入脚本。

## 验证 GPU 是否可用

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

MuJoCo 无头渲染建议设置：

```bash
export MUJOCO_GL=egl
# 若 EGL 不可用（例如没有 GPU 的容器/远程桌面），改用：
# export MUJOCO_GL=osmesa
```

## 跨机器协作方式

1. **以 GitHub 仓库为中心**：Windows 端提交并推送；Linux 端 `git pull`，长实验结束后把关键结果放入 `docs/showcase/` 或导出报告再提交。
2. **不要把运行产物当源码提交**：`runs/`、`models/*.zip` 已在 `.gitignore` 中，避免仓库膨胀；确需分享的轻量演示报告复制到 `docs/showcase/`。
3. **大数据/权重放独立目录**：VLA 权重、LIBERO/MetaWorld 数据集、HuggingFace 缓存放在仓库之外（如 `/data/...`），通过环境变量或软链接引用。
4. **远程编辑**：在 Windows 笔记本用 VS Code Remote-SSH 连接 Linux 机器，或在 AStudio 中让它生成代码、再用 `git`/`scp` 同步。

## 下一步（待实验确认后执行）

- 在 4090 上验证 `torch.cuda.is_available()` 并跑一次 `pytest -q`、`rlcb demo`。
- 安装 VLA/仿真可选依赖（SmolVLA/Octo、LIBERO/ManiSkill/MetaWorld）时，保持与核心环境隔离，记录在独立 `environment-vla.yml` 或 `requirements-vla.txt` 中。
- 建立 GPU 任务脚本目录（如 `scripts/run_vla_eval.sh`），所有实验参数写入 YAML，保证换机器可复现。
