# Security Policy / 安全策略

RL-ControlBench 是仿真环境中的鲁棒性评测工具，不包含面向真实机器人或生产系统的攻击载荷。

## Reporting a vulnerability / 报告问题

如果你发现可能导致错误结论、评测逃逸、路径/凭证泄露或依赖安全问题的缺陷：

1. 不要在公开 issue 中粘贴真实凭证、私有服务器地址或生产系统细节；
2. 通过 GitHub 仓库的 Security Advisory 私密报告，或联系维护者并给出最小复现；
3. 说明受影响版本、配置、复现步骤和可能影响范围。

## Scope / 范围

- 本项目代码、配置模板、展示页生成脚本与 CI；
- 不接收针对第三方真实机器人、传感器或生产控制系统的测试请求；
- 对公开依赖的漏洞请同时向其上游维护者报告。

安全卡与已知风险边界见 [docs/safety_card.md](docs/safety_card.md)。
