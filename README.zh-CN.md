# Blood Basalt · 实验版

![Blood Basalt - CLI, Engine, Desktop](blood-assets/blood-basalt-banner.webp)

使用 Blood 编写原生客户端与推理服务前端，复用 Basalt v0.12.0 成熟的 C/C++/CUDA 推理实现。独立实验项目，不是官方 Basalt 发布，也不声称已把 GPU 内核改写成 Blood。

## 全套组件

| 组件 | 能力 |
|---|---|
| [Blood CLI](blood-basalt-cli/README.md) | 终端多轮聊天、真实 SSE 流式；测试构建约 1.7 MB 单 EXE |
| [Blood Engine](blood-engine/README.md) | Blood HTTP/SSE 前端、常驻 C ABI 会话、原版 CUDA 推理；显式 GPU 选择及隔离 |
| [Blood Desktop](blood-desktop/README.md) | 本地聊天、模型发现、只读推理/GPU/KV/请求监控；测试构建约 1.96 MiB 单原生服务 EXE，嵌入 UI 由可选 Edge 应用窗口渲染 |

两款客户端均可独立连接兼容本地 API（含原版 Basalt），无须使用此实验引擎。客户端体积小不代表推理速度更快。

## 实卡验收

同权重、同机 RTX PRO 6000 Blackwell PCIe Gen4、300 W，与原版 Basalt v0.12.0 比较。2026-12-30 的已验收检查点：

- Qwen4-35B-A3B NVFP4：10 组、18,780 个生成 token ID 与原版逐个一致（此前优化检查点）。
- Muse Glimmer 1.5 30B NVFP4：4 组、256 个 raw token 一致；英文、中文及多轮记忆三道聊天题共 91 个生成 token 一致，流式和非流式一致。
- Gemma 4 31B Dense：4 组、256 个 token 一致；Gemma 4 26B-A4B MoE：4 组、136 个一致，验证大词表边界、越界拒绝、重复请求状态重置。此阶段仅证明 raw 推理，不宣称 Gemma 聊天完成。

此前 Qwen4 单模型优化检查点的匹配 spec=5 贪心解码：577.24 vs 原版 675.96 tokens/s（85.4%）；显存与二进制总大小接近。不是超越原版或多模型阶段版的速度保证。完整口径见引擎 README。

## 使用与限制

Windows x64 / Blackwell 实验版，各组件链接内有构建与测试方法。先跑 CPU 模拟，真实 GPU 必须验证设备 UUID/PCI/索引且设备空闲。仅回环网络，不建议直接替换生产服务或向公网暴露。无模型权重、生成二进制或私人日志。工具调用、视觉、多 GPU、多用户并发、任意采样、Linux、长时间生产稳定性均未建立。桌面端只读监控，不负责启停模型或引擎。

感谢 [Basalt](https://github.com/jesdga95/basalt) 作者 Jesús Gulfo 与贡献者（MIT）及 [Blood](https://github.com/anomalyco/blood) / Anomaly Co。保留上游及第三方许可声明。模型权重遵循其各自许可；本实验并非上游官方发布。

[English](README.md)
