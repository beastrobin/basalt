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

## 实卡验收（M125 源码检查点）

已对 Qwen4、Qwen3.8 Dense、Mistral5 Nano、Muse Glimmer、Gemma4 五种架构的十套本地权重做过有边界的兼容验证，不代表完整模型支持。

- Qwen4 三轮匹配解码共 13,824 个生成 token ID 与停止状态完全一致，合计速度约为原版 88.9%。
- 16K 预填充比旧 Blood 快 2.42 倍，约为原版 99%；实际 66,617 token 提示处理 3.54 秒（原版 3.36 秒），首 token 一致，连续两次长请求共 64 个生成 token 一致。
- Qwen4 真实工具调用与模拟工具结果的往返通过非流式及缓冲 SSE 验证；引擎不执行工具。
- 核心运行文件约 205 MiB；带相同 CUDA 依赖和专家配置的最小包约 804 MiB（原版 820 MiB），本地解压用时基本相同。

这些是特定设备、权重和测试条件的结果，不是全面性能、准确率或内存优势声明。详细见[引擎说明与路线图](blood-engine/README.md)。

## 使用与限制

Windows x64 / Blackwell 实验版，各组件链接内有构建与测试方法。先跑 CPU 模拟，真实 GPU 必须验证设备 UUID/PCI/索引且设备空闲。仅回环网络，不建议直接替换生产服务或向公网暴露。无模型权重、生成二进制或私人日志。通用工具调用、视觉、多 GPU、多用户并发、任意采样、Linux、长时间生产稳定性均未建立。桌面端只读监控，不负责启停模型或引擎。

感谢 [Basalt](https://github.com/jesdga95/basalt) 作者 Jesús Gulfo 与贡献者（MIT）及 [Blood](https://github.com/anomalyco/blood) / Anomaly Co。保留上游及第三方许可声明。模型权重遵循其各自许可；本实验并非上游官方发布。

[English](README.md)
