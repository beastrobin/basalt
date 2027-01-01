# Blood Basalt · 实验版

![Blood Basalt - CLI, Engine, Desktop](blood-assets/blood-basalt-banner.webp)

使用 Blood 编写原生客户端与推理服务前端，复用 Basalt v0.12.0 成熟的 C/C++/CUDA 推理实现。独立实验项目，不是官方 Basalt 发布，也不声称已把 GPU 内核改写成 Blood。

当前引擎预览：[B.26 功能范围与验收](blood-engine/B26-PREVIEW.md)，此前版本：[B.25](blood-engine/B25-PREVIEW.md)、[B.24](blood-engine/B24-PREVIEW.md)、[B.23](blood-engine/B23-PREVIEW.md)、[B.22](blood-engine/B22-PREVIEW.md)、[B.21](blood-engine/B21-PREVIEW.md)、[B.20](blood-engine/B20-PREVIEW.md)、[B.19](blood-engine/B19-PREVIEW.md)、[B.18](blood-engine/B18-PREVIEW.md)、[B.17](blood-engine/B17-PREVIEW.md)、[B.16](blood-engine/B16-PREVIEW.md)、[B.15](blood-engine/B15-PREVIEW.md)、[B.14](blood-engine/B14-PREVIEW.md)、[B.13](blood-engine/B13-PREVIEW.md)、[B.12](blood-engine/B12-PREVIEW.md)、[B.11](blood-engine/B11-PREVIEW.md)、[B.10](blood-engine/B10-PREVIEW.md)、[B.9](blood-engine/B9-PREVIEW.md)、[B.8](blood-engine/B8-PREVIEW.md)、[B.7](blood-engine/B7-PREVIEW.md)、[B.6](blood-engine/B6-PREVIEW.md)、[B.5](blood-engine/B5-PREVIEW.md)、[B.4](blood-engine/B4-PREVIEW.md)、[B.3](blood-engine/B3-PREVIEW.md)、[B.2](blood-engine/B2-PREVIEW.md)、[B.1](blood-engine/B1-PREVIEW.md)。 [所有发布](https://github.com/beastrobin/basalt/releases)。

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

- **客户端：** 按 CLI 或 Desktop 的组件说明构建，连接本地兼容 API。
- **引擎：** 按[当前源码构建与运行](blood-engine/README.md#current-source-quickstart)完成本地程序集成，先执行 CPU 模拟，再依照[当前验收范围](blood-engine/B26-PREVIEW.md)选择支持的真实路径。旧串行构建说明仅作历史参考。

Windows x64 / Blackwell 实验版。真实 GPU 必须验证设备 UUID、PCI、索引并独立预留空闲显卡；仅回环网络，不直接替换生产服务或向公网暴露。源码不含模型权重、生成二进制或私人日志。Qwen4 已验证短文本四路真实张量并发、取消与补位。B.6 进一步验证单个扁平函数的 auto、none、required、named 选择、强制续生成和取消补位；并非支持通用工具调用或所有模型。B.7 验证 Qwen4 的 HTTP 请求隔离以及非流式、流式、强制续生成时的断线清理。B.8 加入 Mistral5、Muse、Gemma 串行生命周期处理和 Mistral5 KV 主机策略，具体验收范围参见当前预览。B.5 已验证 Qwen4 串行图像请求的两条预处理路径。B.9 已验证 Qwen4 串行预解码 PNG 帧请求。B.10 加入 Qwen4 Responses 无状态文本和单个结构化函数调用路径。B.11 增加 GLM5Next 专家环形调度和前向状态主机策略，具有单卡原始 token 与 MTP 实测证据。B.12 加入缓冲文件批读主机策略，受控 CPU 原生 IO 已验证，正常模型测试未触发此策略。B.13 验证 Qwen4 Responses 的有界函数调用分组，包括两个结构化调用和无状态回放。B.14 验证 Qwen4 Responses 推理历史回放和强制同槽单函数续生成，真实多调用推理尚未验证。B.15 验证 Qwen4 有界 raw 文本补全的真实并发路由，包括 prompt/suffix 联合编码、echo、stop 和断线后补位，串行 raw 仅 CPU 验证。B.16 将工具链升级至 Blood 0.0.30，验证有界 Qwen4 文本以及 M171 图文跨版本实测对照；可选数值与计算图组合开关仍暂不验收，保持关闭。B.17 验证 Qwen4 Anthropic 有界文本 token 计数和关闭 thinking 的 Messages 生成，串行 Messages 只经 CPU 验证。B.18 验证 Qwen4 CPU 分词、反分词和有界文本模板，两条路由与原仓对照，不涉及生成推理。B.19 增加 GLM5Next 受限串行贪婪文本，真实 JSON/SSE 结果独立复核一致，保留原记录器失败状态。B.20 验证 Qwen4 Responses 有界单张内联图像、原仓设备工作线程空闲编码及取消补位。B.21 验证 Flash-Next 特定模型包及部分 RAM 内存规划下的受限串行贪婪文本。[B.22](blood-engine/B22-PREVIEW.md) 验证了 Qwen4 的请求进度、槽位与元数据监控账本，以及授权清理与断开收尾；不含提示词或内容。[B.23](blood-engine/B23-PREVIEW.md) 验证了 Inkling2 指定模型包及验收资源配置下的串行贪心纯文本 Chat，SSE 为缓冲输出。[B.24](blood-engine/B24-PREVIEW.md) 验证了 GLM5Next 与 Flash-Next 的受限 CPU 文本工具，包括分词、解码、模板渲染和计数，不涉及 GPU 生成。[B.25](blood-engine/B25-PREVIEW.md) 验证了 DeepSeek4.1 指定模型包、部分 RAM 配置下的串行贪心纯文本 Chat，保留原版退出超时记录，仅对比完成的生成证据。[B.26](blood-engine/B26-PREVIEW.md) 验证了 Inkling2 受限 CPU 文本工具，并回归 GLM 与 Flash-Next 已验收的工具，不涉及生成。混合长上下文并发、并发媒体请求、视频文件解码和音频推理、任意采样、多 GPU 生产运行、Linux 与长时间生产稳定性尚未建立。桌面端只读监控，不负责启停模型或引擎。

感谢 [Basalt](https://github.com/jesdga95/basalt) 作者 Jesús Gulfo 与贡献者（MIT）及 [Blood](https://github.com/anomalyco/blood) / Anomaly Co。保留上游及第三方许可声明。模型权重遵循其各自许可；本实验并非上游官方发布。

[English](README.md)
