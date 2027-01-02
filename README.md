# Blood Basalt

![Blood Basalt - CLI, Engine, Desktop](blood-assets/blood-basalt-banner.webp)

**Native clients and an experimental hybrid inference runtime for Basalt, written in Blood.**

An independent, source-first experiment exploring where [Blood](https://github.com/anomalyco/blood) fits into a local LLM stack. It deliberately reuses the mature [Basalt](https://github.com/jesdga95/basalt) C/C++/CUDA implementation rather than claiming to rewrite GPU kernels.

Current engine preview: [B.32 serial LoRA source scope](blood-engine/B32-PREVIEW.md), following [B.31](blood-engine/B31-PREVIEW.md), [B.30](blood-engine/B30-PREVIEW.md), [B.29](blood-engine/B29-PREVIEW.md), [B.27](blood-engine/B27-PREVIEW.md), [B.26](blood-engine/B26-PREVIEW.md), [B.25](blood-engine/B25-PREVIEW.md), [B.24](blood-engine/B24-PREVIEW.md), [B.23](blood-engine/B23-PREVIEW.md), [B.22](blood-engine/B22-PREVIEW.md), [B.21](blood-engine/B21-PREVIEW.md), [B.20](blood-engine/B20-PREVIEW.md), [B.19](blood-engine/B19-PREVIEW.md), [B.18](blood-engine/B18-PREVIEW.md), [B.17](blood-engine/B17-PREVIEW.md), [B.16](blood-engine/B16-PREVIEW.md), [B.15](blood-engine/B15-PREVIEW.md), [B.14](blood-engine/B14-PREVIEW.md), [B.13](blood-engine/B13-PREVIEW.md), [B.12](blood-engine/B12-PREVIEW.md), [B.11](blood-engine/B11-PREVIEW.md), [B.10](blood-engine/B10-PREVIEW.md), [B.9](blood-engine/B9-PREVIEW.md), [B.8](blood-engine/B8-PREVIEW.md), [B.7](blood-engine/B7-PREVIEW.md), [B.6](blood-engine/B6-PREVIEW.md), [B.5](blood-engine/B5-PREVIEW.md), [B.4](blood-engine/B4-PREVIEW.md), [B.3](blood-engine/B3-PREVIEW.md), [B.2](blood-engine/B2-PREVIEW.md) and [B.1](blood-engine/B1-PREVIEW.md). See [all releases](https://github.com/beastrobin/basalt/releases).

## Three components, one local stack

| Component | What it does | Tested application footprint |
|---|---|---|
| [CLI](blood-basalt-cli/README.md) | Terminal chat, multi-turn context, genuine SSE streaming | ~1.7 MB single native Windows EXE |
| [Engine](blood-engine/README.md) | Blood HTTP/SSE frontend, resident C ABI session bridge, native Basalt CUDA inference | Blood frontend + native CUDA DLL |
| [Desktop](blood-desktop/README.md) | Local chat, read-only engine/KV/GPU metrics and recent request metadata | ~1.96 MiB native Windows service EXE; embedded UI in optional Edge app mode |

The two clients work independently with a compatible local API, including the original Basalt server. They do not require the experimental engine and do not accelerate GPU inference by themselves.

```text
 CLI / Desktop ── OpenAI-compatible HTTP ── Original Basalt server
                       |
                       └── Blood Engine HTTP/SSE frontend
                                       |
                                C ABI session bridge
                                       |
                              Basalt C/C++ + CUDA
                                       |
                                   GPU / model
```

## Real-machine validation

Bounded correctness checks on tested checkpoints, December 30, 2026. Matched comparisons used the same model pack, RTX PRO 6000 Blackwell PCIe Gen4, 300 W limit, with stock Basalt v0.12.0 as the reference. In the paired cases below, generated token IDs and stop statuses matched exactly.

| Basalt pack | Raw inference, exact generated IDs | Native text chat & SSE |
|---|---:|---|
| Qwen4-35B-A3B NVFP4 | 18,780 (10 paired fixture requests; earlier optimized checkpoint) | Supported, bounded plain-text API |
| Muse Glimmer 1.5 30B NVFP4 | 256 (4 requests) | 91 exact IDs across 3 real prompts; English, Chinese and multi-turn; streaming/non-streaming matched |
| Gemma 4 31B NVFP4-F8 (dense) | 256 (4 requests) | Not included in this checkpoint |
| Gemma 4 26B-A4B NVFP4-F8 (MoE) | 136 (4 requests) | Not included in this checkpoint |

Gemma checks include an ordinary token above the Qwen4 vocabulary range, out-of-vocabulary refusal and repeat/reset parity. These are specific correctness checks, **not** a general model-accuracy ranking, complete compatibility or production qualification.

An earlier optimized Qwen4-only checkpoint achieved **577.24 tokens/s vs 675.96 tokens/s stock** (85.4%) on matched speculative greedy decode fixtures. Sampled peak VRAM: 22,900 vs 22,716 MiB; sampled peak engine RSS: 3.97 vs 3.95 GiB. The native CUDA closure dominates total binary size. These measurements are historical checkpoint results, not a speed or size advantage claim for the multi-model suite. See [engine validation methodology](blood-engine/README.md).

## Get started

- **Client:** build the [CLI](blood-basalt-cli/README.md) or [Desktop](blood-desktop/README.md) and connect to your local OpenAI-compatible API.
- **Engine:** follow the [current-source build and guarded run instructions](blood-engine/README.md#current-source-quickstart), with the [latest verified scope](blood-engine/B26-PREVIEW.md). Tested on Windows x64 / NVIDIA Blackwell with Blood 0.0.30, CUDA Toolkit 13.3 and compatible MSVC/LLVM. Model weights are not included.
- **Validate:** start with CPU/mock tests. Mock tokens are synthetic, not model inference. Real GPU execution requires explicit device identity, an unused GPU and local weights.

## Scope and safety

This is an early experimental branch, not a drop-in production replacement or an official release. All services are loopback-only; do not expose them to an untrusted network. The engine retains bounded serial routes. On the tested Qwen4 concurrent route, four simultaneous short ordinary text requests and cancellation/replacement were validated in [B.3](blood-engine/B3-PREVIEW.md). [B.6](blood-engine/B6-PREVIEW.md) validates bounded single-flat-function auto, none, required and named tool-choice behavior, including a forced continuation and cancellation/replacement; this is not general tool compatibility. [B.7](blood-engine/B7-PREVIEW.md) validates bounded HTTP intake isolation and disconnect cleanup during quiet, streamed and forced-continuation Qwen4 requests. [B.8](blood-engine/B8-PREVIEW.md) adds bounded serial lifecycle work for Mistral5, Muse and Gemma, and a checked Mistral5 KV host policy. Native speculative decoding is opt-in on the supported path. Serial Qwen4 image requests using two supported preprocessing paths were validated in [B.5](blood-engine/B5-PREVIEW.md). [B.9](blood-engine/B9-PREVIEW.md) validates serial Qwen4 predecoded PNG frame requests with sampled timestamps and both image preprocessors. [B.10](blood-engine/B10-PREVIEW.md) adds a bounded, stateless Responses text/typed-function path for Qwen4. [B.11](blood-engine/B11-PREVIEW.md) adds bounded GLM5Next expert-ring and forward-state host decisions, with real single-card raw-token and MTP evidence. [B.12](blood-engine/B12-PREVIEW.md) adds a checked buffered-file batch host owner with controlled actual native IO acceptance; its policy was not reached in the normal model smoke. [B.13](blood-engine/B13-PREVIEW.md) extends Qwen4 stateless Responses to bounded grouped function calls, with two real typed calls and replay validated. [B.14](blood-engine/B14-PREVIEW.md) validates bounded Qwen4 Responses reasoning replay and forced same-slot single-function continuation; real multi-call thinking remains unverified. [B.15](blood-engine/B15-PREVIEW.md) validates bounded Qwen4 raw text completions with native prompt/suffix encoding, echo, stop and disconnect/replacement on the real concurrent-route owner; serial raw is CPU-only. [B.16](blood-engine/B16-PREVIEW.md) updates the current toolchain to Blood 0.0.30 and validates bounded Qwen4 text plus real paired M171 image/text controls; optional combined numeric/graph encoder gates remain held. [B.17](blood-engine/B17-PREVIEW.md) validates bounded Qwen4 Anthropic text token count and thinking-disabled Messages generation on the real concurrent owner; serial Messages is CPU-only. [B.18](blood-engine/B18-PREVIEW.md) validates bounded Qwen4 CPU text utilities in both owners, against the stock tokenizer/renderer without generation. [B.19](blood-engine/B19-PREVIEW.md) adds bounded GLM5Next serial greedy text, with actual JSON/SSE parity verified separately from a retained recorder failure. [B.20](blood-engine/B20-PREVIEW.md) validates bounded Qwen4 Responses single inline image with the actual idle-only stock device-worker encoder, cancellation and replacement. [B.21](blood-engine/B21-PREVIEW.md) validates bounded Flash-Next serial greedy text for the specific model pack and partial-RAM admission profile. [B.22](blood-engine/B22-PREVIEW.md) validates bounded metadata-only Qwen4 status and monitor bookkeeping, authenticated clear and disconnect cleanup. [B.23](blood-engine/B23-PREVIEW.md) validates bounded Inkling2 serial greedy plain text with the tested pack and admission profile; SSE is buffered. [B.24](blood-engine/B24-PREVIEW.md) validates bounded GLM5Next and Flash-Next CPU tokenizer/template/count utilities, without generation. [B.25](blood-engine/B25-PREVIEW.md) validates bounded DeepSeek4.1 serial greedy plain text with the tested partial-RAM profile; the stock reference generation completed but its exit timeout is retained. [B.26](blood-engine/B26-PREVIEW.md) validates Inkling2 bounded CPU tokenizer/template/count utilities and repeats GLM and Flash-Next selected utility comparisons, without generation. [B.27](blood-engine/B27-PREVIEW.md) validates one opt-in inline-image request during one active plain-text Qwen4 Responses stream. General tool schemas and agent compatibility, broader concurrent media, video-file decoding and audio inference, concurrent long-context, arbitrary sampling, multi-GPU production use, Linux and long-running production stability are not established. The desktop is a native service with an embedded HTML/CSS/JS UI rendered by Edge app mode, not a fully native widget renderer. Monitoring is read-only, with no model control or public remote access.

## Upstream credit

Basalt is developed by Jesús Gulfo and contributors (MIT). This hybrid runtime reuses upstream Basalt v0.12.0, pinned to commit `09a63c28966a905ba28752d74fd99a7ce970c961`. See the root LICENSE and THIRD_PARTY_LICENSES, and each component's notices. Blood is developed by Anomaly Co. Model weights retain their own licenses and are not distributed. Neither upstream project officially endorses this experiment.

[简体中文](README.zh-CN.md)
