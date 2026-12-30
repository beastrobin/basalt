# Blood Basalt

![Blood Basalt - CLI, Engine, Desktop](blood-assets/blood-basalt-banner.webp)

**Native clients and an experimental hybrid inference runtime for Basalt, written in Blood.**

An independent, source-first experiment exploring where [Blood](https://github.com/anomalyco/blood) fits into a local LLM stack. It deliberately reuses the mature [Basalt](https://github.com/jesdga95/basalt) C/C++/CUDA implementation rather than claiming to rewrite GPU kernels.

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

## Real-machine validation (M125 source checkpoint)

Five architectures and ten local pack variants have been exercised across bounded checkpoints: Qwen4, Qwen3.8 dense, Mistral5 Nano, Muse Glimmer and Gemma4. This is not exhaustive model support.

- Matched Qwen4 greedy decode: 13,824 generated token IDs and finishes exactly matched in three paired repeated runs; aggregate speed about 88.9% of stock.
- Long prompt processing: 16K prefill improved 2.42x over the previous Blood checkpoint, reaching about 99% of stock. Actual 66,617-token raw prompt completed in 3.54 s vs 3.36 s stock, with exact first token; two consecutive long requests also generated 64 exact IDs.
- Actual Qwen4 function-call and tool-result round trips pass both non-stream and buffered SSE, with locally simulated tools (no tool execution by the engine).
- Current engine core about 205 MiB; matched native deployment cores with common CUDA dependencies/profiles about 804 MiB Blood versus 820 MiB stock. Three offline extraction trials showed comparable times.

These are bounded, source- and device-specific observations. No general speed, accuracy or resource advantage is claimed. See [engine methodology and roadmap](blood-engine/README.md).

## Get started

- **Client:** build the [CLI](blood-basalt-cli/README.md) or [Desktop](blood-desktop/README.md) and connect to your local OpenAI-compatible API.
- **Engine:** follow the [build and guarded run instructions](blood-engine/README.md). Tested on Windows x64 / NVIDIA Blackwell with Blood 0.0.21, CUDA Toolkit 13.3 and compatible MSVC/LLVM. Model weights are not included.
- **Validate:** start with CPU/mock tests. Mock tokens are synthetic, not model inference. Real GPU execution requires explicit device identity, an unused GPU and local weights.

## Scope and safety

This is an early experimental branch, not a drop-in production replacement or an official release. All services are loopback-only; do not expose them to an untrusted network. The engine has a bounded serial API, and native speculative decoding is opt-in for the validated Qwen4 path. Qwen4 bounded function calls are tested; other tool protocols, vision, arbitrary sampling, multi-GPU, multi-user scheduling, Linux and long-running production stability are not established. The desktop is a native service with an embedded HTML/CSS/JS UI rendered by Edge app mode, not a fully native widget renderer. Monitoring is read-only, with no model control or public remote access.

## Upstream credit

Basalt is developed by Jesús Gulfo and contributors (MIT). This hybrid runtime reuses upstream Basalt v0.12.0, pinned to commit `09a63c28966a905ba28752d74fd99a7ce970c961`. See the root LICENSE and THIRD_PARTY_LICENSES, and each component's notices. Blood is developed by Anomaly Co. Model weights retain their own licenses and are not distributed. Neither upstream project officially endorses this experiment.

[简体中文](README.zh-CN.md)
