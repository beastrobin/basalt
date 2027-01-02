# Blood Basalt Engine (experimental, Windows / Blackwell)

> **Current source preview:** [B.26 scope and validation](B26-PREVIEW.md), following [B.25](B25-PREVIEW.md), [B.24](B24-PREVIEW.md), [B.23](B23-PREVIEW.md), [B.22](B22-PREVIEW.md), [B.21](B21-PREVIEW.md), [B.20](B20-PREVIEW.md), [B.19](B19-PREVIEW.md), [B.18](B18-PREVIEW.md), [B.17](B17-PREVIEW.md), [B.16](B16-PREVIEW.md), [B.15](B15-PREVIEW.md), [B.14](B14-PREVIEW.md), [B.13](B13-PREVIEW.md), [B.12](B12-PREVIEW.md), [B.11](B11-PREVIEW.md), [B.10](B10-PREVIEW.md), [B.9](B9-PREVIEW.md), [B.8](B8-PREVIEW.md), [B.7](B7-PREVIEW.md), [B.6](B6-PREVIEW.md), [B.5](B5-PREVIEW.md), [B.4](B4-PREVIEW.md),
> [B.3](B3-PREVIEW.md), [B.2](B2-PREVIEW.md) and [B.1](B1-PREVIEW.md). See [all releases](https://github.com/beastrobin/basalt/releases).
> The old serial build instructions below are historical; use the current-source
> build procedure instead. This is a source-only experimental release.

## Current-source quickstart

Build from the current clean committed checkout in a Windows x64 Visual Studio
2022 developer shell with the supported NVIDIA Blackwell driver / CUDA Toolkit
13.3, LLVM, CMake, Ninja, Git, Python, Blood 0.0.30 and matching standard store.
Use the [native + media build and strict portable assembly procedure](B1-PREVIEW.md#reproducible-native-build-and-assembly)
with the current checkout and the 0.0.30 executable/matching store instead
of B.1's historical version, for a complete fresh build, not the older `build.ps1`
archive workflow. The measured B.26 package explicitly retains unchanged native/media runtime
from B.25 with a fresh B.26 frontend. See [B.26](B26-PREVIEW.md). B.25's separate
standalone CLI provenance remains documented in [B.25](B25-PREVIEW.md). The
current native build verifies the actual committed tokenizer source closure
([B.2](B2-PREVIEW.md)); install the external runtime dependencies separately.
Run the appropriate model-free CPU checks before any real inference. The
24 application runtime files are built locally, not downloaded with weights.
Keep the 13 combined numeric/graph opt-in gates listed in [B.16](B16-PREVIEW.md#numeric-and-graph-opt-in-limitations)
unset: their combined numerical gate is held. B.16 real paired M171 image/text
checks cover M171-only inference, not these optional gates. Do not mix older .21 sidecars
with the new .30 frontend.

Select a validated API route using the current preview's scope. The `m89chat`
and `m89real` modes are bounded serial routes; `m170cb` is the Qwen4 concurrent
route, with actual four-way short text in [B.1](B1-PREVIEW.md) and
[B.3](B3-PREVIEW.md). [B.6](B6-PREVIEW.md) expands the bounded single-flat-function
tool-choice acceptance (`auto`, `none`, `required`, named; JSON/SSE and
forced continuation as tested). [B.7](B7-PREVIEW.md) validates bounded HTTP
intake isolation and disconnect cleanup for the tested real Qwen4 route.
[B.8](B8-PREVIEW.md) documents the separate model-family bounded serial
work and its evidence; [B.11](B11-PREVIEW.md) documents GLM5Next native
ring and aggregate forward-state evidence. Do not infer a family-wide API
acceptance from the separate native raw-token path. [B.12](B12-PREVIEW.md)
adds a checked buffered-file owner with deliberately controlled native IO
coverage, not a normal-model buffered-fallback claim.
The concurrent Responses route supports bounded stateless text and typed
function history; see [B.10](B10-PREVIEW.md) and [B.13](B13-PREVIEW.md) for
the two-call reasoning-off actual grouped scope. [B.14](B14-PREVIEW.md)
adds bounded reasoning replay and forced same-slot single-function continuation.
Real multi-call thinking, other Responses media, stored responses and general API
support are not established. [B.20](B20-PREVIEW.md) validates bounded single
inline image Responses with the default idle-only stock device-worker encoder;
serial real or simultaneous image encoding is not established. [B.15](B15-PREVIEW.md) adds bounded Qwen4 raw
text completions on the actual `m170cb` route; serial raw is controlled CPU
only, not a real concurrency or performance claim. [B.17](B17-PREVIEW.md)
adds bounded Anthropic token counts and thinking-disabled text Messages to
the actual `m170cb` Qwen4 route; serial Messages remains controlled CPU only.
[B.18](B18-PREVIEW.md) validates bounded CPU tokenization, detokenization
and plain template utilities on both owners, without model generation.
[B.19](B19-PREVIEW.md) adds real bounded GLM5Next serial greedy text under
its exact single-session launch profile; the recorded runner failure remains
separate from offline verification of saved real JSON/SSE outputs.
[B.21](B21-PREVIEW.md) validates bounded Flash-Next serial greedy text
with the tested pack and partial-RAM admission profile.
[B.22](B22-PREVIEW.md) validates bounded Qwen4 metadata-only request progress, authenticated monitor clear and disconnect cleanup.
[B.23](B23-PREVIEW.md) validates bounded Inkling2 serial greedy plain text with the tested pack and admission profile; SSE is buffered.
[B.24](B24-PREVIEW.md) validates bounded GLM5Next and Flash-Next CPU tokenizer/template/count utilities, without generation.
[B.25](B25-PREVIEW.md) validates bounded DeepSeek4.1 serial greedy plain text with the tested partial-RAM profile and retained stock exit timeout.
[B.26](B26-PREVIEW.md) validates bounded Inkling2 CPU text utilities and repeats selected GLM and Flash-Next utility comparisons, without generation.
For `m170cb`, `BLOOD_M170_TENSOR_BATCH=4` selects the tested width;
`BLOOD_M157_REAL=1` explicitly selects real mode. Real mode also requires
`BLOOD_BB88_REAL_AUTH=1`, the full `BLOOD_GPU_UUID`, `BLOOD_GPU_PCI` and
`BLOOD_GPU_INDEX`, with `CUDA_VISIBLE_DEVICES` set to that exact UUID. Use a
separately reserved idle GPU, a compatible locally supplied Qwen4 pack, and an
unused loopback port via `BLOOD_M89_PORT`; configure an API key using
`BLOOD_M89_API_KEY` and supply the matching authorization header. From the
fresh assembled runtime directory, after filling in the above settings:

```powershell
.\blood-basalt.exe '<local-qwen4-pack>' 0 m170cb
```

Wait for native readiness and check `/health` and `/v1/models` before sending
requests. Do not expose this loopback service to an untrusted network. Leave
unverified policy gates off. Models and routes outside the documented scope,
general tools, concurrent media, video-file decoding/audio inference, long mixed
requests and production readiness are not established. For the bounded serial
Qwen4 image route, use `m89real` with the same device guard and auth, and see
[B.5](B5-PREVIEW.md) for the two tested preprocessing modes and limits.
The same serial route accepts the bounded predecoded PNG frame request in
[B.9](B9-PREVIEW.md); it is not an MP4/URL decoder.

## Host trace and cache controls

The serial Qwen4, tensor-batched Qwen4, and ERNIE owner routes expose
`POST /v1/trace` with a configured API key. Set `BLOOD_HC_TRACE_S` to an
integer from 1 to 60 when starting the service. Leave it unset or set it to
`0` to disable recording. Set `BLOOD_HC_TRACE_DIR` to an operator-controlled
directory under an existing parent, or use `blood-hc-traces` in the working
directory. The request accepts an empty JSON object and returns the path to
the saved trace. It reports a conflict when tracing is disabled or a dump
cannot be written.

The bounded trace contains accepted HTTP intake events for selected routes,
with a fixed route label, request counter, and monotonic timestamp. It omits
request bodies, credentials, token IDs, and device state. It does not trace
native model execution. `POST /v1/cache/clear` reports
`501 engine_cache_clear_unsupported` on a loaded model because this bridge
does not expose an engine cache controller. No cache counts are reported.

## Historical serial prototype (reference only)

The rest of this document records older package-specific build/run and
measurement boundaries. It is not the current quickstart or current acceptance
record. In particular the old single-request/plain-text limits below describe
that historical serial prototype, not the separately validated concurrent route.

A small **Blood 0.0.21** HTTP/SSE frontend with a persistent native inference session, using the existing Basalt **v0.12.0** C/C++/CUDA engine. This is a hybrid implementation, not a rewrite of the GPU kernels into Blood. The native bridge loads the model once and keeps it resident, drives bounded greedy decode or the opt-in Qwen4 native speculative path through the upstream Engine/Session, and exposes a bounded serial C ABI mailbox. The Blood frontend handles the loopback API, tokenizer integration, request validation, streaming and raw fixture requests.

This is an early experimental draft, **not a drop-in replacement for Basalt**. One selected GPU, one request at a time, bounded context and output, no multi-GPU or full upstream service parity. The native bridge dispatches through the pinned upstream architecture registry. Only the explicitly tested families and routes below are in scope.

| Pack family (Basalt v0.12.0 format) | Raw integer fixture | Plain text chat / SSE | Native speculative decode |
|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | Tested | Tested | Opt-in, tested on the prior tuned package |
| Muse Glimmer 1.5 30B NVFP4 | Tested | Tested (bounded greedy, no tools/media) | Not validated |
| Gemma 4 31B Dense NVFP4-F8 | Tested | Not supported in this stage | Not validated |
| Gemma 4 26B-A4B MoE NVFP4-F8 | Tested | Not supported in this stage | Not validated |

Normal chat context is 4096 / max output 256; separate raw fixture mode context 66661 / max output 8192, subject to the pack's actual supported bounds. This is not evidence of full context-length coverage for every model. No tools, image/video, arbitrary sampling, multi-user concurrency or universal architecture support.

### Historical build

Requirements: Windows x64, NVIDIA Blackwell SM120, CUDA Toolkit 13.3, Visual Studio 2022/MSVC 14.44 and Windows SDK 10.0.26100.0 (tested versions), CMake/Ninja, Git, Python, LLVM clang/lld-link, Blood **0.0.21** and its matching standard store. Upstream Basalt source is pinned to **09a63c28966a905ba28752d74fd99a7ce970c961**, the v0.12.0 release commit. No model weights or generated binaries are in this source directory.

From this directory, pass installed tool paths explicitly (example placeholders):

    powershell -File build.ps1 -BasaltRoot <basalt-checkout> -BloodExe <blood.exe> -BloodStdStore <matching-std-store> -LLVMRoot <llvm-bin>

Override -VsRoot, -MsvcRoot, -KitsRoot, -SdkVersion, -CudaRoot, -CMakeExe, -NinjaExe, -GitExe, -PythonExe as needed. The build uses a fresh isolated upstream archive and upstream CMake source closure, with only a minimal dispatch hook and warm-serving declaration. No obsolete 0.9 reference engine is built. The staging directory and other artifacts under build/ are local and ignored. The command checks Blood's exact version, builds and runs the host-only 61-check native contract with devices hidden, verifies the DLL copy hash, and builds the Blood frontend plus pinned tokenizer adapter. It never starts an inference server. Optional -MusePack, -Gemma31Pack and -Gemma26Pack explicitly select local packs for metadata-only CPU checks; without them, the corresponding invalid-path branches are tested, not real model metadata. No pack is downloaded or implicitly located. -FrontendOnly stages a frontend without the bridge DLL and is a compile-only check; it is not a complete runnable release.

Stock baseline builder: use m86/build-v012.ps1 -BasaltRoot <basalt-checkout> -StockOnly. This uses a separate pristine checkout of the same release commit and upstream targets basalt and basalt-bench, without the bridge patch.

### Historical local run and safety boundaries

The frontend binds to IPv4 **127.0.0.1** only, default port 18770 (override BLOOD_M89_PORT to an unused local port). It is not a remotely secured API. It must not be exposed to an untrusted network. The API accepts plain text chat and raw integer benchmark input only, with strict bounded sizes.

Qwen4 mock mode, with CUDA_VISIBLE_DEVICES=-1 and no BLOOD_BB88_REAL_AUTH, uses synthetic host tokens, not real inference. The user-supplied compatible pack is only used for tokenizer metadata. Run:

    blood-basalt.exe <pack> 0 m89chat
    blood-basalt.exe <pack> 0 m89bench

Real mode requires explicit **BLOOD_BB88_REAL_AUTH=1**, BLOOD_GPU_UUID (full NVML GPU UUID), BLOOD_GPU_PCI (full NVML domain:bus:device.function), and BLOOD_GPU_INDEX (explicit host NVML index). Set CUDA_VISIBLE_DEVICES to that **exact same complete UUID** before process start. No default GPU, no automatic fallback. CUDA_PATH must point to the installed CUDA Toolkit, and BLOOD_BASALT_ROOT may point to the pinned upstream data/profile installation. A missing or mismatched configuration refuses the run before loading the native GPU-containing DLL; mock mode refuses to load that DLL unless CUDA_VISIBLE_DEVICES=-1. The native gate checks live NVML UUID, PCI and index, device idleness, compute processes and free memory before model load; then verifies the single CUDA-visible device's raw UUID bytes and PCI identity. Forced takeover is not supported. Close other workloads before launching. Run real mode only on a device you explicitly reserve:

    blood-basalt.exe <pack> 0 m89real
    blood-basalt.exe <pack> 0 m89benchreal

For Qwen4, use python tests/mock_http.py --exe <built-exe> --pack <local-qwen4-pack> for the CPU-only mock HTTP and fail-closed configuration smoke. Keep the DLL beside the executable.

The C ABI, native C/C++/CUDA libraries, custom HTTP transport, host operating system and driver are trust boundaries; the Blood type system does not sandbox them. No claim is made that this implementation is safer or more stable than stock Basalt. Do not expose it publicly or replace a working production backend without fresh local validation.

### Historical optional tuning

One-row greedy decoding with fixed 1024-token logical prompt reads is the default Qwen4 path. The generic Muse/Gemma route is validated only for bounded greedy generation, not the Qwen4 speculative options below. All listed Qwen4 optimizations are explicit launch-time opt-ins:

| Environment variable | Effect |
|---|---|
| BLOOD_BB88_SPEC_MODE=1 | Use native speculative draft/verify/commit for supported Qwen4 packs. Default off. |
| BLOOD_BB88_SPEC_WIDTH=5 | Requested draft width, bounded by the native session; valid decimal 1–255, invalid values keep the default. |
| BLOOD_BB88_ADAPTIVE=1 | Use upstream DraftPolicy for the speculative window, only with speculative mode enabled. |
| BLOOD_BB88_PREFILL_MODE=1 | Read an entire logical prompt span in one native prefill call; upstream still internally splits the work into GPU subchunks. Default fixed split. |
| BLOOD_M89_EXPERT_CACHE | Optional positive expert-cache slot count; otherwise upstream adapts residency. Keep the setting identical for comparisons. |

The old six-counter ABI retains exactly 48 bytes; optional speculative counters use a separate four-int64 capacity-checked getter, and prompt-read counters a separate two-int64 getter. Short buffers are refused without writes. HTTP raw, chat JSON and SSE expose per-request draft and prefill counts. A mock mode count is synthetic, not a real draft acceptance rate.

### Historical packaging and CPU-only tests

The source includes the 61-check native host contract and Qwen4 mock HTTP smoke. They exercise precise window acceptance/budget/EOS rules, oversized/short ABI buffer canaries, fixed/adaptive synthetic draft arithmetic, logical prompt plans, cancellation, invalid inputs and authorization guards. These are host-only tests, not a measurement of actual GPU inference or long-context stability. The previous Qwen4-only packaged build passed its then-current 52-check host contract and both default and opt-in Qwen4 mock HTTP smoke modes, including raw, JSON chat and SSE counters. The expanded contract adds registry, metadata, invalid pack and vocabulary-bound checks. At that earlier checkpoint, a fresh frontend check/build was complete; a fresh full multi-model native build and independent packaged GPU retest remained release gates. Prior validated runs below refer to the corresponding implementation commits before this packaging-only stage.

The Qwen4-only tuned build had a frontend executable of 402,944 bytes and a native bridge DLL of 195,185,664 bytes (195,588,608 bytes combined). This is the application binary footprint only and excludes weights, profiles, driver, dynamic CUDA/cuBLAS libraries and OS. It does not estimate the new multi-family package size.

## Previously validated prototype baseline (not a packaged release result)

One matched run per implementation, RTX PRO 6000 Blackwell, 300 W, PCIe Gen4, same Qwen4 NVFP4 Basalt pack (SHA256 09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0). Stock v0.12.0 solo spec=0 versus single-token Blood mailbox (spec=5 capacity only). All five raw fixture token ID sequences and finish statuses matched, 9,390 generated tokens; these are bounded greedy fixture results, not the upstream sampled community benchmark preset.

| Measurement | Stock | Blood prototype |
|---|---:|---:|
| weighted raw decode (tokens/s) | 217.24 | 199.65 |
| prefill 16,676 actual tokens (tokens/s) | 11,735.4 | 10,094.4 |
| prefill 66,617 actual tokens (tokens/s) | 11,995.9 | 10,436.6 |
| peak VRAM (MiB) | 22,208 | 22,898 |
| sampled host RSS (GiB) | 3.55 | 3.96 |
| mean sampled board power (W) | 237.4 | 220.6 |

Power averages include idle/startup; they are not energy measurements. Stock ready was 6.735 s; Blood internal load was 8.484 s, with different timing boundaries, so these are not a direct startup speed comparison. The packaged source changes the distribution, device configuration and optional tuning paths. See the subsequent matched packaged result below. The native CUDA closure dominates program size: a small Blood executable alone is not a valid total software-size comparison.

## Previously tested prototype prompt-read optimization (not packaged parity)

Two matched repetitions of five raw fixtures on the same prior prototype executable, fixed logical-read mode versus opt-in large logical-read mode, had 10/10 exact paired token sequences and finish statuses (18,780 generated tokens compared). Median 16K prefill improved from 8,429 to 11,287 tokens/s, and 64K from 10,047 to 11,350 tokens/s. Peak VRAM was 22,900 MiB in both modes. These measurements describe that specific prototype, model and machine, rather than an overall speedup guarantee. The subsequent packaged comparison below separately validates the new binary.

## Packaged candidate: matched real-GPU A/B (2026-12-30)

The fresh package built from source commit `3ed5aaf19` was tested on the same RTX PRO 6000 Blackwell Gen4 card, 300 W power limit, same pack/checksum above. Two repetitions of the five upstream fixture prompts (conv, struct, prose, 16K and 64K), replaying the exact raw IDs and maximum output budgets on each engine, were run serially. Stock is pristine v0.12.0, `--spec 5 --greedy --kv fp16 --prompt-cache 0 --prefill 1024 --max-running 1 --max-context 66661`; Blood uses SPEC_MODE=1, SPEC_WIDTH=5, ADAPTIVE=1, PREFILL_MODE=1 (the full BLOOD_BB88_ variable prefix applies). The two native scheduling policies need not create identical draft windows; exact final token/stop parity is the test. This is not the upstream sampled benchmark preset or a general model-accuracy result.

All 10/10 raw output ID sequences and finish statuses matched, 18,780 generated tokens. GPU memory was released following both runs. The independently rebuilt package also matched the prior optimized prototype's raw inputs, outputs, usage, stop status and per-request bridge counters on all ten requests.

| Measurement | Stock | Optimized Blood package |
|---|---:|---:|
| weighted raw decode (three decode fixtures, tokens/s) | 675.96 | 577.24 |
| conv weighted decode (tokens/s) | 544.29 | 416.07 |
| struct weighted decode (tokens/s) | 867.74 | 740.63 |
| prose weighted decode (tokens/s) | 315.18 | 284.36 |
| 16K prefill median (tokens/s) | 11,647.59 | 11,603.18 |
| 64K prefill median (tokens/s) | 11,082.80 | 10,482.36 |
| sampled peak VRAM (MiB) | 22,716 | 22,900 |
| sampled peak engine RSS (GiB) | 3.95 | 3.97 |
| mean sampled board power (W) | 231.82 | 218.04 |
| total guarded wall time (seconds) | 52.81 | 59.59 |
| application binary bytes (excludes common dependencies) | 195,424,768 | 195,588,608 |

Weighted decode aggregates actual generated tokens divided by native decode elapsed time across both repetitions; prefill uses native prompt time, whose instrumentation boundaries may differ slightly. Power is a sampled arithmetic mean including idle/startup, not energy or power-normalized throughput. Sampled VRAM/RSS peaks are not exact allocator peaks. Results are two repetitions on one machine, not general latency or throughput guarantees. The Qwen4-only tuned candidate achieves 85.4% of same-setting stock aggregate decode throughput, with nearly equal measured 16K prefill, not an overall speed/size advantage. These are Qwen4-only, greedy and bounded serial fixture results; the new multi-family package must be measured separately. Multimodal requests, full upstream features, general model coverage, long-running production stability and multi-user concurrency are not established.

## Additional architecture validation (implementation checkpoints)

The following are prior real-device correctness checks of the expanded implementation, **not a new full-package benchmark**. They used stock Basalt v0.12.0 as the reference, the same pack for each pair, the same RTX PRO 6000 Blackwell PCIe Gen4 device at 300 W, and bounded greedy generation. Exact IDs are a narrow implementation-parity signal, not a model-accuracy or general-performance claim.

- Muse Glimmer 1.5 30B NVFP4: four raw fixture sequences of 64 generated IDs each matched stock exactly (256 generated IDs). Native Blood plain/SSE chat was verified through three real prompts yielding OK, 你好 and JADE; the combined 91 generated IDs matched the stock reference. The plain-text path uses the pinned upstream tokenizer recipe and harmony framing, with reasoning separated from answer content. Tools, media and arbitrary sampling are outside the supported path.
- Gemma 4 31B Dense NVFP4-F8: 256 generated raw IDs matched stock; Gemma 4 26B-A4B MoE NVFP4-F8: 136 generated raw IDs matched stock. Generic route checks also exercised high valid vocabulary IDs, rejected out-of-vocabulary IDs and verified request reset behavior. Only raw integer fixtures are supported in this stage, not Gemma chat or a production serving contract.

The stock and Blood implementations share native upstream CUDA execution; these short test sequences do not establish long-context performance, GPU kernel throughput, or all-model coverage. No private evaluation data, weights or binaries accompany this source snapshot.

## Attribution

Basalt, copyright 2026 Jesús Gulfo, MIT. See LICENSE and THIRD_PARTY_LICENSES, including the Apache-2.0 Qwen4 chat encoding attribution. The Muse plain-text formatting and parser follow the pinned Basalt serve/models/museglimmer.py and serve/tests/fixtures/museglimmer_chat_template.jinja; the tokenizer adapter uses the pinned Basalt source closure. Model pack licenses are separate from the MIT source license; users must obtain compatible packs lawfully. Blood is developed by Anomaly Co; build it using the upstream Blood 0.0.21 toolchain. This experimental bridge is not an official Basalt or Blood project.
