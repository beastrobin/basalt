# Blood Basalt Engine (experimental, Windows / Blackwell)

A **Blood 0.0.21** native HTTP/SSE frontend with a resident C ABI session bridge over the existing Basalt **v0.12.0** C/C++/CUDA inference implementation. This is a hybrid runtime, not a rewrite of GPU kernels. The basic text serving process does not require a Python HTTP server. Python remains a build/test tool and is used by upstream auxiliary tooling.

## Validated scope (M125 checkpoint)

- Five registered text model architectures: `qwen4exp`, `museglimmer`, `gemma4`, `qwen35` and `mistral5`. Ten local model packs were exercised across earlier integrated checkpoints; this is not exhaustive compatibility.
- Native bounded OpenAI-style chat and ordinary incremental SSE. Qwen4 function tools: the tested model generated the actual function name and JSON arguments, then returned the expected answer after a synthetic tool result. Both non-stream and SSE tool-call responses passed actual GPU tests. The tools+stream lane **buffers the response for validation**, then sends one full arguments delta per call and a `tool_calls` finish; not token-by-token argument streaming. Unsupported tool choices are rejected. The other architectures remain plain-text paths.
- One explicitly selected GPU, one request at a time. Ordinary chat: 4,096 total tokens, up to 256 output tokens, bounded request sizes; separate raw benchmark mode: 66,661 context, 8,192 output cap. Long-context raw tests are not the same as unrestricted chat or retrieval accuracy.
- Native speculation and prompt planning are opt-in. Single-slot exact-prefix reuse is experimental, default **off**: continuous generation split across requests and same-read-path appended text were verified, but differing cold/warm prefill partition and precision can change some outputs. Do not treat cached output as universally bit-exact.

## Build

Requirements: Windows x64, NVIDIA Blackwell SM120, CUDA Toolkit 13.3, Visual Studio 2022/MSVC 14.44 and Windows SDK 10.0.26100.0 (tested versions), CMake/Ninja, Git, Python, LLVM clang/lld-link, Blood **0.0.21** and its matching standard store. Upstream native implementation pinned to **09a63c28966a905ba28752d74fd99a7ce970c961**. No model weights or generated binaries are included.

From this directory:

    powershell -File build.ps1 -BasaltRoot <basalt-checkout> -BloodExe <blood.exe> -BloodStdStore <matching-std-store> -LLVMRoot <llvm-bin>

Override -VsRoot, -MsvcRoot, -KitsRoot, -SdkVersion, -CudaRoot, -CMakeExe, -NinjaExe, -GitExe, -PythonExe and -Jobs as needed. The build makes an isolated upstream archive, compiles the native CMake closure and Blood frontend, runs host-only contract checks with devices hidden, and stages the DLL. It does not launch a live inference server. The build uses Python for source patching/tests; the native text serving process itself does not start Python.

Optional metadata checks can be supplied through BLOOD_M104_MUSE_PACK, BLOOD_M106_GEMMA_PACK_31B, BLOOD_M106_GEMMA_PACK_26B, BLOOD_M109_Q35_PACK and BLOOD_M109_M5_PACK. They do not download weights.

Stock baseline: `m86/build-v012.ps1 -BasaltRoot <basalt-checkout> -StockOnly` builds the pinned native baseline separately. A developer's current working tree, compiler caches and duplicate staging directories are not the runtime package.

## Local run and safety boundaries

The frontend binds to IPv4 **127.0.0.1** only (default 18770; override BLOOD_M89_PORT to an unused local port). Do not expose it to untrusted networks. It is an experimental, bounded local API, not a production replacement.

Mock mode (CUDA_VISIBLE_DEVICES=-1, no BLOOD_BB88_REAL_AUTH) uses synthetic host tokens, not inference:

    blood-basalt.exe <pack> 0 m89chat
    blood-basalt.exe <pack> 0 m89bench

Real mode requires explicit **BLOOD_BB88_REAL_AUTH=1**, BLOOD_GPU_UUID (full NVML UUID), BLOOD_GPU_PCI (full NVML domain:bus:device.function), BLOOD_GPU_INDEX (explicit host index), and CUDA_VISIBLE_DEVICES set to the same complete UUID. CUDA_PATH must point to the installed toolkit; BLOOD_BASALT_ROOT may point to pinned data/profile installation. The native gate verifies device identity, idleness and compute processes; no automatic fallback or forced takeover.

    blood-basalt.exe <pack> 0 m89real
    blood-basalt.exe <pack> 0 m89benchreal

The raw benchmark endpoint is separate from the ordinary text API. Keep the native bridge DLL beside the executable. CUDA driver/runtime libraries and the user's model packs are external prerequisites.

## Optional tuning

Defaults remain conservative. On the validated Qwen4 path, the tested stock-like performance profile used:

| Variable | Meaning |
|---|---|
| BLOOD_BB88_SPEC_MODE=1 | Native speculative draft/verify/commit |
| BLOOD_BB88_SPEC_WIDTH=5 | Requested draft width |
| BLOOD_BB88_ADAPTIVE=1 | Native adaptive draft window |
| BLOOD_BB88_PREFILL_MODE=1 | Read whole logical prefill span |
| BLOOD_M112_REQ_SAMPLING=1 | Stock-like greedy sampling request parameters |
| BLOOD_M116_STOCK_DRAFT_CAP=1 | Native draft return cap |
| BLOOD_M117_SPEC_GIVEN=1 | Preserve explicit speculative width before native normalization |
| BLOOD_M119_PREFILL_STOCK=1 | Native automatic prefill plan; higher pinned host RAM |
| BLOOD_M120_PREFIX_REUSE=1 | Experimental single-slot exact-prefix reuse for Qwen4; not used for the main speed comparison |

Do not enable all diagnostic switches in performance measurements. M121 corrects the committed-prefix boundary to exclude the last unconsumed emitted token. Other model families retain conservative routes.

## CPU-only validation

Run the portable mock and tokenizer/parser tests against your own built executable and compatible local Qwen4 pack, with GPU visibility disabled and no real-run authorization:

    python tests/verify_m123.py <built-exe> <local-qwen4-pack>
    python tests/verify_m124.py <built-exe> <local-qwen4-pack>
    python tests/verify_m125.py <built-exe> <local-qwen4-pack>

The native host contract covers 64 checks. Mock HTTP is not real inference; the parser and tokenizer tests exercise the same code path without GPU execution. Historical private machine logs and binary artifacts are intentionally not included.

## Matched real-device observations

RTX PRO 6000 Blackwell PCIe Gen4, 300 W, same existing Qwen4 NVFP4 weight pack, stock Basalt v0.12.0 as reference. Checkpoints and settings differ between rows; these are bounded tests, not universal performance claims.

| Measure | Result |
|---|---|
| M117 decode, three paired repeated runs | 13,824 generated token IDs and finishes exactly matched stock; 395.1 vs 444.5 t/s aggregate (88.9%) |
| M119 stock-like prefill, 16,676 actual prompt IDs, two opposite-order comparisons | 2.42x faster than M117; roughly 99% of stock prompt wall-time throughput |
| M119 66,617 actual prompt IDs | 3.536 s vs 6.904 s old Blood vs 3.365 s stock; one generated token and finish exact |
| Two consecutive 66,617-ID requests in one resident M119 engine | 64 generated IDs and finishes exact; prefill 3.429/2.905 s vs stock 3.288/2.897 s |
| M119 pinned memory tradeoff | stock-like prefill plan increases pinned host complement from about 1.92 to 9.76 GiB; GPU peak about 24 GiB, comparable to stock |
| M121/M122 exact-prefix experiment | uninterrupted vs split continuation 64 generated IDs exact; same short-read kernel path 32 IDs and first-row logits hashes exact; default mixed-path appended text can differ |
| M124/M125 real tool call | model generated a structured function call and accepted synthetic tool result in both non-stream and buffered SSE; normal plain-text SSE regression passed |

M125 tested Windows frontend EXE 827,904 bytes + native DLL 214,183,936 bytes (~205 MiB total). These are application-core files only, not a complete standalone installation. Matched minimal offline archives with identical CUDA dependencies/profiles were about 820 MiB stock / 804 MiB Blood uncompressed; extraction medians 2.45 / 2.43 seconds, excluding Python, vision, model weights and installation/network setup. No general speed, quality, memory or compile-time advantage over stock Basalt is claimed.

## Roadmap

1. Complete native service features: configurable long context, streaming tool support refinement, cancellation/recovery and request scheduling; verify actual agent workflows.
2. Native control plane: lifecycle, configuration and read-only monitoring; concurrent requests and multi-GPU with separately validated acceptance.
3. Vision and optional tooling; separate offline model conversion, tests and UI from runtime distribution where possible.
4. Retain mature upstream CUDA kernels and numerical implementation while prioritizing reliable upper-layer Blood ownership. Full feature parity, arbitrary sampling, vision, Linux and production soak are not established.

## Attribution

Basalt by Jesús Gulfo and contributors (MIT); Blood by Anomaly Co. Keep LICENSE and THIRD_PARTY_LICENSES, including Qwen4 tokenizer/template attributions. Model weights have their own licenses. This is an independent experiment, not endorsed by either upstream project.
