# Blood Basalt Engine (experimental, Windows / Blackwell)

A small **Blood 0.0.21** HTTP/SSE frontend with a persistent native inference session, using the existing Basalt **v0.12.0** C/C++/CUDA engine. This is a hybrid implementation, not a rewrite of the GPU kernels into Blood. The native bridge loads the model once and keeps it resident, drives one greedy token at a time through the upstream Engine/Session, and exposes a bounded serial C ABI mailbox. The Blood frontend handles the loopback API, tokenizer integration, request validation, streaming and raw fixture requests.

This is an early experimental draft, not a drop-in replacement for Basalt. One model family (Qwen4-35B-A3B, compatible NVFP4 Basalt pack), one selected GPU, one request at a time. No tools, arbitrary sampling, full upstream scheduling/service parity, multi-GPU, or general model coverage. Normal chat context 4096 / max output 256; separate opt-in raw fixture mode context 66661 / max output 8192. The default spec=5 capacity is used one greedy row at a time; opt-in native speculative windows use the upstream draft/verify/commit path.

## Build

Requirements: Windows x64, NVIDIA Blackwell SM120, CUDA Toolkit 13.3, Visual Studio 2022/MSVC 14.44 and Windows SDK 10.0.26100.0 (tested versions), CMake/Ninja, Git, Python, LLVM clang/lld-link, Blood **0.0.21** and its matching standard store. Upstream Basalt source is pinned to **09a63c28966a905ba28752d74fd99a7ce970c961**, the v0.12.0 release commit. No model weights or generated binaries are in this source directory.

From this directory, pass installed tool paths explicitly (example placeholders):

    powershell -File build.ps1 -BasaltRoot <basalt-checkout> -BloodExe <blood.exe> -BloodStdStore <matching-std-store> -LLVMRoot <llvm-bin>

Override -VsRoot, -MsvcRoot, -KitsRoot, -SdkVersion, -CudaRoot, -CMakeExe, -NinjaExe, -GitExe, -PythonExe as needed. The build uses a fresh isolated upstream archive and upstream CMake source closure, with only a minimal dispatch hook and warm-serving declaration. No obsolete 0.9 reference engine is built. The staging directory and other artifacts under build/ are local and ignored. The command checks Blood's exact version, builds and runs the host-only 52-check native contract with devices hidden, verifies the DLL copy hash, and builds the Blood frontend plus pinned tokenizer adapter. It never starts an inference server.

Stock baseline builder: use m86/build-v012.ps1 -BasaltRoot <basalt-checkout> -StockOnly. This uses a separate pristine checkout of the same release commit and upstream targets basalt and basalt-bench, without the bridge patch.

## Local run and safety boundaries

The frontend binds to IPv4 **127.0.0.1** only, default port 18770 (override BLOOD_M89_PORT to an unused local port). It is not a remotely secured API. It must not be exposed to an untrusted network. The API accepts plain text chat and raw integer benchmark input only, with strict bounded sizes.

Mock mode, with CUDA_VISIBLE_DEVICES=-1 and no BLOOD_BB88_REAL_AUTH, uses synthetic host tokens, not real inference. The user-supplied compatible pack is only used for tokenizer metadata. Run:

    blood-basalt.exe <pack> 0 m89chat
    blood-basalt.exe <pack> 0 m89bench

Real mode requires explicit **BLOOD_BB88_REAL_AUTH=1**, BLOOD_GPU_UUID (full NVML GPU UUID), BLOOD_GPU_PCI (full NVML domain:bus:device.function), and BLOOD_GPU_INDEX (explicit host NVML index). Set CUDA_VISIBLE_DEVICES to that **exact same complete UUID** before process start. No default GPU, no automatic fallback. CUDA_PATH must point to the installed CUDA Toolkit, and BLOOD_BASALT_ROOT may point to the pinned upstream data/profile installation. A missing or mismatched configuration refuses the run before loading the native GPU-containing DLL; mock mode refuses to load that DLL unless CUDA_VISIBLE_DEVICES=-1. The native gate checks live NVML UUID, PCI and index, device idleness, compute processes and free memory before model load; then verifies the single CUDA-visible device's raw UUID bytes and PCI identity. Forced takeover is not supported. Close other workloads before launching. Run real mode only on a device you explicitly reserve:

    blood-basalt.exe <pack> 0 m89real
    blood-basalt.exe <pack> 0 m89benchreal

Use python tests/mock_http.py --exe <built-exe> --pack <local-pack> for the CPU-only mock HTTP and fail-closed configuration smoke. Keep the DLL beside the executable.

The C ABI, native C/C++/CUDA libraries, custom HTTP transport, host operating system and driver are trust boundaries; the Blood type system does not sandbox them. No claim is made that this implementation is safer or more stable than stock Basalt. Do not expose it publicly or replace a working production backend without fresh local validation.

## Optional tuning

The safe default is unchanged: one-row greedy decoding with fixed 1024-token logical prompt reads. All optimizations are explicit launch-time opt-ins:

| Environment variable | Effect |
|---|---|
| BLOOD_BB88_SPEC_MODE=1 | Use native speculative draft/verify/commit for supported Qwen4 packs. Default off. |
| BLOOD_BB88_SPEC_WIDTH=5 | Requested draft width, bounded by the native session; valid decimal 1–255, invalid values keep the default. |
| BLOOD_BB88_ADAPTIVE=1 | Use upstream DraftPolicy for the speculative window, only with speculative mode enabled. |
| BLOOD_BB88_PREFILL_MODE=1 | Read an entire logical prompt span in one native prefill call; upstream still internally splits the work into GPU subchunks. Default fixed split. |
| BLOOD_M89_EXPERT_CACHE | Optional positive expert-cache slot count; otherwise upstream adapts residency. Keep the setting identical for comparisons. |

The old six-counter ABI retains exactly 48 bytes; optional speculative counters use a separate four-int64 capacity-checked getter, and prompt-read counters a separate two-int64 getter. Short buffers are refused without writes. HTTP raw, chat JSON and SSE expose per-request draft and prefill counts. A mock mode count is synthetic, not a real draft acceptance rate.

## Packaging and CPU-only tests

The source includes the 52-check native host contract and mock HTTP smoke. They exercise precise window acceptance/budget/EOS rules, oversized/short ABI buffer canaries, fixed/adaptive synthetic draft arithmetic, logical prompt plans, cancellation, invalid inputs and authorization guards. These are host-only tests, not a measurement of actual GPU inference or long-context stability. The current packaged build completed a fresh native compilation, passed all 52 native contract checks, and passed the mock HTTP smoke in both default and opt-in modes, including raw, JSON chat and SSE counter verification. Unauthorized and unconfigured real launches and unmasked mock launches fail before native DLL loading.

For this Windows build the frontend executable is 402,944 bytes and the native bridge DLL is 195,185,664 bytes (195,588,608 bytes combined). This is the application binary footprint only and excludes the pack, profiles, driver, dynamic CUDA/cuBLAS libraries and operating system; it is not a claim about total deployment size.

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

Power averages include idle/startup; they are not energy measurements. Stock ready was 6.735 s; Blood internal load was 8.484 s, with different timing boundaries, so these are not a direct startup speed comparison. The packaged source changes the distribution, device configuration and optional tuning paths and must be re-tested before asserting parity. The native CUDA closure dominates program size: a small Blood executable alone is not a valid total software-size comparison.

## Previously tested prototype prompt-read optimization (not packaged parity)

Two matched repetitions of five raw fixtures on the same prior prototype executable, fixed logical-read mode versus opt-in large logical-read mode, had 10/10 exact paired token sequences and finish statuses (18,780 generated tokens compared). Median 16K prefill improved from 8,429 to 11,287 tokens/s, and 64K from 10,047 to 11,350 tokens/s. Peak VRAM was 22,900 MiB in both modes. These measurements describe that specific prototype, model and machine, rather than an overall speedup guarantee. The final packaged opt-in paths require a new real-GPU comparison.

## Attribution

Basalt, copyright 2026 Jesús Gulfo, MIT. See LICENSE and THIRD_PARTY_LICENSES, including the Apache-2.0 Qwen4 chat encoding attribution. Blood is developed by Anomaly Co; build it using the upstream Blood 0.0.21 toolchain. This experimental bridge is not an official Basalt or Blood project.
