# Blood Basalt Engine (experimental, Windows / Blackwell)

A small **Blood 0.0.21** HTTP/SSE frontend with a persistent native inference session, using the existing Basalt **v0.12.0** C/C++/CUDA engine. This is a hybrid implementation, not a rewrite of the GPU kernels into Blood. The native bridge loads the model once and keeps it resident, drives one greedy token at a time through the upstream Engine/Session, and exposes a bounded serial C ABI mailbox. The Blood frontend handles the loopback API, tokenizer integration, request validation, streaming and raw fixture requests.

This is an early experimental draft, not a drop-in replacement for Basalt. One model family (Qwen4-35B-A3B, compatible NVFP4 Basalt pack), one selected GPU, one request at a time. No tools, arbitrary sampling, full upstream speculative proposal pipeline, multi-GPU, or general model coverage. Normal chat context 4096 / max output 256; separate opt-in raw fixture mode context 66661 / max output 8192. Spec=5 is only native verifier capacity; the mailbox still emits one greedily selected token per step.

## Build

Requirements: Windows x64, NVIDIA Blackwell SM120, CUDA Toolkit 13.3, Visual Studio 2022/MSVC 14.44 and Windows SDK 10.0.26100.0 (tested versions), CMake/Ninja, Git, Python, LLVM clang/lld-link, Blood **0.0.21** and its matching standard store. Upstream Basalt source is pinned to **09a63c28966a905ba28752d74fd99a7ce970c961**, the v0.12.0 release commit. No model weights or generated binaries are in this source directory.

From this directory, pass installed tool paths explicitly (example placeholders):

    powershell -File build.ps1 -BasaltRoot <basalt-checkout> -BloodExe <blood.exe> -BloodStdStore <matching-std-store> -LLVMRoot <llvm-bin>

Override -VsRoot, -MsvcRoot, -KitsRoot, -SdkVersion, -CudaRoot, -CMakeExe, -NinjaExe, -GitExe, -PythonExe as needed. The build uses a fresh isolated upstream archive and upstream CMake source closure, with only a minimal dispatch hook and warm-serving declaration. No obsolete 0.9 reference engine is built. The staging directory and other artifacts under build/ are local and ignored. The command checks Blood's exact version, builds and runs the host-only 17-check native contract with devices hidden, verifies the DLL copy hash, and builds the Blood frontend plus pinned tokenizer adapter. It never starts an inference server.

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

## Packaged CPU smoke

The native-only frontend and the upstream-pinned native bridge built successfully from source. The native host contract passed 17/17 checks: serial requests, exact synthetic tokens, bounds and invalid IDs, cancellation, busy rejection, and joined release. The loopback mock HTTP smoke passed native and frontend missing-authorization/configuration refusals, health, exact synthetic raw IDs, invalid inputs, plain chat, rejection of sampling and SSE termination. The negative frontend cases refuse before loading the GPU-containing DLL. All these checks ran with CUDA hidden; none is real inference evidence.

For this Windows host build, the frontend executable was 397,312 bytes and the native DLL was 195,162,112 bytes (combined 195,559,424 bytes). This is the application binary footprint only; it excludes required external profile data, the model pack, NVIDIA driver, cuBLAS/runtime libraries and the operating system. It is not a full installed deployment-size or performance claim.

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

Power averages include idle/startup; they are not energy measurements. Stock ready was 6.735 s; Blood internal load was 8.484 s, with different timing boundaries, so these are not a direct startup speed comparison. The packaged source changes the distribution and device configuration and must be re-tested before asserting parity. The native CUDA closure dominates program size: a small Blood executable alone is not a valid total software-size comparison.

## Attribution

Basalt, copyright 2026 Jesús Gulfo, MIT. See LICENSE and THIRD_PARTY_LICENSES, including the Apache-2.0 Qwen4 chat encoding attribution. Blood is developed by Anomaly Co; build it using the upstream Blood 0.0.21 toolchain. This experimental bridge is not an official Basalt or Blood project.
