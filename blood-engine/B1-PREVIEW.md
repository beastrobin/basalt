# Blood Basalt native source candidate — B.1 preparation

This is a **source-only local staging checkpoint**, not a published B.1 release.
It preserves the existing CLI and desktop source and keeps the CUDA kernels
upstream-derived. The experimental Blood-native host policy, request transport,
tokenizer/registry integration and runtime glue now have a source-built native
CMake bridge. New policy paths remain explicitly opt-in.

## Evidence and scope

The preceding native candidate completed a fresh Windows x64/Blackwell build
(968/968 build actions), and a bounded real Qwen4 NVFP4 greedy correctness test
on one isolated GPU: two concurrent short requests, 16 generated tokens each,
with raw IDs, output, usage and finish reasons matching between the default
and selected policy arms. Ten of the selected host policies recorded actual
execution; the other selected policies did not fire in that fixture.
This is implementation-level evidence, **not** validation of a newly rebuilt
public package, long-context stability, full architecture support, or speed
relative to upstream. The 95% upstream performance target is not yet claimed.

## Reproducible native build preparation

Requirements: Windows x64, NVIDIA CUDA Toolkit 13.3 / Blackwell SM120, a Visual
Studio 2022 x64 developer shell, CMake/Ninja, Git, Python, LLVM clang/lld-link,
Blood 0.0.21 and its matching standard store. Native C/C++ and CUDA Toolkit 13.3 executables are explicitly selected from the Visual Studio developer shell. NVCC uses the verified developer-shell MSVC host compiler. LLVM is used for Blood C ABI compilation only. Supply installed tool locations (LLVMRoot may be the installation root or its bin directory);
no model download and no GPU inference occurs during compilation. The pinned upstream commit must be present in the local Git history (do not use a shallow checkout missing it).

From the repository root:

    powershell -File blood-engine/build-native-preview.ps1 -BuildRoot blood-engine/build/native-check

This **configure-only** command creates a new build tree and verifies actual
native compile/link graph and source identity. It does not build an executable.

To build the core CPU-side artifacts and frontend, use a different fresh
build directory and pass the installed tool paths:

    powershell -File blood-engine/build-native-preview.ps1 -BuildRoot blood-engine/build/native-cpu -BuildCpuArtifacts -BloodExe <blood.exe> -BloodStdStore <std-store> -LLVMRoot <llvm-bin>

The script is intended to regenerate the Blood policy DLL, layer-normalization
DLL, three media planning sidecars and Blood frontend; the two-pass ABI
entry-symbol checks must succeed. The frontend pre/post receipts verify the exact package and source snapshot, native library identities, and the compiled PE route/import markers; they are not a substitute for runtime tests. Add -BuildBridge to also compile the native
bridge from the new source tree; it may take several minutes. All artifacts and
receipts remain under the ignored build directory. The media source closure is staged separately. From an x64 developer shell with
the same matching Blood standard store, the source-only media builder is:

    powershell -File blood-engine/m279-stq-vision-merge/build-media-closure.ps1 -OutputDir blood-engine/build/media-check -BloodExe <blood.exe> -LlvmRoot <llvm-bin>

It rebuilds 17 media modules and CPU pipeline/host artifacts from sources,
including the original host-op ABI wrappers, and records an artifact manifest.
The legacy statistics alias reads the actual M263 encoder statistics. The
combined package and updated service-layer compatibility are not yet validated;
do not claim media capability from the presence of separate source modules.
No previous DLL is copied in as a substitute. The public model-free CPU acceptance uses only generated numeric, metadata and
image buffers:

    python blood-engine/m279-stq-vision-merge/sol_media_closure_cpu.py --build blood-engine/build/media-check --out blood-engine/build/media-test

Tokenizer-only-pack rejection and service-union HTTP acceptance are omitted
from this public test subset until there is a reproducible fixture recipe.
No private fixture, hash-only test dependency or media weights are shipped.

## Remaining release gates

- Reconcile the latest corrected service-layer frontend and its complete
  source provenance; freeze that exact source before packaging.
- Fresh combined build of every runtime dependency, including the legacy media pipeline
  if that route is included or exposed. Until then this is not a complete
  runnable media package.
- CPU-only contract/HTTP smoke from the exact newly built package.
- Independently isolated real-GPU packaged smoke on the exact newly built
  binaries, with actual output/usage comparison and clean teardown.
- Review every newly added public blob, commit and artifact for credentials,
  private paths, host identifiers, local test material and unintended binaries.
- No automatic publication or production replacement.

Runtime notes: use only an explicitly reserved GPU, complete GPU UUID/PCI/index
configuration and the exact same CUDA-visible UUID. The loopback interface is
not a sandbox. No automatic GPU fallback or production takeover is supported.
