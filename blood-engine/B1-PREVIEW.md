# Blood Basalt v0.12.0-B.1 preview candidate

This is an experimental **Windows x64/Blackwell source-only preview**. It
documents how to build and assemble the runtime locally; it does not distribute
executables or weights. It is not a complete upstream Basalt replacement or a
production-ready release. It preserves the existing CLI and desktop source and reuses upstream-derived CUDA
kernels. Blood-native host policy, transport, tokenizer/registry integration and
runtime glue are present; unvalidated host policy paths remain opt-in.

## What the native service exposes

The model family and selected server mode matter. An implemented and CPU-tested
HTTP contract is not evidence of real model quality, latency, or the ability to
load every upstream model. The following scope is deliberately bounded:

| Route or capability | Qwen4 `m170cb` concurrent | Qwen4 `m89chat` / `m89real` serial | Qwen35 `m89chat` / `m89real` family dispatch |
|---|---|---|---|
| OpenAI chat completions | Text, JSON/SSE per slot; bounded real text acceptance on the assembled package | Text, JSON/SSE; CPU fixtures | Text, JSON/SSE; CPU mock |
| OpenAI Responses | Text-only JSON/SSE per slot; bounded real text acceptance on the assembled package | Stateless text and bounded function-tool route, JSON/SSE; CPU fixture | Not exposed (404) |
| OpenAI chat tool calls | Strict preview: one declared flat function, one generated call; `auto` only; string/integer/boolean fields; CPU fixture plus one real-model matched stock function case | Legacy declared-function markup parser/renderer; CPU fixture, broader schema semantics not verified | Strict bounded flat single-function/call preview; nonstream only; CPU fixture |
| Tool-call streaming | Buffered until complete validated call, then structured SSE; ordinary text incremental | Legacy tool-bearing chat/Responses buffered, structured tail; CPU fixture | Tool-bearing requests not supported with streaming |
| Anthropic Messages / count_tokens | Not exposed | Not exposed | Bounded text-only JSON/SSE / token counts; CPU mock |
| Legacy OpenAI completions | Not exposed | Not exposed | Raw prompt, JSON/SSE via POST `/v1/completions`; `/v1/completions/stream` input sessions explicitly unsupported (501) |
| Tokenize / detokenize / apply-template | Not exposed | Not exposed | Native tokenizer utilities; CPU mock |
| Model discovery | Model list | Model list and detail | Model list only |
| Health / metrics | Exposed | Exposed | No successful health route (GET `/health` returns 405); metrics not exposed |
| Load/unload, pause/wake | Not exposed | Implemented on serial Qwen4 route; final package GPU acceptance not established | Not exposed |
| Media | Explicit route/capability checks | Explicit route/capability checks | Explicit video capability checks; no unverified inference claim |

The `m89chat`/`m89real` entry dispatches by the pack architecture: `qwen4exp`
uses the Qwen4 serial route, whereas `qwen35` uses the separate Qwen35 family
route. These are not interchangeable API surfaces. Other family-specific routes
(including Gemma/Muse) have bounded CPU mock acceptance; no claim is made that
the Qwen35 or Qwen4 serial routes apply to them.

For the new strict concurrent Qwen4 chat-tool preview and Qwen35 single-function
preview, nested/array schemas, multiple functions/calls, unsupported tool choices,
parallel calls and media combined with tools are not supported. Qwen35 permits
an explicit `parallel_tool_calls: false`; the concurrent Qwen4 preview refuses
that option entirely.
Qwen4 concurrent Responses does **not** accept tools. In the strict concurrent
preview, malformed actual tool-control output is an explicit error, not a
successful raw call; literal markup is not recognized as a generated call.
The Qwen4 serial lane uses its older markup parser/rendering contract instead;
its broader schema/multiple-call semantics are not validated by the new strict
fixture. Serial Responses permits function tools with `auto` or `none` choices,
not hosted tools or image/video parts. No claim of complete OpenAI/Anthropic
protocol parity or general coding-agent tool compatibility is made.

The tested source snapshot is `2aa77fcc7fb6e438ddedaa10a557d554d037bb9d`.
An earlier clean native build completed 975 steps and built 17 media modules
from `7d9ea49d94a0d35d45302f38feaf9597d7aeb3e7`. The final incremental native
build audited the changed inputs, recompiled the bridge and generated Git-stamp
translation units, rearchived and relinked. The frontend was freshly rebuilt
and was byte-identical, and every other runtime file remained unchanged.
The final assembled runtime passed 24 packaged Qwen35 CPU HTTP checks; the
unchanged media closure had passed 21 model-free media checks.
Source and model-free CPU checks cover JSON/SSE,
authentication, cancellation/handle ownership, route validation, native
concurrency fixtures, and tokenizer control IDs. The concurrent Qwen4
structured-output tests use a deterministic native CPU fixture on the actual
frontend consumer; the genuine small normal startup pack is Qwen35 metadata.
No tiny fixture is presented as a real Qwen4 checkpoint. The media builder's
numeric/ABI/route checks use generated buffers and model-free negative cases.
They do not demonstrate real image, audio or video inference.

In the concurrent Qwen4 lane, startup waits for actual native readiness before
opening the loopback listener. If readiness fails or times out, no listener is
opened. After startup, the health and model-list endpoints return HTTP 503
when native state is not loaded; model discovery then returns no loaded models.
The health response distinguishes real and mock modes. The readiness and timeout
checks are CPU acceptance, not a claim about load speed or all model families.

**Real GPU acceptance boundaries:** the exact assembled runtime from the tested
snapshot passed 16 bounded isolated real-model Qwen4 NVFP4 checks. Normal
startup reported a genuinely loaded model and `mock: false`; authentication
and multiple-function rejection were checked. Four simultaneous ordinary text
requests mixed chat and Responses JSON/SSE, with client cancellation and a
replacement request. All four completed outputs, usage, finish reasons and
exposed raw token IDs matched their serial references. Actual native tensor
batching reached width four (30 width-four passes out of 302 total passes).
Responses was ordinary text only, not Responses tools. Clean GPU teardown passed.

One declared flat function in the concurrent Qwen4 chat route produced the
same typed call as the stock reference in JSON and structured SSE, with 195
prompt tokens and 27 completion tokens. This establishes only that bounded
positive tool-call case, not general tool correctness, complex schemas,
multiple functions, mixed tool/text concurrency or agent compatibility.
The deterministic controlled CPU structured-call fixture remains a separate,
model-free check. Long-context, all-family coverage, real media inference,
all opt-in policies and comparative performance are not established. No claim of
95% of upstream speed, broad parity, or production readiness is made.

## Reproducible native build and assembly

Requirements: Windows x64, compatible NVIDIA driver/CUDA Toolkit 13.3
(Blackwell SM120), Visual Studio 2022 x64 developer shell, CMake/Ninja, Git,
Python 3.9+, LLVM clang/lld-link/llvm-readobj, Blood 0.0.21 and its matching
standard store. Native C/C++ and CUDA compiler discovery uses the x64 developer
shell; LLVM is used for Blood C ABI compilation. The pinned upstream commit
must be present in local Git history; do not use a shallow checkout missing it.
Tools are supplied by the user; there are no model downloads or GPU inference
in these commands. Use a clean, committed source checkout and distinct new
build directories. Set `BLOOD_STD_STORE` for the media build to the same store.

From the repository root in the developer shell (replace placeholders with
installed tool paths):

```powershell
powershell -File blood-engine/build-native-preview.ps1 `
  -BuildRoot blood-engine/build/native-check
```

Configure-only: produces and checks the native compile/link graph, no executable.
For a complete core bridge/frontend build:

```powershell
powershell -File blood-engine/build-native-preview.ps1 `
  -BuildRoot blood-engine/build/native-preview -BuildCpuArtifacts -BuildBridge `
  -BloodExe <blood.exe> -BloodStdStore <std-store> -LLVMRoot <llvm-root-or-bin>

$env:BLOOD_STD_STORE = '<std-store>'
powershell -File blood-engine/m279-stq-vision-merge/build-media-closure.ps1 `
  -OutputDir blood-engine/build/media-preview -BloodExe <blood.exe> -LlvmRoot <llvm-bin>
```

The first build creates the native bridge, host policy DLL, normalization DLL,
three media sidecars, and frontend. The frontend pre/post receipts check the
source snapshot, native library identities and PE route/import markers. The
second independently rebuilds 17 media libraries and the CPU pipeline/host
closure from source, including the legacy statistics alias backed by the
actual M263 encoder statistics. Both must be complete; no old DLL may substitute
for missing source or failed build. Build receipts and import libraries remain
under the build directories.

Assemble the portable **application runtime directory** from the fresh builds:

```powershell
python -B blood-engine/assemble-portable-preview.py `
  --native-build blood-engine/build/native-preview `
  --media-build blood-engine/build/media-preview `
  --output blood-engine/build/portable-preview `
  --llvm-readobj <llvm-bin>/llvm-readobj.exe
```

Assembly verifies manifests and exact source identity in Git, every required
artifact's SHA-256 and size, full media export proof, frontend pre/post receipts,
actual Windows x64 PE imports, and **byte-for-byte equality of all three
shared media DLLs plus their import libraries**. If independent builds produce
different shared binaries, assembly stops; use the same source/toolchain and
rebuild rather than substituting one for the other. The pipeline aliases must
also be identical. The output is a new directory; existing output is refused.
It contains only the frontend and required DLLs, with a path-free hash manifest.
The allowlisted application runtime consists of 24 files, excluding the hash
manifest, model weights, vendor runtime libraries and build/test artifacts.
The local manifest records exact sizes and SHA-256 identities. The above
source snapshot produced 244,796,928 bytes (about 233.46 MiB) of application
runtime, excluding the manifest itself. The 2,425,856-byte frontend has SHA-256
`7c744d45971b66415d1ee2baae0bc2ca5c34d9ca93afb95f9a9e06c2dd77e92f`; the
236,494,848-byte native bridge has SHA-256
`c63a70c208aa3777d7d136fda29de0797401d2e7091d2fde7ba38ef1267a409a`.
These identify that local assembly, not redistributed files or a guarantee of
deterministic binary size.
No import/static libraries, test executables, private source receipts, caches,
weights or stale binary are copied. Assembly does not launch executables.
The optional `--frontend-build` is solely for an explicitly linked newer
frontend-only snapshot with its own verified pre/post and identity receipts;
it refuses changes outside the frontend sources or mismatched shared import libraries. The embedded static tokenizer may be freshly rebuilt only from the same pinned source and unchanged adapter.
The ordinary clean same-commit build above does not require that option.

Portable here means the application files run from their assembled directory;
it **does not** mean a standalone offline installer. Windows system DLLs,
the supported Microsoft VC++ x64 redistributable, NVIDIA driver and compatible
CUDA runtime libraries (including dynamically loaded CUDA dependencies) must
be installed separately. An appropriate user-supplied model pack is required
for inference. Neither weights nor vendor runtime libraries are redistributed
by this assembler. The compiled runtime itself does not require Python/Blood
build tools; Python is used for build/assembly checks.

Public model-free CPU media acceptance:

```powershell
python -B blood-engine/m279-stq-vision-merge/sol_media_closure_cpu.py `
  --build blood-engine/build/media-preview --out blood-engine/build/media-test
```

This public subset uses generated numeric, metadata and image buffers only.
No private startup seam, weight file, hash-only test dependency, prior receipt,
or private benchmark is included in the release source.

## Release acceptance and safety

- Verify the newly assembled exact binaries with isolated CPU HTTP and media
  contract smoke, then an independently isolated actual GPU run. Assembly
  checks are not execution acceptance.
- Validate real output/usage, cancellation, cleanup and compatibility before
  wider use; same-model/same-settings speed and resource comparison with stock
  remain separate tests. Unverified routes or model families remain unsupported.
- Review public blobs and artifacts for credentials, paths, host identifiers,
  private tests and unintended binaries. Share only intended artifacts.
- No automatic publication or production replacement.

Use only an explicitly reserved GPU, complete GPU UUID/PCI/index configuration
and the exact same CUDA-visible UUID. Loopback is not a sandbox. No automatic
GPU fallback or production takeover is supported.
