# Blood Basalt v0.12.0-B.5 preview

B.5 continues the [B.4](B4-PREVIEW.md) experimental Windows x64 / Blackwell
source-only preview. It integrates media host lifecycle, checked image
preprocessing and the corrected conditional direct-load schedule, while retaining
native C/C++ and Basalt CUDA numerical kernels. No binaries, model weights or
vendor runtime libraries are redistributed.

## Source and CPU evidence

- Media ownership/lifecycle (M328): checked initialization, cleanup, routing and
  ownership, including pipeline failure paths, buffer bounds and handle/session
  lifetime. Tests cover actual host owners and controlled failure paths.
- Alternate image preprocessing (M329/M171): checked host preprocessing and
  buffer contracts, with controlled owner and shim tests. The serial media
  path is separately accepted below; concurrent media is not established.
- Direct load (M315): this source incorporates the schedule-order correction
  identified in [B.4](B4-PREVIEW.md); the independent actual stock-owner CPU
  fixture passed 113,871 checks. The integrated/unified-memory hardware path
  was not available and is not hardware-validated. It remains an opt-in,
  disabled by default; leave it off on unvalidated configurations.
- Exact tested integration source:
  `dffa8e996993454959d82a6a11dae04b398875c4`. The native build on the accepted
  base completed audited incremental 44/44 steps, with 33 translation units
  recompiled and 893 unchanged units reused. The same-source final package
  passed 52/52 CPU contract checks and 22/22 model-free media checks, plus
  the controlled M328/M329/M315 owner fixtures and static assembly checks.

## Bounded actual serial Qwen4 image acceptance

The final packaged runtime ran isolated serial real Qwen4 image requests
with default M161 preprocessing (A) and alternate Blood M171 preprocessing
(B, `BLOOD_M171_BLOOD_PREPROCESS=1`). Both arms used the same model,
reserved GPU and request settings; this compares two preprocessing paths
within the hybrid runtime, not a complete stock-engine performance comparison.
Both passed 10/10 checks, with eight exact cross-arm comparisons and two
partial encoder checks:

- Red/blue image order and the reverse order were both answered correctly.
  Exact raw prompt and generated IDs, text, usage (175 prompt + 16 completion
  = 191 total) and stop finish matched in both arms. Image pad runs were 64/70
  and 70/64 respectively.
- Pre- and post-image plain-text requests also matched exact raw IDs.
- Actual encoder rows were 64/70, embedding width 2,048 and the combined
  blob 1,097,768 bytes; layout mix and the first eight float bit patterns
  matched. This is partial encoder evidence, not a comparison of all embedding
  bytes or proof of general numerical image equivalence.
- Default M161 patchify count was zero. Alternate M171 debug count was two
  and increased to six after chat; unrelated opt-in gates stayed dark.
  An over-capacity request returned HTTP 400 without additional encodes.
- Both arms completed guard checks and clean teardown returning the reserved
  card to its pre-run state.

The tested serial route is `m89real`. The separate `m170cb` Qwen4 text route
retains the bounded earlier [B.1](B1-PREVIEW.md) / [B.3](B3-PREVIEW.md) evidence
for four-way short text, cancellation/replacement, and one declared flat auto
function in JSON/SSE; B.5 is not a new full concurrent text or tool acceptance.
The concurrent Responses route is text-only. No general tools, long mixed
concurrency, concurrent image requests, video/audio, other-model media,
full embedding-byte equivalence, production stability or performance claims
are made. The earlier GLM and conditional family limits remain as documented.

## Current-source runtime

Follow the [current-source quickstart](README.md#current-source-quickstart)
and the [B.1 reproducible native build and strict assembly procedure](B1-PREVIEW.md#reproducible-native-build-and-assembly).
The native, frontend and media manifests identify the same tested source.
The final 24 allowlisted application runtime files totaled 245,040,640 bytes
(about 233.69 MiB), excluding the hash manifest, external shared dependencies,
weights, build and test artifacts. Local measured application artifact identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,475,520 | `009f9c9f6aaba35758476d251e5d93294d2a9346d7188e74ffc7beb3eef670d4` |
| `bb88_bridge.dll` | 236,631,552 | `6a00b5e535694bafa056add4aa200152898bb6b33f76a6755aa90a3453f76fad` |
| `blood_m193.dll` | 1,135,104 | `33947c826260a51afa1241524e3534eac95c16e77cf516b756f58e5fc73919b2` |

These identify the locally measured assembly, not downloadable runtime files
or a deterministic footprint promise. Use a separately reserved GPU and the
fail-closed device guard, keep untested gates disabled and do not substitute
this preview for a production backend without fresh local validation.
