# Blood Basalt v0.12.0-B.25 preview

B.25 follows [B.24](B24-PREVIEW.md) and adds bounded DeepSeek4.1
serial plain-text Chat and a guarded native memory-planning profile for
the tested model pack. Blood 0.0.30 and native Basalt v0.12.0 C/C++/CUDA
inference remain. This is a functional source preview, not a formal
performance-qualified release.

## Bounded DeepSeek4.1 host owner and admission

The dedicated tokenizer/template owner supports one serial greedy plain-text
Chat request in JSON or SSE, with explicit thinking off, context 2048,
FP16 KV and requested speculation zero. Real opening requires the checked
pack/profile and live native planner; the actual tested host-RAM tier plan
was 5,120 GPU and 10,240 RAM expert homes, no file spill, peer homes or
copies. Actual full-load bytes were 138,942,638,528. The direct PLE path
and source-derived ranking profile were used. This is a partial-RAM plan,
not a claim that the full model fits on one card or that other packs fit.

## Actual bounded acceptance and retained shutdown limitation

The exact candidate package completed actual single-card plain-text JSON
and SSE requests. The independent reference was actual stock-style native
raw generation followed by the original CPU parser, not pristine upstream
HTTP.

- The candidate JSON result exposed all 18 prompt and eight generated IDs;
  these exactly matched the completed native reference. Visible text,
  usage (18 + 8 = 26) and length finish matched the reference parser.
- The actual SSE response matched visible text, usage and finish with 11
  events and `[DONE]`. No SSE raw-ID or live token-interval parity claim
  is made. Both native candidate requests reached terminal state.
- An unauthorized request returned 401. The candidate reserved-device
  guard returned RC 0 with no recorded alarms or timeout, the owned process
  exited, its port was released, and sampled GPU memory returned to baseline.
  No graceful HTTP shutdown endpoint or immediate host-memory recovery is
  claimed.

The original stock-style runner remains **FAILED** (guard RC 1): after
recording all eight generated IDs and the complete native terminal record,
its exit wait timed out following `QUIT`. The owned process was terminated,
with no recorded guard breach and the reserved GPU returned to baseline.
The complete generation evidence was independently checked separately; the
failed shutdown is not relabelled and graceful stock exit is not established.
Only the generation evidence is used in the comparison above.

Separate model-free CPU evidence comprises 52 package contract checks and
14 synthetic/no-weight checks, plus controlled suites of 71, 99 and 21
checks. No real tools, media, concurrent requests, other packs, multi-card
fit, throughput or production readiness is established by this block.

## Exact local runtime and separate comparator provenance

The measured candidate package's native, frontend and media manifests
identify integration source `b159fbeb24dfc857900d98edd05fa24b46dc3287`.
The source preview also contains a narrow standalone-only Windows compile
correction at `82fe173bb4d62128b9fc0851692c5079d824c871`. It affects a
single CLI expression, not the measured runtime package; all other tracked
entries are unchanged. The fresh standalone comparator used corrected CLI
source 82fe and previously audited common native objects and build stamp
from b159, with the same 23 DLLs as the measured candidate. Its 12 standalone
build commands passed and its exact local executable SHA-256 is
`289696165ac01ed270b7202d2bb2c853247624996b775bda4bc98f08f14d86af`.
A whole-package rebuild from the corrected CLI commit is not claimed.

All 24 candidate runtime files were checked; they total 245,426,688 bytes
(about 234.06 MiB), excluding the manifest, external shared dependencies,
weights and build/test artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,933,248 | `fb61ab757db20f366f542194a2d22920a276d20bbe9cbb45267a6ec3561c108f` |
| `bb88_bridge.dll` | 236,743,680 | `c330ca82914716753615050ce5d7b0386cd2b8b88aa30e39bfe3a0ba0e7c67d5` |
| `blood_m193.dll` | 964,096 | `c434569ca9c2c644bc14caf90ccb94074eef8a0cfce59d41528d14b3d57b82be` |

These identify measured local assemblies, not distributed binaries or
promises of deterministic sizes. No binaries, weights, vendor libraries or
private test artifacts are distributed. See the [current-source quickstart](README.md#current-source-quickstart)
and keep [B.16](B16-PREVIEW.md)'s held combined numeric/graph opt-ins disabled.
Formal same-card correctness and performance qualification remains separate.
