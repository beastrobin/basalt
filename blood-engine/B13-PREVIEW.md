# Blood Basalt v0.12.0-B.13 preview

B.13 continues the experimental Windows x64 / Blackwell source-only preview
from [B.12](B12-PREVIEW.md). It extends the bounded Qwen4 stateless Responses
function owner from [B.10](B10-PREVIEW.md) to grouped calls and replay. Native
model inference and Basalt C/C++/CUDA kernels are retained. No binaries,
weights, vendor libraries or private test artifacts are distributed. This is
a functional preview, not a formal performance-qualified release.

## Bounded grouped Responses owner

The native Qwen4 `m170cb` route validates one to four flat non-strict function
declarations, choice and the corresponding bounded call group. Actual
validated native token markers yield typed function items with unique call
IDs. The client can return one matching text `function_call_output` per
call; output history is canonicalized to call order independently of arrival
order. Incomplete/malformed groups are validated before emitting actionable
items. Tools and arguments are delivered as buffered typed JSON/SSE after
native token validation; this is not live partial-argument streaming or
external function execution. The bounded actual scope here is reasoning-off
and two calls, not every possible four-call group or general API compatibility.

## Actual bounded Qwen4 grouped acceptance

The exact package passed 9/9 actual real checks on a separately reserved
GPU, with policy gates disabled. Both declared flat functions were inert
fixture declarations; no external operation was performed.

- Required JSON returned two ordered typed calls, one for the expected city
  (Paris), the other for the expected color (BLUE), with unique call IDs.
  Usage was 269 prompt + 50 completion tokens; the actual native prompt
  fingerprint matched the stock prompt reference.
- Named-first buffered SSE returned two ordered typed calls with 276 prompt
  + 43 completion tokens, matching the stock prompt fingerprint. Eleven
  ordered typed/terminal events were observed.
- The returned call IDs were then used in real stateless input history with
  inert text results, in both canonical and reversed arrival order. Both
  returned identical expected text (`ZEBRA ORANGE`), the same completed
  status, 158 prompt + 6 completion tokens and native prompt fingerprint.
- The reserved-device guard passed and production was unchanged. Raw
  generated token arrays are not exposed by these endpoints, and are not
  asserted. The GPU test covers two calls, not four.

Earlier Qwen4 Chat tool-choice and transport acceptance [B.6](B6-PREVIEW.md),
[B.7](B7-PREVIEW.md), the real single-function Responses [B.10](B10-PREVIEW.md)
and predecoded-frame [B.9](B9-PREVIEW.md) records are not a full new GPU
retest. This release does not establish reasoning-enabled Responses calls,
strict/nested schemas, hosted tools, stored history, arbitrary media,
real four-call concurrency, new cancellation or timing/throughput parity.

## Exact local runtime provenance

The native, frontend and media manifests identify integration source
`263c244939cf16e910daef6be283542cfcfb094c`. The native build is audited
incremental with fresh media closure and ordinary same-source strict assembly.
The exact packaged CPU contract passed 52/52. Controlled grouped function
and parser regression evidence is CPU-only, not actual inference.

The final 24 allowlisted runtime files totaled 245,243,904 bytes (about
233.88 MiB), excluding the manifest, external shared dependencies, model
weights and build/test artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,638,336 | `6d673eb6b8a7265b00b2bf3ad95af1f3f20085df7ddad5832b3a0a1bb097c5de` |
| `bb88_bridge.dll` | 236,653,568 | `2d664cb09fcc86fbc00051c1bc84617ea9e522b14584b4d156bc12435487f270` |
| `blood_m193.dll` | 1,153,536 | `7736c08da9abf5ecdcc04c91d45e30e3fa1ec77b4f3b1237f6498eacff77a2bf` |

These identify the measured local assembly, not downloadable binaries or a
promise of deterministic sizes. See the [current-source quickstart](README.md#current-source-quickstart)
and [B.1 strict assembly procedure](B1-PREVIEW.md#reproducible-native-build-and-assembly).
Use guarded loopback-only inference with a separately reserved GPU and keep
untested host gates disabled. No throughput or production-readiness claim
is made; formal same-card correctness and performance qualification remain
a separate phase.
