# Blood Basalt v0.12.0-B.20 preview

B.20 follows [B.19](B19-PREVIEW.md) and adds bounded Qwen4 stateless
Responses inline-image input on the tested `m170cb` route. Blood 0.0.30
and the native Basalt v0.12.0 C/C++/CUDA kernels are retained. This source-only
functional preview distributes no binaries, weights, vendor libraries or
private test artifacts and is not a performance-qualified release.

## Bounded Responses image owner

The image path accepts exactly one user message containing one `input_text`
and one inline `input_image`, in either order, with bounded PNG/JPEG data
URL (`detail: auto` where supplied), explicit greedy temperature zero,
reasoning off and `max_output_tokens` 1–256. Optional ordinary instructions
are bounded; stored/background requests, tools, video, arbitrary file paths,
remote URLs and additional content parts are refused. Actual text prompt
length/context and image embedding record bounds are checked before native
admission. JSON and SSE use the stateless Responses output owner.

The default image encoder runs on the existing native device worker, using
the stock dynamic image encoder and preserving that worker's ownership.
This is not a CUDA kernel rewrite. A single bounded image may encode only
while the other slots are settled/idle; the image route returns a typed
busy refusal rather than starting competing image work. An explicitly
selected CPU sidecar (`BLOOD_Q4_RESPONSES_IMAGE_CPU=1`) is separate and is
not silently substituted for the default GPU path. It is not qualified as
stock-equivalent image inference by this preview. Mixed legacy scheduling
is excluded from the dynamic image worker's ownership contract.

## Actual bounded Qwen4 image acceptance

The corrected exact package passed the scoped actual stock comparison and
lifecycle checks on a separately reserved GPU. The three real comparison
requests matched stock visible output, usage, finish, native prompt
fingerprint and seed: red/text-first (104 prompt + 2 completion tokens),
blue/text-first (120 + 2), and blue/image-first streamed output (including
the leading space before `Blue`, nine typed SSE events). This is not a
comparison of every generated token ID, which these endpoints do not expose.

- An ordinary text peer was observed active; a competing inline image
  received HTTP 503 without an additional image decode. A fresh red request
  after the peer settled matched the stock reference.
- Disconnecting an image SSE request before its terminal event incremented
  native cancellation by one; busy state returned to zero and replacement
  on the same slot and worker matched the reference. The guard returned
  RC 0, with no recorded breach or timeout, and released the allocation.
  The tested package and model were unchanged.

An initial candidate comparison was not a pass: the CPU-side image encoder
produced a differing spaced-token result. The corrected default uses the
existing stock dynamic device-worker encoder, and the original failing
candidate evidence is retained. No claim is made that different image
encoders are interchangeable or numerically identical.

The actual proof is limited to the one-image idle-only `m170cb` path.
The serial path and additional malformed/geometry/lifecycle cases are
controlled CPU evidence, not real serial model or simultaneous image
encoding acceptance. No broad media, other-model, full stock API, generated
ID, performance or production-readiness claim is made.

## Exact local runtime provenance

The native, frontend and media manifests identify integration source
`ffc48d7cc44d870c14c2325424f1a793ce56c0c6`. The exact packaged model-free CPU
contract passed 52/52, with a separate controlled image/owner suite of 232
checks, not counted as actual-model tests. The 24 allowlisted runtime files
total 245,042,176 bytes (about 233.69 MiB), excluding the manifest, external
shared dependencies, model weights and build/test artifacts. Local measured
identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,635,264 | `e08d426c67a3494e63af0cf3ee1b8490c505907fa63bc5481df19ea09bff7f19` |
| `bb88_bridge.dll` | 236,657,152 | `01bebd3b4b690cb8ab2a9fe3b567439b1ac1e0915ab7b3393b89fec09d9806c5` |
| `blood_m193.dll` | 964,096 | `c434569ca9c2c644bc14caf90ccb94074eef8a0cfce59d41528d14b3d57b82be` |

These identify a measured local assembly, not distributed binaries or a
promise of deterministic sizes. See the [current-source quickstart](README.md#current-source-quickstart)
and [B.16](B16-PREVIEW.md)'s toolchain and combined numeric/graph opt-in HOLD.
Use guarded loopback inference with a separately reserved GPU. Formal
same-card correctness and performance qualification remains a separate phase.
