# Blood Basalt v0.12.0-B.19 preview

Integration source `9b499c9e926c80ee27694e8675c291dd41e39651` follows
[B.18](B18-PREVIEW.md). It adds a bounded GLM5Next serial plain-text Chat
owner, using Blood 0.0.30 and retaining the native Basalt inference kernels
and cache implementation. No binaries, model weights, vendor libraries or
private test artifacts are distributed. This is not a performance-qualified
release.

## Bounded GLM5Next text owner and launch profile

The serial route handles one greedy plain-text `/v1/chat/completions`
request at a time, in JSON or SSE. Its dedicated stock-compatible tokenizer
and prompt renderer support the bounded plain message/history subset;
unsupported tools, media, schema and sampling parameters are refused.
The accepted launch profile is explicitly single-device/single-session,
context 2048 and output cap 256 with spec 0, fixed expert-cache and memory
reserves. Native GLM allocated cache extent owns the runtime admission
limit; stock option naming does not establish a different native cache
storage precision. Real profile admission refuses unsupported capacities,
draft, adaptive, shared and multi-slot settings rather than pretending
that the requested hardware arrangement is supported.

The first candidate startup refused a valid load because an unused generic
model-context sentinel was treated as the allocated GLM session's actual
context. The corrected source verifies the real typed `GlmSession` and its
allocated cache context, sequence count and nonempty storage before
publishing readiness. The isolated 44/44 controlled native-owner checks and
actual bridge syntax validation passed; these did not load a real model.

## Actual bounded GLM5Next acceptance

The corrected exact package was exercised on a separately reserved GPU. The
real native session reported a 2,048-token context, one sequence and
205,882,368 bytes of fixed native float32 cache storage. The stock-style
reference used the same source substrate (the immediately preceding
integration), with a native raw generation and original stock CPU text
parser; it was not pristine upstream stock HTTP.

Two real serial requests returned HTTP 200, with JSON and SSE separately.
The exact 14 input token IDs and all eight generated IDs exposed by JSON
matched the stock-style native reference. Actual SSE visible text, usage
(14 prompt + 8 completion = 22), length finish and `[DONE]` matched that
reference. Native logs confirmed both requests actually decoded eight tokens.
The reserved allocation was released and the owned process exited without
observed device-policy breach or timeout.

The original overall runner and guard returned **RC 1**, not a clean end-to-end
runner pass: after both real HTTP responses and native traces were saved,
the private recorder failed its atomic report rename with Windows access
denied (`WinError 5`). The original failed report and guard result are
retained. A separate offline check of the original saved response bytes,
native logs, reference and cleanup records verified the actual model/wire
comparisons described above. No rerun or reclassification of the original
runner result is asserted.

This is bounded real serial greedy text evidence for the tested GLM5Next
model and launch profile only. It does not qualify real RST, concurrent
inference, stochastic seed parity, tools, media, peer/TP, speculative
inference, full model-family or stock HTTP parity, or throughput. The
controlled native-owner correction (44/44 and actual bridge syntax) is
separate CPU evidence, not an additional real model acceptance.

## Exact local runtime provenance

The native, frontend and media manifests identify integration source
`9b499c9e926c80ee27694e8675c291dd41e39651`. The audited corrected incremental
native build completed 39 steps (30 recompiled units, 895 verified reused),
with strict source-matched assembly. The packaged model-free CPU contract
passed 52/52. The 24 allowlisted runtime files total 244,986,368 bytes
(about 233.64 MiB), excluding the manifest, external shared dependencies,
model weights and build/test artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,591,744 | `ece923c655b5bf89187e8c4b1715fd5f33fcd62dc4ffdb82d3392ba946429d82` |
| `bb88_bridge.dll` | 236,644,864 | `405f2a401a929f65428b7cd1c41850eba31c6a31b1d3e057353e4188652ecea9` |
| `blood_m193.dll` | 964,096 | `c434569ca9c2c644bc14caf90ccb94074eef8a0cfce59d41528d14b3d57b82be` |

These identify a measured local assembly, not distributed binaries or a
promise of deterministic sizes. See the [current-source quickstart](README.md#current-source-quickstart)
and retain [B.16](B16-PREVIEW.md)'s combined numeric/graph opt-in HOLD.
Use guarded loopback inference with a separately reserved GPU. Formal
same-card correctness and performance qualification remains a separate phase.
