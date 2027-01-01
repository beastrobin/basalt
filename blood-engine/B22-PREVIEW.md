# Blood Basalt v0.12.0-B.22 preview

B.22 follows [B.21](B21-PREVIEW.md) and adds bounded status, slot and
monitor-ledger ownership for the native-hosted text API. Blood 0.0.30 and
native Basalt v0.12.0 C/C++/CUDA inference remain. This is a functional
source preview, not a formal performance-qualified release.

## Bounded monitoring contract

The status and monitor endpoints expose bounded request metadata, admission
and slot progress, not prompt or generated content. The admitted record
ledger supports inspection and an authenticated clear operation. Clearing
finished records retains active entries until their terminal cleanup;
clearing is not a model-control or cancellation operation. The serial
owner explicitly identifies untracked Chat tools, images and video and
Responses tools and images; an absent record does not imply no work.
Only the tested route and fields are established, not complete upstream
monitoring compatibility. Keep the service on loopback.

## Actual bounded acceptance

The exact package passed a real Qwen4 concurrent-owner monitor test on a
separately reserved GPU. Observed progress for an active Chat request in
slot zero included 50 prompt tokens and generated counts 8, 14 and 21 in
the status/monitor/slot views. Its terminal usage was 50 + 192, length.
An ordinary Responses request returned 32 + 4, stop.

- Unauthenticated clear returned 401 without changing the ledger.
- During a streamed admitted request, authenticated clear retained the
  one active record. A subsequent TCP reset caused an actual cancellation
  increment of one, drained busy state to zero and emptied the cleared
  ledger after terminal cleanup.
- A replacement completed on the same slot with usage 32 + 4. The four
  actual admission events were unaffected by monitoring; final clear left
  an empty ledger.
- The reserved-device guard returned RC 0 without a recorded breach or
  timeout; allocated GPU memory returned to zero.

The exact source also passed 52 model-free CPU contract checks, 56 merged
HTTP checks and six family-mock checks. These are controlled CPU evidence,
not real serial GPU or all-family acceptance. This block does not establish
new throughput, real serial monitor parity, full stock HTTP compatibility,
or production readiness.

## Exact local runtime provenance

The native, frontend and media manifests identify integration source
`1784ea5f3e5e3321a657c8b52117f15c90dc93c5`. All 24 allowlisted runtime
files were independently checked; they total 245,216,256 bytes (about
233.86 MiB), excluding the manifest, external shared dependencies, model
weights and build/test artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,782,208 | `1622c4cebadea2c4347d625a597e6267fdaddd45ed52995a60763e306fd1d373` |
| `bb88_bridge.dll` | 236,684,288 | `caab649ff7d8ffcb00d8034fcc3b9f4306eabd83df55ab47d03c27cca4f1d4c8` |
| `blood_m193.dll` | 964,096 | `c434569ca9c2c644bc14caf90ccb94074eef8a0cfce59d41528d14b3d57b82be` |

These identify a measured local assembly, not distributed binaries or
promises of deterministic sizes. No binaries, weights, vendor libraries
or private test artifacts are distributed. See the [current-source quickstart](README.md#current-source-quickstart)
and keep [B.16](B16-PREVIEW.md)'s held combined numeric/graph opt-ins disabled.
Formal same-card correctness and performance qualification remains separate.
