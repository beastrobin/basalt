# Blood Basalt v0.12.0-B.12 preview

B.12 continues the experimental Windows x64 / Blackwell source-only preview
from [B.11](B11-PREVIEW.md). It adds a checked whole-buffered-batch FileReads
host-policy owner. Native file handles, OS read operations, worker thread,
completion publication, locks and condition variables remain native, as do
C/C++ device operations and Basalt CUDA kernels. New policy gates are explicit
opt-ins, disabled by default. No binaries, model weights, vendor libraries or
private test artifacts are distributed. This is a functional preview.

## Controlled actual native IO acceptance

The new owner consumes a checked versioned batch plan for ordered buffer
spans, zero-byte completions, invalid span rejection and read/continue
behavior. The worker executes native reads and publishes the actual results;
a separate checked finish plan aggregates those results. If the finish ABI
fails, the already observed stock aggregate is used without rerunning IO or
publishing completions a second time. The direct-read owner is unchanged.

The current controlled CPU suite passed 1,016/1,016 checks (26 raw ABI plus
30 arms of 33 checks). Tests used actual native file descriptors, worker and
`pread_all`, with exact ordered IO, verified bytes and guards, partial EOF,
continuation after failure, overlapping destination order, zero/invalid spans,
reuse and oversized batch fallback. Default-off, missing and malformed ABI
fallbacks were exercised. To reach the whole-buffered branch on Windows, a
private test-only seam selected the existing path-open branch with a deliberately
missing fixture path, causing an actual OS `CreateFileW` failure while the
already opened fixture descriptor remained readable. Natural `ReOpenFile`
failure was not observed. The seam and private fixtures are not in the release
source. This is actual controlled native IO evidence, not a real model load
triggering the new policy.

## Normal actual Qwen4 model regression (owner not fired)

The exact packaged normal `m170cb` route ran the same real model on a separate
reserved card, with all policy gates off in A and only the new whole-buffered
policy on in B. Both arms passed six actual checks (12 total), plus five
cross-arm comparisons. English (32 prompt + 4 completion) and CJK (29 + 3)
short requests matched raw prompt/generated token IDs, text, usage and finish,
and the observed native prompt fingerprint, first token and position.

Both arms recorded **zero** new buffered-plan calls and **zero** finish calls.
The new owner was **not fired** on this normal real-model regression; no
artificial file error was introduced. This establishes ordinary real-model
smoke correctness only, not natural buffered fallback or actual policy
consumption during model inference. Both reserved-device guards passed and
released their test GPU memory.

## Exact local runtime provenance

The native, frontend and media manifests identify the same exact integration
source `2a2eb965e75d4b76bf1e6df1afd890417f605f23`. The audited incremental
native build completed 87/87 steps, with 76 translation units recompiled
and 854 unchanged units reused. The canonical generated header matched all
156 exports exactly; the final packaged CPU contract passed 52/52.

The final 24 allowlisted runtime files totaled 245,187,072 bytes (about
233.83 MiB), excluding the manifest, external shared dependencies, weights
and build/test artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,581,504 | `4b86bb6df1a899a24d34f74e1aa98e9443c59115273030aa835b16e565a988e1` |
| `bb88_bridge.dll` | 236,653,568 | `ec033693ceb7f8ec72f6bb79f4c6d1a71654af7009b257b5f5cd80add53e5b91` |
| `blood_m193.dll` | 1,153,536 | `7736c08da9abf5ecdcc04c91d45e30e3fa1ec77b4f3b1237f6498eacff77a2bf` |

These identify the measured local assembly, not downloadable binaries or a
promise of deterministic sizes. Follow the [current-source quickstart](README.md#current-source-quickstart)
and [B.1 strict assembly procedure](B1-PREVIEW.md#reproducible-native-build-and-assembly).
Keep untested gates disabled; use guarded loopback-only inference and a
separately reserved GPU. Earlier model, media, tool and host-owner acceptance
remain prior records, not a full new GPU retest. No whole-model fallback,
comparative throughput, >=95%-of-upstream performance or production readiness
is claimed. Formal performance qualification remains a separate phase.
