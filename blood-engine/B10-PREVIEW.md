# Blood Basalt v0.12.0-B.10 preview

B.10 extends the experimental Windows x64 / Blackwell source-only preview
from [B.9](B9-PREVIEW.md) with a bounded, stateless Qwen4 Responses tool
frontend. It reuses the checked native Qwen4 `m170cb` admission, token
markers, slot ownership and cancellation, existing native inference and
Basalt CUDA kernels. No binaries, weights, vendor libraries or private
artifacts are distributed.

## Bounded Responses contract

Supported tool scope is one declared flat non-strict function, greedy
text, `auto`, `none`, `required` and named choice. A client may resend a
completed `function_call` item with its matching `call_id` and text
`function_call_output` as stateless history. The engine validates the history,
schema and token controls before publishing a typed call; it does **not**
execute any external function. Tool arguments in SSE are buffered until
terminal native token validation, not live partial-argument streaming.
General tools, hosted tools, multiple/parallel calls, stateful responses,
reasoning output and Responses media are not established.

## Actual bounded Qwen4 Responses acceptance

The initial actual core run showed required JSON and named buffered SSE
(204 prompt + 18 completion tokens each), with the same native prompt
fingerprint and valid typed call; auto 195 + 27 also emitted a valid typed
call. None 46 + 98 emitted no call. A returned call ID was resent with
a synthetic text function output: both the Responses path and equivalent
Chat returned the same expected text (116 + 4), with matching native prompt
fingerprint, seed and first-token observation. No external tool executed.

The initial run's overall predicate failed (return code 1) and that result
is retained. It incorrectly compared the 116-token history under `none`
with the 204-token required-mode prompt, whose tool declaration was present.
The comparable none baseline had 46 prompt tokens; independently reviewed
same-mode native prompt and output observations matched.

A separate four-case remainder on the same exact package passed 9/9 checks
and its guard returned zero. Two malformed requests returned HTTP 400 with
unchanged empty request metrics and no native first-decode observed. This
establishes no admission observed, not proof of the absence of every internal
enqueue. Ordinary Chat and Responses SSE returned the same expected text
(32 prompt + 4 completion tokens). The Responses SSE had eleven events,
including three text deltas and a completed terminal event; no timing or
inter-delta interval proof is claimed. Both runs released the reserved GPU.

The combined scoped record includes ten actual cases (six initial plus four
remainder), not a rewritten all-green original run. Both real typed calls and
history follow-up are accepted for this bounded reasoning-off lane. Generated
raw output IDs are not exposed by these endpoints and are not asserted.
CPU-only fixtures cover additional failure/order/lifecycle cases. This release
does not add real cancellation, concurrent typed-tool throughput or other-family
acceptance beyond the prior release records.

## Exact local runtime provenance

The integration source `10603f045f8d01403cea48b4838ee3c2b247e316` is the
same native, frontend and media manifest identity. The audited incremental
native build completed 40/40 steps, 30 translation units recompiled and
897 unchanged units reused. CPU contract 52/52; controlled source wire
136, video 30 and Chat 15 checks. These are not real model inference.
The 24 allowlisted runtime files totaled 245,156,352 bytes (about 233.80 MiB),
excluding the manifest, shared external dependencies, weights and build/test
artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,581,504 | `4b86bb6df1a899a24d34f74e1aa98e9443c59115273030aa835b16e565a988e1` |
| `bb88_bridge.dll` | 236,638,208 | `d2ad237bfcb10d347fa1b216f3024d608cc18ec5887d0ad1eb3db0f6b09a40f0` |
| `blood_m193.dll` | 1,138,176 | `f5ce48be306e56576b0c0c841cc1ff2c356def10574d94d9d3eff29fdd035b05` |

For a fresh local build, use the [current-source quickstart](README.md#current-source-quickstart)
and [B.1 strict assembly procedure](B1-PREVIEW.md#reproducible-native-build-and-assembly).
Earlier Qwen4 Chat, serial image, predecoded-frame and transport acceptance,
and bounded Mistral5 evidence remain prior records, not a new full-suite GPU
retest. No speed, broad API or production-readiness claim is made.
