# Blood Basalt v0.12.0-B.8 preview

B.8 extends the experimental Windows x64 / Blackwell source-only preview
from [B.7](B7-PREVIEW.md) with the serial lifecycle owners for Mistral5,
Muse and Gemma, and a checked Mistral5 single-device KV host-policy owner.
Native IO, C/C++ operations, device allocations and CUDA numerical kernels
remain native. New policy gates are explicit opt-ins, disabled by default.
No binaries, model weights, vendor libraries or private test artifacts are
distributed.

## Source and bounded host evidence

- Mistral5, Muse and Gemma: native serial request lifecycle around client
  connectivity, pre-enqueue refusal, output polling/drain, cancellation and
  error cleanup. Controlled CPU evidence covers the three family owners;
  no whole-family real inference parity or concurrency claim is made.
- Mistral5 KV owner: checked native snapshots and versioned host decisions for
  single-device cache/pressure planning, reclaim/loan/retry and trim state.
  Native allocation, state mutation and device work remain in place, with
  stock fallback; no rewrite of CUDA or TP2 ownership is claimed.
- Tested integration source `bfc07d64f2139737cabff376a0e8570b5a642b9c`.

## Actual bounded Mistral5 serial acceptance

On the exact assembled runtime, the real serial Mistral5 path was compared
with the checked host policy off (A) and on (B). Both passed 11/11 checks
(22 total). Four completed cases matched across arms in raw JSON token IDs,
usage (222 prompt + 24 completion tokens), content, finish and SSE parity.
Both performed a real ensure from physical position 0 to 221 and cache
bytes 0 to 146,800,640; the checked owner was reached twice in B and zero
times in A. These are real owner observations, not resource savings.

The actual nonstream cancellation occurred after two of 256 requested
tokens in both arms; visible SSE cancellation at 92 of 256 in both.
Both reported native cancellation and zero completed terminal records for
those canceled requests; exact replacement outputs followed on the same
mailbox without a restart. Reserved-device guards passed and GPU memory
was released.

## Native stock-style logical KV control (not physical trim)

A separate real same-stage native server A/B used the same Mistral5 model and
settings, with policy off/on. Both arms loaded 54,041,469,820 bytes of model
data and matched raw generated IDs, usage and length finish for the two
requests (512 + 8 and 22 + 8 tokens). Both showed actual mapped cache growth
from position 0 to 513 and bytes 0 to 148,897,792; A had zero checked calls,
B two. Subsequent actual logical trims reset positions 519 and 29 to zero,
while mapped bytes stayed at 148,897,792 in both arms. A remained at zero
checked calls; B advanced from 16 to 18 and from 34 to 36 respectively.

The original physical-release criterion failed in both arms (return code 1),
and those results are retained. The observed logical reset with retained
mapping matches the native two-slot idle policy that keeps its first extent.
This establishes the bounded logical-control A/B only, **not physical memory
release or a complete stock-server acceptance**. Both runs shut down the
native server gracefully and released their GPU memory. Extra memory
pressure/physical reclamation, full KV mode coverage and TP2 remain untested.
The native stock-style test executable is not distributed.


Earlier [B.7](B7-PREVIEW.md) Qwen4 transport, [B.6](B6-PREVIEW.md) bounded
single-flat-function tool choices, [B.3](B3-PREVIEW.md) short four-way text
and [B.5](B5-PREVIEW.md) serial image evidence remain prior acceptance records,
not a new full-suite GPU retest. Concurrent Responses is text-only. No broad
API, arbitrary tool schemas, real video/audio, long mixed requests,
performance or production-readiness claim is made.

## Exact local runtime provenance

The native, frontend and media manifests of the measured package identify the
same integration source `bfc07d64f2139737cabff376a0e8570b5a642b9c`. The package
is a strict same-source assembly. The audited native incremental build completed
44 steps (32 translation units compiled, 895 unchanged units reused). Controlled
CPU owner/fault evidence totaled 26,235 checks and six syntax checks; the final
packaged CPU contract passed 52/52. These do not imply real-model coverage of
all host modes. The package contains 24 allowlisted runtime files totaling
245,087,232 bytes (about 233.73 MiB), excluding the manifest, shared external
dependencies, weights and build/test artifacts.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,512,384 | `cf3a3a79b50a12eac46d54ddedc57303de2668250f5ea5b95107d67a064045c6` |
| `bb88_bridge.dll` | 236,638,208 | `4847d8d9ad9ff98ad2e5cad0acef2782a42b17e87975a8e580acde1377e01fc5` |
| `blood_m193.dll` | 1,138,176 | `f5ce48be306e56576b0c0c841cc1ff2c356def10574d94d9d3eff29fdd035b05` |

These identify the measured local assembly, not downloadable binaries or a
promise of deterministic sizes. For a fresh build, follow the
[current-source quickstart](README.md#current-source-quickstart) and
[B.1 strict assembly procedure](B1-PREVIEW.md#reproducible-native-build-and-assembly).
Keep untested gates disabled, reserve a separate idle GPU and use guarded
loopback-only inference. This preview is not a production replacement.
