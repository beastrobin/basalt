# Blood Basalt v0.12.0-B.4 preview

B.4 continues the experimental **Windows x64/Blackwell source-only preview**
from [B.3](B3-PREVIEW.md). It focuses on model-family host decisions and checked
geometry/extent validation for GLM5Next and ERNIE55. Native C/C++ and CUDA
operations, device allocation, VMM and numerical kernels remain in their
existing layers. New Blood policy gates are explicit opt-ins, disabled by
default, with checked stock paths retained. No binaries, model weights or
vendor runtime libraries are redistributed.

## What changed and what was tested

- GLM5Next: MF57 pack/metadata decisions, MF58 adapter decisions, MF59
  prompt-MoE host planning, and the combined MF67–69 checked plan for metadata,
  indexer dispatch, MLP dispatch/width, projection shape, session bias/mask,
  prefill and save/restore guards. Actual pack JSON geometry and forward
  allocation preflight now check dimensions and extents before use.
- ERNIE55: MF60 session planning/size guards, MF61 DSpark host/pack preflight,
  MF65 per-card cache/scratch, bias/mask and hand-off decisions. MF66 is a
  native metadata validation correction, not a new Blood policy. These have
  bounded actual-owner CPU and ABI/fallback fixture evidence; an ERNIE real-model
  run has not been established by this release.
- The exact tested integration source is
  `5b005d7cda4848e631c0a2973950eb33305c3625`. The clean base native build
  completed 1,003/1,003 steps. The final trace-only update was built through
  audited incremental 42/42 steps, recompiling 32 translation units and
  reusing 894 unchanged units. Its graph had 941 compile rows, 2,440 tracked
  source inputs, 36 wrapper units and 42 consumer units. The exact packaged
  CPU checks passed 52/52, and separate family raw ABI checks passed 66/66.

## Bounded actual GLM5Next acceptance

An isolated real-model GLM5Next raw-text A/B run on the native stock-style
server used the same tested source, model, reserved GPU and parameters in both
arms, with the new family policy gates off (A) and on (B). All seven direct
comparisons matched, including the raw output token sequence and usage:
128 prompt + 8 completion = 136 total tokens, length finish, speculation off
and zero reused prompt tokens. Both arms loaded 90,097,343,864 bytes of model
data and used the same expert placement (160 of 288 per-layer expert homes on
the card, 128 in host RAM; about 43.35 GiB of expert GPU homes), and the same
179,274,752-byte cache at context 1,024. Both completed clean teardown.
These are configuration observations, not memory-saving or speed claims.

Actual numeric host-policy evidence from the native server:

| Policy | A (off) | B (on) | Scope |
|---|---:|---:|---|
| MF57 GLM pack host | 0 | 75 | Real owner path |
| MF58 GLM adapter host | 0 | 5 | Real owner path |
| MF59 GLM prompt-MoE host | 0 | 15 | Real owner decisions; one additional call during request |
| MF67–69 GLM host plan | 0 | 11,351 | Real owner decisions; 10,628 additional calls during request |
| MF60/MF61/MF65 ERNIE | 0 | 0 | Not reached, CPU-only evidence |

A nonzero count establishes only that the checked policy was reached, not that
every mode or whole owning subsystem is accepted, or that real prompt ring,
MMQ, MTP, full cache operations or all-family inference are established. This
native server executable is built privately for acceptance, not distributed
as part of the source or portable runtime. The tested raw path does not expand
the bounded frontend tool/API scope of B.1–B.3.

**Limits:** a prior GLM request asking for row log probabilities failed after
real load and prefill because the inherited native `row_logprobs` route is
not implemented. The successful raw A/B does not validate log probabilities,
long-context, media, MTP, prompt ring or other models. The earlier B.3 mixed-long
concurrency limitation remains. The older conditional M315 direct-load path
requires integrated/unified-memory hardware, was not exercised here, and a
schedule-order correctness defect has been identified in its opt-in path.
Leave that path disabled; a correction is being evaluated separately and is
not in this tested snapshot. Do not infer support on untested hardware.

## Reproducible local runtime scope

Use the [B.1](B1-PREVIEW.md) / [B.2](B2-PREVIEW.md) / [B.3](B3-PREVIEW.md)
source build, verified assembly and safety procedures. The final native,
frontend and media manifests identify the same tested source snapshot. Its
24 allowlisted application runtime files totaled 245,020,160 bytes (about
233.67 MiB), excluding the hash manifest, shared external dependencies,
model weights and build/test artifacts. The 2,467,328-byte frontend was
unchanged from B.3, SHA-256
`c8f5e53784271902c9eebb622ac5d20b126104bfb5da153bc23f4096ed83d5b4`;
the 236,628,992-byte native bridge had SHA-256
`7c41b69bf02f1f22039113a45cf8f74b73ea7c31df2136710c329b4fb0c7fb21`;
and the 1,149,440-byte Blood policy DLL had SHA-256
`695351befaefaea6c134da022f54eb0a2ba38c0e2709fd5bd8cf34b9ed95eab2`.
These identify the local measured assembly, not redistributed runtime files
or a promise of deterministic sizes.

No comparative performance, 95%-of-upstream-speed, all-family, complete
non-CUDA migration, multi-GPU or production-readiness claim is made. Keep
untested gates disabled; use a separately reserved GPU and fail-closed device
selection for further tests. Do not infer support beyond the bounded evidence.
