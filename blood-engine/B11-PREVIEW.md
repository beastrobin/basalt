# Blood Basalt v0.12.0-B.11 preview

B.11 continues the experimental Windows x64 / Blackwell source-only preview
from [B.10](B10-PREVIEW.md). It adds checked GLM5Next expert-ring row/launch
planning and forward-state host decisions, with native C/C++ and CUDA device
operations intact. New gates are explicit opt-ins, disabled by default.
No binaries, weights, vendor libraries or private artifacts are distributed.
This is a functional preview, not a formal performance-qualified release.

## Bounded host-owner evidence

- The prompt expert-ring owner consumes a checked plan for the ordered row
  map, peer expert list, active slot map and launch bounds/descriptors. Native
  allocation, staging, copies, events, peer operations and numerical products
  remain in their original layer. Capacity arithmetic is checked, not a
  migration of the full device ring lifecycle.
- The recurrent forward-state owner handles checked host transitions around
  window admission/rollback and KDA/MTP checkpoint state. Native state
  copying and numerical recurrence remain native.
- Actual extracted host ring tests compared 1,200 cases with stock (1,156
  valid, 44 failures), independently of the full model. Enabled owner calls
  were observed; off/missing-library paths retained stock results. Controlled
  recurrent owner tests covered 17,249 checks per primary test arm (four
  arms), with separate malformed-return/fallback and syntax coverage, and
  26 raw ABI checks. These are CPU/controlled owner evidence, not inference.

## Actual bounded single-card GLM5Next acceptance

The exact source was exercised with the native stock-style server, same model
and one reserved GPU in both arms, new ring and forward-state policy gates off
(A) and on (B). All eight cross-arm checks matched; A passed six checks and
B seven. Both loaded 92,720,881,016 bytes of model data with context 2,048,
160 main and 16 draft expert slots, and speculation setting 2.

- Actual 1,025 prompt + 8 completion = 1,033 total tokens matched raw generated
  IDs and length finish exactly. Actual MTP offered four drafts and accepted
  four in each arm; reused prompt tokens were zero.
- A recorded zero new owner calls. B's ring owner advanced from zero to 42
  calls. Its forward-state owner advanced from one at ready to nine after the
  request (eight additional calls). Unrelated policy gates stayed disabled.
- Both reserved-device guards passed and the card's test memory was released.
  The native stock-style test executable is not distributed.

This establishes actual consumption of the ring host owner and the aggregate
forward-state owner on this bounded single-card route, with actual MTP draft
behavior. It does not establish which individual checkpoint/rollback modes
ran, full numerical recurrence equivalence, peer-card/TP behavior, row log
probabilities (the earlier native GLM route remains unsupported), wider
contexts, multi-user service parity or comparative throughput. The narrower
[B.4](B4-PREVIEW.md) GLM raw acceptance and other earlier previews remain
historical records rather than a new full-suite real retest.

## Exact local runtime provenance

The native, frontend and media manifests identify the exact integration source
`b5ffaae5d43602fccf82006b0d2efe0aed2be31f`. The audited native incremental
build completed 166 steps with 154 translation units recompiled and 775
unchanged units reused. The original canonical generated-header ordering
check failed; an independent check matched all 153 names, establishing the
order-only discrepancy. That prior result is retained, not represented as
an all-green initial run. The exact final packaged CPU contract passed 52/52.

The final 24 allowlisted application runtime files totaled 245,177,856 bytes
(about 233.82 MiB), excluding the manifest, external shared dependencies,
weights and build/test artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,581,504 | `4b86bb6df1a899a24d34f74e1aa98e9443c59115273030aa835b16e565a988e1` |
| `bb88_bridge.dll` | 236,648,448 | `afb89fec749ec11a3b81b1c3f189b1d1b2ae3d2c7d14389297205c0d3ebfc907` |
| `blood_m193.dll` | 1,149,440 | `937cba4eb3dc3b88ff8911486fea9cf6ecd5380354f8598566b9f11dc056fafd` |

These identify the measured local assembly, not downloadable runtime files
or a deterministic-size promise. Follow the [current-source quickstart](README.md#current-source-quickstart)
and [B.1 strict assembly procedure](B1-PREVIEW.md#reproducible-native-build-and-assembly).
Keep untested gates disabled, use guarded loopback-only inference and reserve
a separate GPU. A formal release remains subject to a separate performance
phase with correctness and the same-card upstream throughput target of at
least 95%; this preview makes no claim that target has been reached.
