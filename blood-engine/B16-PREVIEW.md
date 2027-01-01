# Blood Basalt v0.12.0-B.16 preview

B.16 updates the experimental Windows x64 / Blackwell source-only preview
from [B.15](B15-PREVIEW.md) to the Blood 0.0.30 toolchain and matching
standard store. It retains Basalt v0.12.0 native C/C++/CUDA inference and the
bounded API owners; this is a toolchain/ABI functional update, not a formal
performance-qualified release. No binaries, weights, vendor libraries or
private test artifacts are distributed.

## Build and ABI migration

The reviewed source moves the Blood native support libraries from hashed
entry symbols to stable generated dispatcher exports and explicit foreign
thread entry/leave and trap checks. The pre-existing C ABI entry points
remain available; bounded length/shape and runtime-status checks propagate
failure without treating partial callback results as success. The frontend
and native media source/manifest checks remain required. Do not combine
old Blood 0.0.21 runtime DLLs with a new 0.0.30 frontend.

The source build uses Blood **0.0.30** and its matching store, compatible
MSVC and LLVM, CMake/Ninja, Git, Python and CUDA Toolkit 13.3 on Windows x64.
Use the current-source procedure described in [B.1](B1-PREVIEW.md#reproducible-native-build-and-assembly),
substituting the installed 0.0.30 executable and matching store rather than
B.1's historical compiler version. Supply the same executable/store to
`build-native-preview.ps1` and `build-media-closure.ps1`, with fresh output
directories. The native build accepts `-ExternalBuildParent` for an existing
ordinary local parent, with a nonexistent direct child as `-BuildRoot`.
This is optional; source-local `blood-engine/build` remains supported.
Assemble with `assemble-portable-preview.py` and execute the model-free
checks before any guarded real inference. Do not mix stale build artifacts.

## Actual bounded Qwen4 text acceptance

The exact local package passed 18/18 actual text checks after the toolchain
update on a separately reserved GPU, with the tested host opt-ins disabled.
The prior native raw 28-token prompt and usage/stop/output controls matched.
The bounded B.14 named thinking case again returned one typed function call,
58-character thought, 266 + 41 usage with 13 reasoning tokens, and the
natural same-slot continuation prompt fingerprint. Four actual mixed-route
requests matched sequential reference responses on the same load, with
native width four observed in 30 rounds and busy state returned to zero.
The device guard passed and released the reserved allocation. No external
function was executed, and raw generated token arrays are not asserted for
these HTTP endpoints. This does not establish universal API/model parity.

## Actual paired Qwen4 M171 image and text acceptance

The measured Blood 0.0.21 control passed 10/10 actual checks and the exact
0.0.30 package passed 11/11 with M171 enabled and the twelve optional numeric
hooks plus graph hook disabled. The seven cross-version comparison fields
matched. Real forward and reversed two-image controls both produced exact
raw prompt/generated token IDs, text, usage (175 + 16) and stop status across
the versions; the visual pad sequences 64/70 and 70/64 reflected image order.
The actual debug encoder rows (64/70), embedding dimension 2048, blob size
1,097,768 bytes, sampled mix and first eight float bits matched. These are
sample fingerprints, **not** a comparison of every embedding byte.

Actual M171 patchify counters progressed from 0 to 2 to 6; malformed
request refusal (HTTP 400) and text before/after the image tests did not
cause extra image encodes. Both guards passed, reserved GPU allocations
were released and the exact package was unchanged. This is bounded real
Qwen4 serial image/text evidence with M171 only; it does not qualify the
combined optional numeric/graph gates, real concurrent media, codec/video
or other model families.

## Numeric and graph opt-in limitations

The model-free CPU encoder fixture performed 96 actual old/new and gate
configuration calls, all finite, nondegenerate and repeatable in their
controlled shapes. With the optional numeric/graph gates disabled, cross-
version native OFF outputs matched in all four fixture cases. The new
standalone table hook matched the native OFF outputs in those four cases,
eliminating one older measured table drift; that does not mean every old
and new table value is bit-identical. The isolated table ABI comparison
retains 4,242 differing floats out of 141,408, with maximum absolute delta
about 5.96e-8. Nine other numeric modules matched all 48 old/new controlled
cases each.

The combined optional numeric hooks remain **held**, not qualified by this
release. Both versions exceeded the predeclared numerical gate in two CPU
encoder fixture shapes; the new all-hooks results differ from native OFF
and from the old all-hooks arm. At 128x96 and 96x64 the new all-hooks vs OFF
maximum absolute differences were approximately 3.44e-4 and 6.19e-4;
relative L2 differences were approximately 4.53e-4 and 7.04e-4, respectively.
The optional graph hook adds no difference beyond the all-hooks combination
in this fixture but inherits its failure; individual attribution is not
established. Keep all of the following gates disabled (unset) for the
bounded accepted route:

`BLOOD_M263_LAYERNORM`, `BLOOD_M263_GELU`, `BLOOD_M263_SOFTMAX`,
`BLOOD_M263_ROPE_TABLE`, `BLOOD_M263_ROPE_ROTATION`, `BLOOD_M263_POS_INTERP`,
`BLOOD_M263_RESIDUAL`, `BLOOD_M263_MERGE`, `BLOOD_M263_LAYOUT`,
`BLOOD_M263_HEAD_SCATTER`, `BLOOD_M263_Q_GATHER`, `BLOOD_M263_QKV_BIAS`,
and `BLOOD_M244_GRAPH`.

No combined numeric/graph opt-in real-model or general image guarantee is
made. Other prior host opt-ins remain disabled unless separately qualified.

## Exact local runtime provenance

The native, frontend and media manifests identify integration source
`c6a1477ee73addd410c7da31206985fcb533b83c`. A complete fresh native build
passed all 995 build steps, with a fresh 17-library media closure and 22/22
model-free media checks. The exact assembled CPU contract passed 52/52.

The final 24 allowlisted runtime files total 244,865,024 bytes (about
233.52 MiB), excluding the manifest, external shared dependencies, model
weights and build/test artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,472,448 | `e3ab06545657e52da06bc37b901fdca108edca8afa597d3e8d8c92c23cc7c593` |
| `bb88_bridge.dll` | 236,642,816 | `4f465ce17eb4d9625f271c5761454d259fecf27f443b32838662d8e1a0eb6028` |
| `blood_m193.dll` | 964,096 | `c434569ca9c2c644bc14caf90ccb94074eef8a0cfce59d41528d14b3d57b82be` |

These identify the measured local assembly, not downloadable binaries or
promises of deterministic sizes. Use guarded loopback inference only and a
separately reserved GPU. This is not a throughput, broad performance or
production-readiness claim. Formal same-card correctness and performance
qualification remains a separate phase.
