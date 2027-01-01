# Blood Basalt v0.12.0-B.23 preview

B.23 follows [B.22](B22-PREVIEW.md) and adds bounded Inkling2 serial
plain-text Chat for the tested model-pack and memory-admission profile.
Blood 0.0.30 and native Basalt v0.12.0 C/C++/CUDA inference remain. This
is a functional source preview, not a formal performance-qualified release.

## Scoped Inkling2 host owner

The dedicated stock-derived tokenizer/template owner and native admission
profile support one serial greedy plain-text Chat request, with context 4096,
3,072 expert slots and requested speculation zero. The matching actual plan
was all-resident with no spill; the real load was 17,859,374,752 bytes and
the native generation window was one. This is specific to the tested pack
and plan, not a generic fit or memory-residency guarantee.

Raw token ID diagnostics require an explicit opt-in and configured API
authentication on the loopback JSON endpoint. They are off by default,
not part of the SSE result, and should remain disabled in normal usage.
The unauthenticated test returned 401 without exposing diagnostics. No
prompt, token arrays, generated text or reasoning content are published.

## Actual bounded acceptance

The exact package completed actual single-card JSON and SSE generation.
The reference was stock-style native raw generation followed by the original
CPU parser, not a pristine upstream stock HTTP response.

- In the explicitly authenticated JSON diagnostic, every one of the 20
  prompt and 35 generated IDs matched the raw reference. Visible text and
  reasoning matched the original parser, usage 20 + 35 = 55 with 28 reasoning
  tokens, and stop finish matched the EOS reference.
- The SSE response matched visible text, reasoning, usage and stop, with
  five events and `[DONE]`. This is buffered SSE; it does not establish
  live incremental generation or full SSE token-array parity.
- The reserved-device guard returned RC 0 without recorded alarms and
  allocated GPU memory returned to zero after exit.

Separate controlled CPU proof covered 43 planning checks and 16 wire
checks; the exact package passed 52/52 model-free CPU contracts. No real
concurrent operation, general tooling, vision, peer/TP, performance,
shared-engine support or production readiness is established. Earlier
preview tests are not a full new multi-model regression.

## Exact local runtime provenance

The native, frontend and media manifests identify integration source
`e519409bf3ef17664b6c7fe36b5e3e649297b569`. All 24 allowlisted runtime
files were checked; they total 245,303,808 bytes (about 233.94 MiB),
excluding the manifest, external shared dependencies, weights and build/test
artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,849,792 | `18ac5f1ea22a5ef1a113a68a1182efe431149eead60642d2e49658728a15c609` |
| `bb88_bridge.dll` | 236,704,256 | `f81dc04bd69e8cba21e8b98839923bc0a09bc76abd81f8e7d6c05740f331123b` |
| `blood_m193.dll` | 964,096 | `c434569ca9c2c644bc14caf90ccb94074eef8a0cfce59d41528d14b3d57b82be` |

These identify a measured local assembly, not distributed binaries or
promises of deterministic sizes. No binaries, weights, vendor libraries or
private test artifacts are distributed. See the [current-source quickstart](README.md#current-source-quickstart)
and keep [B.16](B16-PREVIEW.md)'s held combined numeric/graph opt-ins disabled.
Formal same-card correctness and performance qualification remains separate.
