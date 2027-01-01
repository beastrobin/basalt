# Blood Basalt v0.12.0-B.18 preview

Integration source `8f0ac3dd89e5f3defce2adc261e4ee2d63f94549` follows [B.17](B17-PREVIEW.md) and
adds bounded Qwen4 CPU text utilities to both serial and concurrent chat
owners. Blood 0.0.30 and the Basalt v0.12.0 native C/C++/CUDA inference
substrate remain unchanged at the source level by this three-file app change. No binary,
weights, vendor libraries or private artifacts are distributed.

## Supported utility scope

All three endpoints are authenticated loopback HTTP POST requests, operate
on the already-owned tokenizer or ordinary plain-text prompt renderer, and
do not enqueue native model generation, mutate a session, or invoke media.

- `/tokenize`: JSON `content` string (up to 8,192 UTF-8 bytes, no embedded
  NUL), optional boolean `parse_special` (default true), returning `tokens`.
- `/detokenize`: JSON `tokens` list of up to 8,192 valid integer vocabulary
  IDs, including control tokens. Decoding joins token bytes before Unicode
  rendering (up to 1 MiB), returning `content`. Boolean, fractional and
  out-of-vocabulary values are rejected. Empty string/list inputs are valid.
- `/apply-template`: bounded nonempty plain string system/user/assistant
  messages, first system only, final user required, default-high or explicit
  thinking-off ordinary Qwen4 renderer, returning a `prompt` string. It
  refuses assistant history with any of Python's 29 leading/trailing
  whitespace characters rather than silently rendering different text. It
  also refuses assistant prefill, later system, empty/nonstring messages,
  tools, media, schema and unsupported reasoning options. Final rendered
  text is capped at 8,192 UTF-8 bytes.

The candidate rejects malformed JSON and UTF-8, unsupported fields, types
and excessive lengths with structured error responses; unsupported methods
are refused and authentication remains required. This is a constrained
plain-text subset, not all upstream utility semantics.

## Actual packaged CPU utility acceptance

The exact measured package passed 48/48 independent utility checks: both
normal `m170cb` (four-slot configured) and `m89chat` CPU mock routes each
matched 18 original stock CPU HTTP reference cases and passed six bounded
malformed-request refusals. Full tokenizer IDs, decoded text and rendered
plain prompts matched the stock reference for the supported cases. The
reference used the real Qwen4 tokenizer and bounded metadata/tokenizer
sections only, not loaded model weight tensors. No GPU or actual model
generation was used. Observed running/admission/busy/round state showed no
changes during the utility checks, and both mock owners were cleaned up.

Separate .30 app-controlled fixtures passed 1,080 checks: 392 native-owner
HTTP checks across Blood/C++ tokenizer paths, 188 separate C registry checks
and 500 Unicode boundary checks. In those fixtures the utility requests
were observed without generation admission and prior Chat/Anthropic/raw/
Responses controlled routes remained reusable. This is not a new real-model
generation or concurrency qualification. No full upstream API parity or
throughput claim is made.

## Exact local runtime provenance

The native, frontend and media manifests identify integration source
`8f0ac3dd89e5f3defce2adc261e4ee2d63f94549`. The exact measured assembled
package passed the separate 52/52 model-free CPU contract. The measured
24 allowlisted runtime files total 244,913,664 bytes (about 233.57 MiB),
excluding the manifest, external shared dependencies, model weights and
build/test artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,521,088 | `cd0574378de5da201d877eb8b494d500086244e8060f564fbcbdaad610659d20` |
| `bb88_bridge.dll` | 236,642,816 | `3a1c1ae159a60cf68b05a04b03d2fb90a459992a71711cf48832a460951e238d` |
| `blood_m193.dll` | 964,096 | `c434569ca9c2c644bc14caf90ccb94074eef8a0cfce59d41528d14b3d57b82be` |

These identify the measured local assembly, not distributed binaries or
promises of deterministic sizes. Use the [current-source quickstart](README.md#current-source-quickstart)
and [B.16 toolchain and gate limitations](B16-PREVIEW.md), keeping the held
combined numeric/graph opt-ins disabled. Formal same-card correctness and
performance qualification remains a separate phase.
