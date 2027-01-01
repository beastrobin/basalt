# Blood Basalt v0.12.0-B.26 preview

B.26 follows [B.25](B25-PREVIEW.md) and extends the bounded CPU text
utilities from [B.24](B24-PREVIEW.md) to the registered Inkling2 serial
HTTP owner. Blood 0.0.30 and native Basalt v0.12.0 C/C++/CUDA inference
remain. This is a functional source preview, not a formal performance-qualified
release.

## Bounded Inkling2 utility contract

The registered tokenizer/template owner exposes the same bounded POST
`/tokenize`, `/detokenize`, `/apply-template`, `/v1/messages/count_tokens`
and `/v1/v1/messages/count_tokens` routes without calling generation or
slot admission. Raw utility limits remain 8,192 input bytes or token IDs
and at most 1 MiB decoded output, with the native CONTROL/USER_DEFINED
parse distinction.

Template utilities accept plain string histories of at most 16 messages,
with a final user turn and optional exact model alias. For `/apply-template`,
use explicit `reasoning_effort: "none"`, `enable_thinking: false`, or both.
Inkling2's none effort is level zero; it is not a prohibition on the
model's thinking markers. Count routes accept explicit
`thinking: {"type":"disabled"}` and optional plain system string, using
the same level-zero renderer. Rendered prompts are limited to 8,192 bytes.
Structured content, tools, media, assistant prefill, billing headers and
embedded control literals in histories are not established. Malformed and
out-of-scope requests are refused; method and authentication checks remain.

## Actual CPU package acceptance, no inference

The exact package was exercised over HTTP with captured actual tokenizer
tables and synthetic metadata-only fixtures containing no model weights.
The reference for the 57 Inkling2 positive cases is actual stock CPU HTTP
utility output from the registered tokenizer and renderer. All 57 selected
responses matched, including complete token lists, decoded text, rendered
prompts and counts as applicable. All 45 Inkling2 refusal checks passed.

The same package also matched the earlier stock utility results for 32 GLM
and 27 Flash-Next positive cases, giving 116 total exact positive comparisons.
[B.24](B24-PREVIEW.md)'s fixture and template-scope limitations remain.
Separate controlled candidate tests passed 164/164 and the exact package
passed 52/52 model-free CPU contract checks. Owned fixture processes exited,
ports were released and fixture/package identities remained unchanged.

No model weight loading, GPU inference, generation, native request
admission, full engine parity, performance or production readiness is
established by these utility tests. Earlier real model previews are not a
full new real-model retest.

## Exact local runtime provenance

Integration source is `a60c5335c4ec6845301d61f7b37fb5e76a5b2386`.
This is a source-provenanced split assembly: the fresh frontend identifies
that commit; unchanged native and media runtime files retain B.25's
measured source `b159fbeb24dfc857900d98edd05fa24b46dc3287`. All 23 reused
DLLs are byte-identical to the B.25 candidate. [B.25](B25-PREVIEW.md)'s
standalone-only corrected CLI comparator provenance is separate and remains
unchanged.

All 24 runtime files were checked; they total 245,435,904 bytes (about
234.07 MiB), excluding the manifest, external shared dependencies, weights
and build/test artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,942,464 | `2e7231316754dd074904a1c29d04851b574de8f0c22c9af90c94210e72ef00df` |
| `bb88_bridge.dll` | 236,743,680 | `c330ca82914716753615050ce5d7b0386cd2b8b88aa30e39bfe3a0ba0e7c67d5` |
| `blood_m193.dll` | 964,096 | `c434569ca9c2c644bc14caf90ccb94074eef8a0cfce59d41528d14b3d57b82be` |

These identify a measured local assembly, not distributed binaries or
promises of deterministic sizes. No binaries, weights, vendor libraries,
model tokenizer tables or private test artifacts are distributed. See the
[current-source quickstart](README.md#current-source-quickstart) and keep
[B.16](B16-PREVIEW.md)'s held combined numeric/graph opt-ins disabled.
Formal same-card correctness and performance qualification remains separate.
