# Blood Basalt v0.12.0-B.17 preview

B.17 extends the experimental Windows x64 / Blackwell source-only preview
from [B.16](B16-PREVIEW.md) with bounded Qwen4 Anthropic text Messages
(`/v1/messages`) and token counting (`/v1/messages/count_tokens`). The engine
retains Blood 0.0.30 and Basalt v0.12.0 native C/C++/CUDA inference. No
binaries, weights, vendor libraries or private test artifacts are distributed.
This is a functional preview, not a formal performance-qualified release.

## Bounded Anthropic text owner

The two Qwen4 chat owners accept bounded plain string/text-block messages,
including supported system/user/assistant history. The tokenizer preserves
stock text segment boundaries, assistant-history boundary whitespace,
Unicode and the stock billing-header normalization. A final assistant
prefill with thinking disabled follows the stock continuation rendering.
Token counting supports default-high and explicitly disabled thinking;
generation requires explicit `thinking.type=disabled`, greedy generation
and an explicit generation cap from 1 to 256. JSON and SSE are supported
within this subset. Tools, media, custom stop sequences, thinking-enabled
generation, arbitrary sampling, session state and general Anthropic API
coverage are not supported. Native per-turn cache attribution is not
exposed; whole prompt count is reported, not claimed cached billing parity.

## Actual bounded Qwen4 acceptance

The exact local package passed 17/17 actual checks on a separately reserved
GPU, compared with the supported stock v0.12.0 text route:

- Eight stock text-token counts matched exactly: default high (23), disabled
  (24), split text blocks (25) versus merged (24), system text (31), Unicode
  (31), billing-header normalization (53), and assistant prefill (27).
  No native admission was observed for count-only requests; observed
  metrics and busy state stayed unchanged/zero.
- Three actual generation comparisons matched output text, usage, finish
  reason and native prompt fingerprints: billing-header JSON, 53 + 9 tokens
  (`end_turn`); Unicode SSE, 31 + 20 (`end_turn`); assistant prefill,
  27 + 24 (`max_tokens`). Stock Unicode streaming emitted 56 typed events;
  the verified comparisons do not claim identical incremental chunk timing.
- A disconnect after visible output incremented native cancellation and
  returned busy state to zero; the same-slot replacement matched the stock
  billing-header case. The reserved-device guards passed and released their
  allocations.

An initial stock count (23) differed from a synthetic tokenizer CPU fixture
oracle (67). That was not a candidate defect or a candidate real pass: the
synthetic token vocabulary cannot predict a real model's token count. The
corrected actual-tokenizer reference independently matched stock Python and
native C++ tokenization on all eight real prompt vectors. The initial
oracle mismatch is retained rather than treated as real model parity.

Actual acceptance here is `m170cb` Qwen4 text only. The `m89` serial Messages
route was verified with controlled CPU native mocks, not real models. Raw
generated token arrays are not exposed by the HTTP endpoints and are not
asserted. No real thinking-enabled Messages generation, tools, other
families, cached usage attribution or performance claim is made. Prior
preview records are not a full new GPU retest.

## Exact local runtime provenance

The native, frontend and media manifests identify integration source
`ea25087df1b9e5534820abc2bc0347610a276120`. The measured audited incremental
native build completed 38 steps (29 recompiled units, 896 reused from the
verified closure), with fresh media closure and ordinary same-source strict
assembly. The exact packaged CPU contract passed 52/52. The exact Blood
0.0.30 app and controlled native mock checks passed 723/723, including raw
native prompt/suffix, mixed-route count and generation, prior forced
Responses and Chat. These are distinct from actual model acceptance.

The 24 allowlisted runtime files total 244,904,448 bytes (about
233.56 MiB), excluding the manifest, external shared dependencies, model
weights and build/test artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,511,872 | `81c543f48af56f6864c9a4d89e4e5ac30222d289ef6658d848c555e903534d39` |
| `bb88_bridge.dll` | 236,642,816 | `0cc1527cf309f331028693bc175a1702fbca46b825ff8d144fa24e3966688d28` |
| `blood_m193.dll` | 964,096 | `c434569ca9c2c644bc14caf90ccb94074eef8a0cfce59d41528d14b3d57b82be` |

These identify a measured local assembly, not distributed binaries or a
promise of deterministic sizes. See the [current-source quickstart](README.md#current-source-quickstart)
and [B.16 toolchain and gate limitations](B16-PREVIEW.md). Keep the held
combined numeric/graph opt-ins disabled. Use guarded loopback inference
only with an independently reserved GPU. Formal same-card correctness
and performance qualification remains a separate phase.
