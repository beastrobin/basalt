# Blood Basalt v0.12.0-B.29 source preview

B.29 follows [B.27](B27-PREVIEW.md) with CPU text utilities for the
registered ERNIE5.5 and DeepSeek4.1 owners. The tested application source is
`5f28a80e36addfe375037a3acd5615a9848b9ec1`. The CPU validation used one
Blood 0.0.30 frontend with the byte-verified B.27 native runtime.

Both owners expose bounded POST routes for `/tokenize`, `/detokenize`,
`/apply-template` and `/v1/messages/count_tokens`, including the count
alias `/v1/v1/messages/count_tokens`. The routes use each owner's tokenizer
and preserve its framing and template rules. Template input accepts bounded
plain-text history. DeepSeek4.1's template route requires an explicit
thinking-disabled request. The count routes require explicit disabled
thinking. Unsupported inputs receive an HTTP error.

## CPU validation

The same frontend was exercised through real loopback HTTP with
metadata-only fixtures. The ERNIE5.5 matrix passed 48 checks, and the
DeepSeek4.1 matrix passed 67. The checks cover tokenizer output, rendered
prompts, counts, refusal cases and owner lifecycle. The comparisons used
the stock CPU implementations and the independent stock template renderers;
the DeepSeek4.1 fixture used captured tokenizer tables and no weights.

Both keyed fixture boots refused unauthenticated requests. The successful
keyed-request check remains open: the configured Bearer request received
HTTP 401 in both fixture runs.

The archive contains tagged source. Runtime binaries, model packs and
private captures are excluded. This preview establishes CPU utility
behavior within the tested scope. Model generation, capacity,
GPU performance and production readiness remain outside that scope.
