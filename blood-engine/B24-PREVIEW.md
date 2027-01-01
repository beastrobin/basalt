# Blood Basalt v0.12.0-B.24 preview

B.24 follows [B.23](B23-PREVIEW.md) and adds bounded GLM5Next and Qwen3.8
Flash-Next CPU text utilities in their native-hosted serial HTTP owners.
Blood 0.0.30 and native Basalt v0.12.0 C/C++/CUDA inference remain. This
is a functional source preview, not a formal performance-qualified release.

## Bounded utility contract

The utilities run in the registered tokenizer/template owner without calling
request-generation or slot-admission code. The supported POST routes are:

- `/tokenize`: a string up to 8,192 bytes and optional Boolean
  `parse_special` (default true). The native tokenizer preserves the
  CONTROL versus USER_DEFINED distinction.
- `/detokenize`: up to 8,192 in-vocabulary integer IDs, with decoded output
  bounded to 1 MiB.
- `/apply-template`: plain string histories of at most 16 messages, ending
  in a user turn, with explicit `enable_thinking`. Flash-Next supports
  thinking off only; GLM supports the tested thinking and reasoning-effort
  options and `preserve_reasoning`. Optional model must match the loaded
  alias. Rendered prompt is bounded to 8,192 bytes.
- `/v1/messages/count_tokens` and `/v1/v1/messages/count_tokens`: plain
  user/assistant string histories ending in user, optional plain system
  string, and explicit `thinking: {"type":"disabled"}`. The same bounded
  renderer and native tokenizer produce the count without generation.

Structured content, tools, media, assistant prefill, embedded control
literals in histories, billing headers and unqualified profile variants are
not supported by this block. Malformed and out-of-range requests are
refused, and the existing HTTP authentication and method checks apply.

## Actual CPU acceptance, without inference

The exact packaged registered tokenizer owners were tested over HTTP using
captured actual model tokenizer tables with bounded synthetic, no-weight
metadata fixtures. The stock comparison used the original CPU HTTP
utilities and tokenizer/template code; all 59 selected responses matched
exactly, including complete token lists, decoded text, rendered prompts and
counts as applicable. GLM passed 32 exact comparisons plus 22 refusal
checks; Flash-Next passed 27 exact comparisons plus 22 refusal checks.

The Flash-Next registered fixture uses the checked tracked template literal,
which differs from the actual pack's Jinja text. The selected rendered
prompts and counts matched the original stock reference, not a general
claim of template equivalence. No real weight tensors were loaded, GPU
inference was not used, and no whole-engine equivalence, hidden native
metrics, generative performance or production readiness is claimed.

Separate controlled synthetic-tokenizer HTTP suites passed 204/204 and
214/214, and the exact package passed 52/52 model-free CPU contract checks.
These are independent of the 59 stock comparisons and 44 refusal checks.

## Exact local runtime provenance

Integration source is `f958441bd690ba7896262e0d044f9416314f2d5f`.
This is an explicitly source-provenanced split assembly: the fresh frontend
is from that commit, while the unchanged native and media runtime files
retain B.23's tested source `e519409bf3ef17664b6c7fe36b5e3e649297b569`.
All 23 reused DLLs were byte-identical to the B.23 assembly. All 24 runtime
files were checked; they total 245,321,728 bytes (about 233.96 MiB), excluding
the manifest, external shared dependencies, weights and build/test artifacts.
Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,867,712 | `6d84a335ec4a0775aed005cd43acb39a4d5f7c6f114549784ce1f13eb56ab0af` |
| `bb88_bridge.dll` | 236,704,256 | `f81dc04bd69e8cba21e8b98839923bc0a09bc76abd81f8e7d6c05740f331123b` |
| `blood_m193.dll` | 964,096 | `c434569ca9c2c644bc14caf90ccb94074eef8a0cfce59d41528d14b3d57b82be` |

These identify a measured local assembly, not distributed binaries or
promises of deterministic sizes. No binaries, weights, vendor libraries,
model tokenizer tables or private test artifacts are distributed. See the
[current-source quickstart](README.md#current-source-quickstart) and keep
[B.16](B16-PREVIEW.md)'s held combined numeric/graph opt-ins disabled.
Formal same-card correctness and performance qualification remains separate.
