# Blood Basalt v0.12.0-B.15 preview

B.15 extends the experimental Windows x64 / Blackwell source-only preview
from [B.14](B14-PREVIEW.md) with bounded Qwen4 raw text completions
(`/v1/completions`). Native Basalt C/C++/CUDA inference is retained. No
binaries, weights, vendor libraries or private test artifacts are distributed.
This is a functional preview, not a formal performance-qualified release.

## Bounded raw text owner

The new owner supports one text prompt (or a singleton text array), optional
suffix and echo, greedy generation, an explicit generation cap of 1–256,
bounded text stop strings, JSON and SSE. The raw owner uses the native text
prompt contract: prompt plus suffix is encoded together with special-token
recognition, retaining the original strings separately for echo. Stop matches
apply to generated text only, including matches crossing output chunks;
logical usage excludes EOS and counts the token completing a matched stop
string. Internal stop requests and disconnects settle the native slot before
reuse. Sampling, arbitrary grammar, logprobs, multi-prompt or multiple
completions, stored sessions and unbounded raw generation are not supported.

## Actual bounded Qwen4 acceptance

The exact corrected package passed 11/11 actual checks on a separately
reserved GPU, comparing the supported `m170cb` raw route with the native
stock Basalt v0.12.0 text-prompt path. All three real reference/candidate
cases matched displayed output, usage, finish and stop reason:

- Echo JSON and plain SSE generated the same `ALPHA BETA GAMMA DELTA`
  text sequence, with 28 prompt + 8 completion tokens and stop. Echo retained
  the source prompt and suffix.
- Stop/echo SSE returned the generated `ALPHA` prefix, with 28 + 6 usage and
  stop reason ` BETA GAMMA`. This stop spans actual unstopped output chunks;
  echo preserved the source suffix independently of stop matching.
- All three cases shared the same 28-token native prompt fingerprint and
  prefill/first-token reference fields. A real disconnect after visible raw
  output triggered native cancellation, returned busy state to zero and
  permitted an exact replacement on the same slot. The reserved-device guard
  passed and its allocation was released.

The initial diagnostic was not a pass: the real stock native prompt counted
28 tokens, while the initial CPU oracle's separately encoded suffix counted
30. The correction targets the actual native `PROMPT` wire, which carries
concatenated text without an implicit suffix cut; it does not assert
compatibility with every Python-side fallback encoding. The retained initial
mismatch is why this preview uses the corrected source below.

The real tests used the Qwen4 four-slot configuration, but did not establish
four simultaneous real raw requests. The `m89` serial raw route, including
suffix seam/control-token boundaries, invalid-input refusal and slot reuse,
was exercised with controlled CPU native mocks only. The final controlled
raw HTTP suite passed 262/262, the independent stock native-wire/tokenizer
oracle 30/30 and the prior forced Responses path 150/150. These are model-free
checks, not actual serial or multi-request model acceptance. Generated raw
ID arrays are not exposed by this endpoint and are not asserted. No timing,
throughput, general API/model coverage or production-readiness claim is made.
Prior preview records are not a full new GPU retest.

## Exact local runtime provenance

The native, frontend and media manifests identify integration source
`2bfd3a3e9aadadf0424c5dd2789f9e0eb30d716e`. This is an audited incremental
native build with fresh media closure and ordinary same-source strict
assembly, using Blood 0.0.21. The exact packaged CPU contract passed 52/52.

The final 24 allowlisted runtime files total 245,335,040 bytes (about
233.97 MiB), excluding the manifest, external shared dependencies, model
weights and build/test artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,729,472 | `152b5a39abef394431ffa960696975bbce115c31d1512156a3e81e5c1e2b41ce` |
| `bb88_bridge.dll` | 236,653,568 | `510f05974847618d6a551a7c12f065b7a36145485cc5f86d874fcefd94e80313` |
| `blood_m193.dll` | 1,153,536 | `7736c08da9abf5ecdcc04c91d45e30e3fa1ec77b4f3b1237f6498eacff77a2bf` |

These identify a measured local assembly, not distributed binaries or a
promise of deterministic sizes. See the [current-source quickstart](README.md#current-source-quickstart)
and [B.1 strict assembly procedure](B1-PREVIEW.md#reproducible-native-build-and-assembly).
Use guarded loopback inference only, a separately reserved GPU and keep
untested host gates disabled. Formal same-card correctness and performance
qualification remains a separate phase.
