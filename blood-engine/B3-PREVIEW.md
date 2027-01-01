# Blood Basalt v0.12.0-B.3 preview

B.3 continues the experimental **Windows x64/Blackwell source-only preview**
from [B.2](B2-PREVIEW.md). It focuses on host-side slot/KV, expert-cache and
conversation-cache decisions, while retaining the upstream-derived native
CUDA implementation. New policy gates are disabled by default and have checked
stock fallback paths. No binaries, weights or vendor runtime libraries are
redistributed. This is not a complete allocator rewrite or a production release.

## What changed

- Slot KV growth, rollback, trim and retention decisions use guarded Blood
  plans when enabled. The native owner still performs backing, allocation,
  clearing and synchronization; lazy fixed-state backing is checked before
  clearing, with prompt memory loans returned only for actual prefill callers.
- Expert-cache admission and mapped-prefix retirement, and conversation-cache
  admission/retention decisions, are connected to native owners. Invalid or
  incomplete plans are rejected in favor of the checked stock decisions.
- Source/ABI checks and numeric CPU fixtures test owner decisions and fallback.
  The normal concurrent service and native stock-style server are distinct
  consumers and must be tested separately.

## Bounded real-model acceptance

The exact tested source snapshot is
`cfb22d864d412a9c4ab513c0ebde2c26cd0ff4f9`. Two isolated Qwen4 NVFP4 A/B
runs used the same model, device and settings within each pair: new policy
opt-ins off in A, on in B. This establishes bounded functional parity, not
comparative performance.

### Normal concurrent frontend

The exact assembled runtime passed 42/42 checks across both arms and ten
exact cross-arm comparisons. Both loaded 22,473,675,232 bytes of model data.
Short mixed chat/Responses and chat tool cases included four simultaneous
ordinary requests, reset and replacement, CJK, and one flat function in JSON
and structured SSE (195 prompt / 27 completion tokens). A separate solo raw
request (5,024 prompt / 24 completion tokens) matched across arms and grew
KV backing from 4,096 to 8,192 positions. Cold secondary slots 1, 2 and 3
were backed from zero to 8,192 before clear and synchronization, with successful
status in each case. In B, actual native owner counters recorded 14 slot-policy
and 10,280 expert-cache calls; these were zero in A. Conversation-cache policy
was not reached by this normal concurrent service test.

**Limitation:** an earlier mixed-long B attempt reached prompt position 3,631
of 5,023 before the 45-second test timeout. That attempt is excluded from the
passing matrix. Concurrent long-context acceptance is not established; the
separate solo long request does not establish it.

### Native stock-style server consumer

A separate private native server build from that source snapshot exercised
real conversation caching with the same policy gates off/on, 10/10 checks per
arm. Four completed requests matched token IDs, usage, finish state, admission
and prefix-match/reuse behavior. Each arm sent three 5,000-input / 8-output
requests, with a restored follow-up; both restored 5,007 cached positions,
parked two conversations totaling 483,013,200 bytes, recorded one eviction/drop
on the third and no cache refusal. Both also stopped after the same three-token
prefix in a bounded stop test. In B, actual native owner counters recorded 55
slot-policy, 21 conversation-cache and 10,280 expert-cache decisions; in A,
all were zero. Real dynamic trimming/growth and clean native teardown passed.
The native server executable used for this test is not part of the distributed
source or portable application runtime. These results establish the observed
cache route only, not every conversation or multi-model path.

## Local runtime identity and boundaries

As with [B.1](B1-PREVIEW.md) and [B.2](B2-PREVIEW.md), use the source build and
verified local portable assembly procedure. The final native, frontend and media
manifest sources identify the same tested source snapshot. Its 24 allowlisted
application runtime files totaled 244,921,856 bytes (about 233.58 MiB), excluding
the hash manifest, model weights, vendor runtime libraries, shared external
dependencies and build/test artifacts. The 2,467,328-byte frontend was unchanged
from B.2, SHA-256
`c8f5e53784271902c9eebb622ac5d20b126104bfb5da153bc23f4096ed83d5b4`;
the 236,554,240-byte native bridge had SHA-256
`7ad5cb6e70e17aa45f0c7e479a8d575c37ac2c59f6ff44c66768dd77904c669f`;
and the 1,125,888-byte Blood policy DLL had SHA-256
`8ae2522f92446ff3e37a8341f200bca69c0fb574f3eda32372197ee08e9b4a99`.
These identify the measured local runtime, not redistributed files or a promise
of deterministic binary sizes.

Counters above represent real policy calls, not speed, memory savings or a
complete allocator migration. No general tool/modal/media, long-context,
all-family, multi-GPU, production or 95%-of-stock-performance claim is made.
The earlier preview API, dependency and device-safety limits remain applicable.
Use an independently reserved GPU and fail-closed device selection for further
validation. Do not infer support beyond the bounded tested paths.
