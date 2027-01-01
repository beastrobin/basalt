# Blood Basalt v0.12.0-B.2 preview

B.2 is an experimental **Windows x64/Blackwell source-only preview** continuing
[B.1](B1-PREVIEW.md). Its scope is the native host-side loading and tokenizer
policies, not replacement of the upstream-derived CUDA implementation. It does
not distribute binaries, model weights or vendor runtime libraries. The default
execution leaves the new experimental paths disabled; the native stock paths
remain available. No production readiness or general upstream-model parity is
claimed.

## What changed

- Host-side file-open, staging, loader read/dispatch and conditional direct-read
  decisions are implemented behind named opt-in gates. Native file I/O, actual
  memory allocation, and CUDA kernel execution remain in their existing layers.
- Tokenizer byte-alphabet/unspelling, merge-table and merge parsing decisions
  are connected to the actual frontend tokenizer. Results are checked against
  the expected input and canonical token IDs; incomplete or invalid plans fall
  back to the original path rather than committing partial output.
- The frontend static tokenizer is built from the current committed source
  closure with its explicit compile definitions. Build/assembly verifies its
  actual source and library identities, not just the upstream pin. The portable
  assembly continues to check artifact hashes, shared media DLL/import-library
  equality, x64 PE architecture and imports.

## Bounded acceptance evidence

The exact tested source snapshot is
`bd2e0451e16b91ac6064262f21e0ca4e2d88513a`. The assembled package passed 52/52
CPU checks. An isolated real-model Qwen4 NVFP4 A/B test ran the same package,
same model, same GPU and settings with the staged policy gates off (A) and on
(B). Both arms loaded the same 21,640,246,384 bytes and passed 19/19 checks;
all nine direct A/B comparisons matched.

The tested surfaces included one flat chat function in JSON and structured SSE
(195 prompt / 27 completion tokens), a CJK case (34 / 24 tokens), ordinary
mixed chat/Responses concurrency at four simultaneous requests, client reset
and replacement, response usage/finish and exact raw token IDs where exposed.
Actual native tensor batching reached width four in both arms (30 width-four
passes in A, 31 in B). Isolated teardown released the test GPU. Responses was
ordinary text only; this is not a general tool-schema or agent-compatibility
claim.

Real runtime counters distinguish actual execution from CPU-only acceptance:

| Policy | A (off) | B (on) | Evidence in this run |
|---|---:|---:|---|
| M319 loader-read decision | 0 | 11,657 | Real native path |
| M320 loader file open | 0 | 1 | Real native path |
| M321 loader staging | 0 | 1 | Real native path |
| M323 loader-task dispatch | 0 | 11,669 | Real native path |
| M316 merge table | 0 | 1 | Real frontend tokenizer |
| M317 vocabulary unspell | 0 | 1 | Real frontend tokenizer |
| M324 merges parser | 0 | 1 | Real frontend tokenizer |
| M315 direct load | 0 | 0 | Conditional, CPU-only in this acceptance |
| M318 direct read | 0 | 0 | Conditional, CPU-only in this acceptance |
| M322 FileReads consumer | 0 | 0 | Conditional, CPU-only in this acceptance |
| M325 staged batch | 0 | 0 | Conditional, CPU-only in this acceptance |

A zero count does not establish real-path usability. The four conditional
paths that did not fire remain unverified on this real model, even though CPU
checks exercised their contracts. The loader counters are decision counts,
not performance measurements. No throughput, startup-time, memory-saving,
long-context, complete loader or all-family claim is made. The target of at
least 95% of upstream throughput remains a separate comparison goal.

## Reproducible local runtime scope

Use the local clean build and assembly procedures in [B.1](B1-PREVIEW.md),
with the B.2 source snapshot and its updated current-source tokenizer build.
The tested assembly's native, frontend and media manifests identify the same
source snapshot. The allowlisted 24 application runtime files totaled
244,884,480 bytes (about 233.54 MiB), excluding the hash manifest, build/test
artifacts, model weights and vendor runtime libraries. The 2,467,328-byte
frontend had SHA-256
`c8f5e53784271902c9eebb622ac5d20b126104bfb5da153bc23f4096ed83d5b4`, and the
236,524,032-byte native bridge had SHA-256
`1e5ff0f688076beddea3341314fd7ea62ff025af477ebe7fc95de22d6a0cf185`.
These are identities of the measured local assembly, not redistributed
runtime files or a guarantee of deterministic binary size. The manifest and
source checks are not substitutes for execution tests.

The B.1 API limitations and dependency/safety requirements remain applicable.
Rebuild and validate on an independently reserved GPU with the supplied model
pack, retaining fail-closed device selection, loopback isolation, explicit
opt-in and stock fallback. Do not infer support for other architectures,
large-context configurations or multi-GPU production use from this test.
