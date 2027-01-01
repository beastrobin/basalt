# Blood Basalt v0.12.0-B.9 preview

B.9 extends the experimental Windows x64 / Blackwell source-only preview
from [B.8](B8-PREVIEW.md) with a checked Qwen4 predecoded-frame video host
owner: strict request validation, sampled source-frame timestamps, bounded
selection, per-frame preprocessing, ordered embedding records and prompt
construction. The existing native image encoder and Basalt CUDA kernels
remain in place. No binaries, model weights, vendor libraries or private
artifacts are distributed.

## Bounded real Qwen4 serial acceptance

The exact packaged serial `m89real` route was tested with default M161 image
preprocessing (A) and alternate Blood M171 preprocessing (B). Both use the
same corrected strict frame owner; this is a comparison of preprocessing
paths, not a stock-vs-Blood end-to-end performance comparison. Both passed
21/21 actual checks (42 total), plus ten exact cross-arm checks.

- Three actual video requests matched across arms in raw prompt/generated
  token IDs, text, usage (344 prompt + 8 completion = 352 total) and stop
  finish. From eight predecoded PNG frames, the selected source indices
  were 0, 2, 4, 7, with four video pad runs of 64, 70, 70 and 70 tokens.
- The forward selected color order was red, blue, green, yellow. Replacing
  only the unselected frames produced the same output; reversing the selected
  colors produced the corresponding reverse order (yellow, green, blue, red).
- The real encoder's four selected-frame shapes and sampled fingerprints
  matched across arms. This is not a full embedding-byte hash comparison.
  The default M161 path had zero alternate patchify calls; the M171 arm had
  16. Unrelated policy gates stayed disabled.
- Three malformed requests returned HTTP 400. Before/after ordinary text
  requests also matched exact raw IDs. Both reserved-device guards passed
  and the test released GPU memory.

The tested request uses a `video` content part containing predecoded
`image_url` PNG data URLs in `frames`, with `src_fps`, `fps`, `max_frames`
and `temporal: 2`; it does not decode video files or fetch remote URLs.
Use the [guarded serial route](README.md#current-source-quickstart), not the
concurrent text route, for this validated case. The strict Qwen4 owner is
bounded to one video and text, source at most 256 frames, selected at most
64, and finite frame rate/pixel/byte/record limits. JPEG data URLs have a
source path, but the actual fixture used PNG. Controlled Muse/Qwen35
legacy family-specific paths retain tested single-frame and non-two
sample grouping examples; this is CPU compatibility evidence only, not
real family video inference.

## Exact local runtime provenance

The exact integration commit is `09552f858f825f16852f6c2a367d6b4ff1945d40`.
Native, frontend and media manifests identify this same source. The audited
native incremental build completed 40/40 steps with 30 translation units
recompiled and 897 unchanged units reused. The exact package CPU contract
passed 52/52 with independent raw ABI checks 120/120. Prior controlled
host/wire evidence passed 189 checks (120 raw, 56 Qwen4 wire, 12 legacy family,
one wrong-family rejection); the controlled ABI count is not additional
actual inference.

The final 24 allowlisted runtime files totaled 245,107,200 bytes (about
233.75 MiB), excluding manifest, shared external dependencies, model weights
and build/test artifacts. Local measured package identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,532,352 | `3f9e2d518b09ef25eb629941d3cf8d1aa57ebd24389efdc34a0749f48104a9af` |
| `bb88_bridge.dll` | 236,638,208 | `04c71a74c08502aa83956451767810dc4c79f8f0caf3a53f93208f8b4953e36c` |
| `blood_m193.dll` | 1,138,176 | `f5ce48be306e56576b0c0c841cc1ff2c356def10574d94d9d3eff29fdd035b05` |

These identify the measured local assembly, not downloadable binaries or a
promise of deterministic sizes. Follow the [current-source quickstart](README.md#current-source-quickstart)
and [B.1 strict assembly procedure](B1-PREVIEW.md#reproducible-native-build-and-assembly)
for a fresh build. Keep untested policy gates disabled and use a separately
reserved GPU with guarded loopback-only inference.

The earlier [B.5](B5-PREVIEW.md) serial image, [B.6](B6-PREVIEW.md) tool-choice,
[B.7](B7-PREVIEW.md) transport and [B.8](B8-PREVIEW.md) family lifecycle evidence
remain prior records, not a fresh full-suite GPU retest. B.9 does not establish
real concurrent video (`m170cb`), MP4/other codec decoding, remote URLs, audio,
other-family video inference, arbitrary media, long mixed concurrency,
performance or production readiness.
