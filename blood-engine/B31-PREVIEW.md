# Blood Basalt v0.12.0-B.31 cumulative source preview

This source preview combines the B.30 inference work and the B.29 CPU text
utilities. The runtime keeps Basalt's existing CUDA kernels. The preview
includes no runtime binaries, model weights, or private test artifacts.

## Scope

- The Qwen4 serial lane accepts short, bounded inline MP4 clips. A separate
  CPU helper decodes the clip and the session owner consumes the prepared
  frames. The compatibility gate admits the serial lane when speculative
  mode is off. Existing image handling keeps its own admission contract.
- ERNIE and HY4 can produce bounded metadata-only plans alongside the
  existing DeepSeek planner. The plans do not establish that weights will
  fit, load, or generate successfully. HY4 passed the bounded read check.
  The ERNIE CLI completed, but the strict trace gate flagged an aligned I/O
  event extending past end of file. The logical metadata read was inside
  the approved range. Strict trace acceptance for ERNIE remains open.
- FlashNext includes a Blood pack pin check. The B.29 CPU text utilities and
  the B.30 explicit opt-in for the serial admission checks are carried forward.
- The Qwen4 read-only VRAM projection has CPU contract coverage.

## Validation

The cumulative build before the final MP4 gate fix produced the frontend,
native bridge, CPU media helper, and standalone planner. Scoped results
were 24/24 loopback wire checks, 11/11 VRAM contract checks, 8/8 planner
guard checks, and 13/13 executable checks with runtime DLLs present or
absent. The MP4 gate fix passed 20/20 CPU checks.

On one Blackwell GPU, two real Qwen4 compressed-MP4 fixture requests
completed in serial, with successful text requests before and after.
The clips used 55 and 73 prompt tokens and produced eight tokens each.
The video padding runs were [4, 4] and [6, 6, 6]. The guarded process
reported no breach and returned the test device to its initial memory use.
This covers those two fixtures and serial text reuse.

An earlier FlashNext candidate passed a separate real-device A/B check
with the pack pin gate off and on. Its generated token IDs agreed. An
attempt with the cumulative executable stopped at bridge admission before
inference, so the cumulative FlashNext device check remains open.

Named LoRA and the separately developing host controls are outside this
preview. GPU cancellation and parity with stock Basalt on prefill and
decode throughput remain unverified. No performance comparison is claimed.
