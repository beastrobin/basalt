# Blood Basalt v0.12.0-B.32 serial LoRA source preview

This source preview extends the B.31 cumulative baseline with the serial Qwen4
GGUF LoRA union. The runtime keeps Basalt's existing CUDA kernels. The preview
includes no runtime binaries, model weights, or private test artifacts.

## Scope

- One explicit named local GGUF LoRA can be loaded beside the base Qwen4 at
  startup. A serial text-only lane serves both the base and the named adapter;
  requests select between them by model alias (choice 0 = base, choice 1 =
  named adapter).
- The adapter gate admits only a local fixed-drive GGUF file with qwen4exp
  adapter/lora metadata and non-empty tensors. Remote URLs, UNC paths,
  device/ADS paths, directories, and reparse points are refused.
- The named adapter is single and startup-only: no stacking, no draft, no
  peer/shared/multi-slot routes. The adapter lane disables dynamic image ready,
  m120 prefix reuse, GENI embeds, M164 batch, and TB routes.
- A per-request lease restores the base adapter identity before any terminal is
  visible. Adapter violations (short done, post-stop tokens, invalid poll,
  client gone) fail closed until an explicit restart.
- New ABI: `bb88_open_real_lora_v1` / `bb88_enqueue_lora_v1`. The existing v1
  ABI is unchanged.

## Validation

On one Blackwell GPU, four guarded arms passed against the exact source tree
(19/19 checks). Positive base and adapter aliases loaded. The nonzero synthetic
adapter arm produced distinct token IDs `[248068, 760, 19, 248069, 19, 248046]`
versus the base arm `[19, 248046]`; a repeat of the same adapter request
produced identical IDs. The zero no-op arm produced base IDs for base, adapter,
and reuse requests (`[19, 248046]`). Unknown model returned 404; tool requests
returned 400; a wrong-architecture pack and a malformed adapter shape were
refused. All guard arms reported rc 0 with final state 0 and peak device
memory 20,558 MiB.

CPU side: 31/31 fixture contract checks passed, covering the serial LoRA
config, bind, selection, and lease rules. The previous cumulative 93/93 checks
remained green.

## Scope limits

- The fixtures are synthetic: no model quality gain is demonstrated.
- The lane is serial, text-only, and admits one adapter at startup; it is not
  the stock engine's universal multi-adapter compatibility.
- The B.31 MP4 and cumulative FlashNext evidence remains scoped to the B.31
  preview.
- No performance comparison is claimed. GPU cancellation and parity with stock
  Basalt on prefill and decode throughput remain unverified.