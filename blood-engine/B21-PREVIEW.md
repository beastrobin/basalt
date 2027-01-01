# Blood Basalt v0.12.0-B.21 preview

B.21 follows [B.20](B20-PREVIEW.md) and adds bounded Qwen3.8 Flash-Next
serial plain-text Chat for the verified model-pack profile. Blood 0.0.30
and native Basalt v0.12.0 C/C++/CUDA inference are retained. No binaries,
model weights, vendor libraries or private test artifacts are distributed.
This is a functional preview, not a formal performance-qualified release.

## Bounded Flash-Next owner and admission profile

The dedicated legacy-Qwen template/tokenizer owner supports one serial
greedy plain-text `/v1/chat/completions` request in JSON or SSE, with explicit
`enable_thinking: false`, context 2048 and generation cap 64. Supported
plain text history uses the checked model profile; tools, media, general
reasoning, arbitrary sampling, unsupported model variants and multi-slot
real operation are not established. The real path requires explicit profile
approval, a matching pack/metadata/tokenizer identity and verified stock
memory-planner input. A real planner is checked on the worker before engine
startup and readiness, not merely accepted from the client's assertion.

The measured bounded launch used the partial RAM planner verdict, not a
claim that the full model fits in one GPU. Actual native execution used
24,576 ranking pairs, 12,288 cached expert slots, the direct PLE owner,
and loaded approximately 74.244 GB of weights. Requested speculation was
zero, effective native window one, with no drafts offered or accepted.
One serial session only; the checked optional gates remained disabled.
The real profile is specific to this validated pack and memory plan.

## Actual bounded Flash-Next acceptance

The exact package completed real JSON and SSE text requests on a separately
reserved GPU and matched the stock-style native reference. The reference
was actual stock-style raw generation followed by the original CPU text
parser, not a pristine upstream HTTP response.

- The JSON result exposed all 32 input token IDs and all eight generated IDs;
  these matched the stock raw reference exactly. The visible content, usage
  (32 + 8 = 40), length finish, and zero cached/reasoning token counts matched
  the bounded control.
- The actual SSE response matched the expected visible text, usage and
  finish, with seven content chunks, ten events and the `[DONE]` marker.
  The SSE endpoint does not expose the full generated ID array; ID parity is
  not asserted for that arm.
- The reserved-device guard returned RC 0 with no recorded breach or
  timeout, the owned process exited and allocated GPU memory was released.
  The exact package and model were unchanged.

This is specific to the tested model pack, serial greedy text and verified
partial-RAM admission profile. It does not qualify real RST, concurrency,
vision, tools, speculative decoding, other model variants, full stock HTTP
compatibility, performance or production readiness. Earlier preview tests
are not a full new real-model retest.

## Exact local runtime provenance

The native, frontend and media manifests identify integration source
`223628719a1bb66153c107092d15baecfb0d1d1d`. The exact measured package passed
52/52 model-free CPU contract checks. The 24 allowlisted runtime files total
245,133,312 bytes (about 233.78 MiB), excluding the manifest, external shared
dependencies, model weights and build/test artifacts. Local measured
identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,699,264 | `c8846442f2b54923a525b6420a5dee8574a86737a38685fcd161d0f7853dc15e` |
| `bb88_bridge.dll` | 236,684,288 | `c254a200f7c779fb9d0931d2e6e4eecd34b421db4570fbc9e7f78234d74200f3` |
| `blood_m193.dll` | 964,096 | `c434569ca9c2c644bc14caf90ccb94074eef8a0cfce59d41528d14b3d57b82be` |

These identify a measured local assembly, not distributed binaries or
promises of deterministic sizes. See the [current-source quickstart](README.md#current-source-quickstart)
and keep [B.16](B16-PREVIEW.md)'s held combined numeric/graph opt-ins disabled.
Use guarded loopback inference with a separately reserved GPU. Formal
same-card correctness and performance qualification remains a separate phase.
