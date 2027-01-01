# Blood Basalt v0.12.0-B.7 preview

B.7 continues the experimental Windows x64 / Blackwell source-only preview
from [B.6](B6-PREVIEW.md). It integrates bounded HTTP intake ownership and
transport disconnect handling with the Qwen4 frontend's forced tool
continuation. The native C/C++ and Basalt CUDA inference implementation remains
in place. No binaries, model weights, vendor libraries or private test
artifacts are distributed.

## Actual bounded Qwen4 HTTP acceptance

The exact assembled runtime passed 18/18 real checks through its `m170cb`
route on a separately reserved GPU. This is a targeted transport and
ownership acceptance, not a general network stress or throughput benchmark.

- A partial HTTP request remained pending while distinct complete required JSON
  and named SSE requests each returned the expected typed single-function call
  (204 prompt + 18 completion tokens). Resetting the partial connection did
  not add a first-decode or terminal event. A complete request reset
  immediately showed no admission observed and no busy slot; this observation
  is not proof that enqueue never occurred.
- Reset after real quiet/nonstream first decode, reset after visible SSE output,
  and reset during an admitted thinking second pass each produced one
  cancellation increment and terminal cleanup. After each, the observed busy
  count was zero and a replacement on the same native slot completed the
  expected typed call (204 + 18 tokens). This distinguishes cancellation after
  real model work from an early disconnected intake.
- Real thinking required JSON and named SSE cases returned the expected typed
  call (194 + 29 tokens), crossed the natural close boundary and used the
  forced continuation. The first- and second-stage native prompt fingerprints
  matched the corresponding B.6 reference; the actual second pass reached
  205 prompt tokens in the reset test.
- No external tool was invoked. The reserved-device guard passed and all
  test VRAM was released.

The earlier [B.6](B6-PREVIEW.md) bounded auto/none/required/named single-flat-
function acceptance, [B.3](B3-PREVIEW.md) short four-way text concurrency,
and [B.5](B5-PREVIEW.md) serial images through two preprocessing paths remain
prior acceptance records. They are not a fresh full-suite real GPU retest in
B.7. The concurrent Responses route is text-only. CPU checks also cover
serial Qwen Chat/Responses; this does not establish real serial transport
parity, general tools, every timeout, saturation/fairness or protocol behavior,
long mixed requests, concurrent media, video/audio, other models, throughput
or production stability.

## Exact local runtime provenance

The tested native, frontend and media source is the same exact integration
commit `f89ccd33b009250e724955f2ceb132a82f63d406`. Unlike the historical B.6
frontend-only assembly, B.7 uses the ordinary same-source strict assembly.
The audited native incremental build completed 40/40 steps with 30 translation
units recompiled and 896 unchanged units reused; the media closure was rebuilt.
The exact packaged CPU contract passed 52/52, the targeted runner 36/36 and
combined controlled regressions 125/125. Host/controlled evidence is not
model inference. The existing shared import/ABI checks remain in place.

The final 24 allowlisted runtime files totaled 245,074,432 bytes (about
233.72 MiB), excluding the hash manifest, external shared dependencies,
weights, build and test artifacts. Local measured identities:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `blood-basalt.exe` | 2,509,312 | `dffd4bd5096d7adea828839074dce1b3b38b47eead596d101b69bf63e0956899` |
| `bb88_bridge.dll` | 236,631,552 | `80188b64bbb9fa5896e7256a5a1b025faae030ba2679e4a63ea3a66662a53a97` |
| `blood_m193.dll` | 1,135,104 | `33947c826260a51afa1241524e3534eac95c16e77cf516b756f58e5fc73919b2` |

These identify the measured local assembly, not downloadable binaries or a
promise of reproducible binary sizes. For a fresh local build follow the
[current-source quickstart](README.md#current-source-quickstart) and
[B.1 strict assembly procedure](B1-PREVIEW.md#reproducible-native-build-and-assembly).
Use guarded loopback-only inference, a separately reserved GPU and disabled
untested policy gates. No production replacement or performance claim is made.
