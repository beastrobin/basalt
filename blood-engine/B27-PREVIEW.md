# Blood Basalt v0.12.0-B.27 source preview

B.27 follows [B.26](B26-PREVIEW.md) and adds a bounded Qwen4 Responses
path for accepting an inline image during active text decoding. This
source-only prerelease uses Blood 0.0.30 and the native Basalt v0.12.0
C/C++/CUDA inference runtime. The tested implementation is
`7bd6ca665fb2468d28d2baf2fdec821ed889cd38`.

## Scope

The default image route still requires an idle engine. The experimental
device-worker route is enabled with `BLOOD_Q4_RESPONSES_IMAGE_ACTIVE_PEERS=1`.
It accepts one pending inline image with a free slot and eligible plain-text
peers. It excludes current media and tool-continuation owners. While the
ticket is pending, additional native admission is reserved. An abandoned
ticket retains its reservation until worker cleanup finishes.

## Validation

- **Device inference.** One Qwen4 NVFP4 plain-text Responses stream began
  decoding before a separate request submitted an inline red image. The
  image request returned HTTP 200 and answered `red`. The native worker
  recorded image submission, encoding and consumption, and the text stream
  continued after image consumption to its 256-token limit. The image prompt
  contained 104 tokens, including 64 vision markers. Its recorded prompt
  digest and first generated token matched the B.20 stock reference. A
  separate busy request received HTTP 503 during the reservation.
- **Controlled checks.** The exact assembly passed 52 model-free CPU
  checks. The shared native checks passed 259/259, and extracted ABI and
  worker checks passed 76/76 in each of four gate configurations. A separate
  controlled frontend fixture passed 14/14, covering ticket admission,
  reservation refusal, disconnect and reuse.

The full raw-output comparison with two active peers was not run.
Disconnect recovery was tested with the controlled frontend fixture.
General concurrent media, multi-peer output equivalence, production
stability and performance qualification remain open.

GitHub provides the tagged source archive. Runtime binaries, model packs,
vendor libraries and private test captures are excluded. See the
[current-source quickstart](README.md#current-source-quickstart).
