# Blood Basalt v0.12.0-B.6 preview

B.6 continues the experimental Windows x64 / Blackwell source-only preview
from [B.5](B5-PREVIEW.md). It expands the Qwen4 text frontend's bounded tool
choice and forced-continuation orchestration. The native inference and media
runtime is unchanged; existing Basalt C/C++/CUDA inference stays in place.
No binaries, weights, vendor libraries or private test artifacts are distributed.

## Actual bounded Qwen4 tool-choice acceptance

The exact assembled frontend was exercised through the real `m170cb` route
on a separately reserved card. All 16/16 checks passed. The single declared
flat function returned a typed call with the expected argument when requested;
no external tool was invoked by the engine.

| Case | Prompt + completion tokens | Observed outcome |
|---|---:|---|
| Auto | 195 + 27 | Typed expected call |
| None | 46 + 98 | Stop, no actionable tool call |
| Required / named, JSON / SSE | 204 + 18 | Typed expected call in all four cases |
| Thinking required JSON / named SSE | 194 + 29 | Actual natural close and forced continuation, typed call |
| Replacement after second-pass disconnect | 204 + 18 | Typed expected call |

For the thinking cases the first stage accepted a natural close (one token),
then admitted a ten-token continuation marker sequence with the remaining
budget preserved. The second stage used the same native slot. Native prompt
fingerprints matched the independently reconstructed stock input, including
that second stage. These are actual stage-boundary and prompt-input checks,
not a claim of generated raw-token arrays where not exposed by the API.
A real client reset during the second pass incremented cancellation, released
the active slot, and the next forced request succeeded. The reserved-device
guard passed and the test released its VRAM. EOS-only behavior has controlled
CPU evidence, not a separate actual-model EOS acceptance in this release.

The frontend logic handles bounded choice validation, prompt construction,
forced continuation accounting and typed call delivery; the backend still
runs the existing native inference. This is not a complete OpenAI API or
arbitrary schema, multi-tool, multi-call or agent-framework compatibility
claim. Scope is the tested single-flat-function path and the stated cases.
For earlier short ordinary four-way text concurrency, see [B.3](B3-PREVIEW.md);
for earlier serial image acceptance see [B.5](B5-PREVIEW.md). Those are prior
acceptance records, not fresh whole-suite actual GPU proofs in B.6. The
concurrent Responses route remains text-only. No speed, long mixed concurrency,
concurrent media, multi-model tool parity or production stability claim is made.

## Exact local runtime provenance

The tested frontend source commit is
`cd70da9e0048f933541fb963c8126ac0c89a8930`; the actual native and media source
commit is the previously accepted B.5 integration
`dffa8e996993454959d82a6a11dae04b398875c4`. B.6 is an audited frontend-only
rebuild, not a fresh full native/media build at the frontend commit. All 23
non-frontend runtime DLLs are byte-identical to B.5. The 1,011 native build
inputs were checked unchanged. The assembly verifier admits only the exact
reviewed frontend source delta, the published B.5 documentation child and
reviewed assembler identity; existing shared import/ABI checks are retained.
The executable was rebuilt from the exact tested frontend source, including
the reviewed stage trace. The packaged CPU contract passed 52/52; the
preceding controlled frontend suites passed 154/154, 73/73, 9/9, 17/17 and
17/17 default-mode checks. Those controlled checks are not real inference.

The final 24 allowlisted application runtime files totaled 245,073,408 bytes
(about 233.72 MiB), excluding the hash manifest, external dependencies,
weights, build and test artifacts. The measured frontend was 2,508,288 bytes,
SHA-256 `218a24193ff277491021aed86d30e1eaff78eec63269e2853b878166049ec76c`.
The native bridge and policy DLL retain the exact B.5 artifact hashes.
For a fresh local build, follow the [current-source quickstart](README.md#current-source-quickstart)
and the [B.1 native/media build and strict assembly procedure](B1-PREVIEW.md#reproducible-native-build-and-assembly).
Do not represent a freshly rebuilt package as the exact measured frontend-only
assembly. Keep untested gates disabled and use guarded loopback-only inference
on a reserved card; no production replacement is implied.
