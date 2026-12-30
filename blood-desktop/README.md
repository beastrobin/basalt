# Blood Basalt Desktop — experimental native client

A self-contained Blood-native Windows desktop service and application-mode UI for a local OpenAI-compatible inference API. It is **not** the Basalt Python web server and does not proxy through that server's UI. The executable owns its local listener, conversation state, upstream HTTP client, model discovery, buffering and SSE translation. The app UI is authored HTML/CSS/JS embedded inside the PE, not a separately hosted site. A small C/Win32 layer provides an exclusive loopback listener, bounded HTTP framing, compiled HTML resource and Edge application-window launch.

This is an independent prototype, inspired by the original Basalt console's model control, chat and read-only monitor concepts. The visual layout is original. Some bounded socket transport logic is adapted from the Blood Basalt native bridge transport, under the MIT license. Basalt copyright 2026 Jesús Gulfo, MIT; Blood toolchain by Anomaly Co. Neither project endorses this experimental desktop prototype.

## Start

Run build/BloodBasaltDesktop.exe to start the native service and open the installed Microsoft Edge runtime in app mode. This yields a standalone desktop window with the embedded local UI; it is **not a fully native Win32/WebView2 widget renderer**. There was no WebView2 development SDK available locally, and no new SDK was downloaded. If Edge cannot launch, the process prints the local URL to open manually.

The default upstream endpoint is http://127.0.0.1:8085. The endpoint can be changed in the connection dialog, or with:

    BloodBasaltDesktop.exe --base http://127.0.0.1:8085

Use --headless to start the local native service without opening a desktop window. Default desktop listener: http://127.0.0.1:18850. Set BLOOD_DESKTOP_PORT to an unused port (1024–65535) to override it. Binding is exclusive and local-only. A conflict fails rather than reusing another process's listener. The backend cannot be the desktop service's own port.

The initial UI performs a read-only /v1/models discovery. The Monitor and Requests pages poll only GET /metrics on the selected loopback API; they neither query an unrelated server nor generate benchmark requests. Sending a message explicitly submits /v1/chat/completions only to the configured local API. No model loading/unloading, engine setup, production restart or filesystem write API is implemented. To stop the service, use "退出桌面服务" (Quit local service). Closing the Edge window itself is not guaranteed to end the native service.

## Features and limits

- Model discovery with actual model IDs, connection status and measured discovery latency.
- Plain-text multi-turn chat, reasoning-effort setting, and bounded output token selection.
- Native Blood upstream HTTP client forwards incremental content and reasoning deltas as SSE. Final usage, first observed delta latency, and wall time are shown only when observed. First-delta time is not an engine-internal TTFT. No synthetic GPU graphs.
- History is process-memory only. The service commits a user/assistant pair only after a complete [DONE] response. Clear, failed HTTP, premature EOF and cancelled local streams preserve the previously committed history.
- Stop aborts the browser stream immediately; the desktop service closes the upstream response on the next network read/wake. If the backend stalls without emitting, the bounded idle/header/total timeout applies (15s/30s/120s). This is not an engine-specific cancellation RPC or a guarantee of instantaneous GPU stop.
- In-memory session history is shared by the one desktop service; requests are serialized. No persisted chat database, authentication credentials, upload/vision, tools, Markdown rendering, multiple conversations, full request transcripts, arbitrary backend logs or full Basalt console parity.
- Read-only Basalt 0.12-style JSON metrics: model/quantization/KV/context, live active slots and queue, actual reported prefill/decode, KV usage/capacity, server cumulative counters, host RAM/CPU and backend-visible GPU memory/utilization/power/temperature/PCIe. Device count is the backend's visible cards, not a system-wide inventory.
- Recent request metadata table: request ID/time, finish reason, prompt/reused/output token counts, TTFT, wall time and decode rate as provided by the server. The native service whitelists scalar metadata and never forwards raw metrics payloads or request transcripts, prompts, reasoning or response text. Missing fields remain null; a real zero remains zero. Passthrough OpenAI APIs lacking compatible JSON metrics display an explicit unsupported status rather than simulated data.
- Monitor and Requests refresh every five seconds while selected, or via the refresh button. The sidebar displays the last snapshot time. Polling pauses in chat; the serial service cannot monitor concurrently with an active chat stream. Session data is not written to disk.
- Only explicit IPv4 loopback HTTP upstream URLs are allowed, not remote hosts, userinfo, paths, DNS, or HTTPS. The local service checks the exact Host and same-origin JSON POST framing. It does not expose a generic proxy, arbitrary endpoint or public-network listener. The user should not expose this desktop service to an untrusted network.

## Build

This source uses Blood 0.0.21, pinned http package via package.lock, the matching standard store, existing LLVM clang/lld-link, MSVC and Windows SDK. The build.ps1 defaults target the previously tested install versions and accepts explicit BloodExe, BloodStdStore, LLVMRoot, MsvcRoot, KitsRoot and SdkVersion parameters. It embeds assets/index.html in a generated C byte-array header, then runs Blood check and release build; the toolchain and Python asset-generation script are build-time dependencies only. The resulting single native Windows EXE has no Python, Node or external HTML runtime dependency. Microsoft Edge is the optional app-window renderer.

    powershell -File build.ps1

To validate without accessing a real backend:

    python tests/smoke.py --screenshot
    python tests/ui_smoke.py

The first test uses a deterministic Python standard-library loopback mock and the normal EXE entry. It covers supported metrics, exact zero versus absent values, metadata whitelisting and 404/invalid/unsupported format recovery. It validates real model-list requests, same-origin rejects, Unicode/CRLF streaming, observable chunk timing, request metrics, history commit/rollback, cancel, clear, port conflict and graceful quit. The optional second test uses an already-installed Playwright and Edge, which are only test dependencies. No GPU or production backend is required.

This initial prototype is deliberately limited; the next engineering phase should add native WebView2 window integration if the SDK is installed, conversation persistence with explicit privacy controls, real asynchronous monitoring/cancellation, and optional system-wide read-only device telemetry.

## Initial acceptance

Native Blood release build succeeded. The deterministic API smoke and actual Edge headless DOM smoke test passed, including changing to a second mock endpoint and observing intermediate displayed text before the final delta. The mock deliberately separated content deltas by about 906 ms; this verifies streaming behavior, not model performance. Screenshots are local validation artifacts in the ignored build directory. The application EXE measured 1993216 bytes; Windows system/Visual C++ runtime and the optional installed Edge renderer remain external dependencies. The initial 0.1.0 chat release was also independently verified against the local OpenAI-compatible backend. The second monitor milestone is built and validated with deterministic API and DOM tests; production monitoring uses only read-only GET and no inference request.

## Monitor milestone

The original 0.1.0 native executable is retained as a local fallback. The monitor addition has no new runtime dependencies and no storage or engine-control privileges. Screenshots of Monitor and Requests use mock data, not performance claims. Actual metrics depend on the selected backend and are not normalized across different inference engines.
