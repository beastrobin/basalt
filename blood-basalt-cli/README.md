# blood-basalt-cli

A minimal native streaming chat CLI written in [Blood](https://github.com/anomalyco/blood) (pre-alpha language, v0.0.21), talking to a local unauthenticated OpenAI-compatible `/v1/chat/completions` endpoint over real SSE streaming. Client-only experimental tool — not an inference engine, not a Basalt wrapper.

## Build

Pinned toolchain:
- **Blood 0.0.21** (`blood.exe`, from anomalyco/blood release)
- **clang 23.1.7+** (Blood native backend; LLVM 23.1.7 tested)
- http package pinned to `anomalyco/blood` tag `v0.0.21` commit `37743b76` (see `package.lock`)

```sh
blood check                          # type-check
blood build --release -o basalt-cli.exe
./basalt-cli.exe
```

On Windows the Blood toolchain lives at `%LOCALAPPDATA%\Programs\Blood\bin`; point `BLOOD_CC` at your clang if not on PATH.

## Usage

```
Blood basalt CLI — /model [name] list/switch  /effort <level>  /base <url>  /clear  /exit
base=http://127.0.0.1:8080 model=gpt-4o-mini effort=high
> hello
```

- Default endpoint `http://127.0.0.1:8080` (generic OpenAI-compatible loopback). Override with `/base <url>`.
- Default model `gpt-4o-mini`. Select with `/model <name>`; bare `/model` lists models from `/v1/models`.
- `/effort <low|medium|high>` sets `reasoning_effort` (ignored by servers that don't support it).
- `/clear` resets history. `/exit` quits.

## True streaming

The CLI uses `http.Client.Reactor` + incremental `read_body` (not buffered `ClientFetch`). SSE events are parsed as they arrive: multi-line `data:`, `[DONE]`, UTF-8 chars split across TCP chunks, and CRLF-terminated lines. An EOF without `[DONE]` is treated as a failed turn rather than a successful response. Tokens are echoed to stdout the moment each `delta.content` arrives.

## Error handling

- HTTP non-2xx: caught at `http.Client.open`; if the error carries `ClientError.Response { status, body }`, prints `⚠ HTTP <status>: <snippet>`.
- Broken JSON / unexpected EOF / disconnect / transport failure: caught by the REPL outer `catch`, prints `⚠ request failed (...) — turn rolled back, REPL continues`, rolls back the failed user turn from history, and returns to the prompt. The failed turn is never added to assistant history.
- `/model` list failure: prints `(model list fetch failed)` and continues.

## Scope & limitations

- **Client only.** No inference, no KV cache, no model loading. It speaks HTTP/SSE to whatever endpoint you point `/base` at.
- Blood 0.0.21 is pre-alpha; the http package API (`Client.Reactor`, `OpenedResponse.into_parts`, `read_body`) is subject to change.
- `http.Client.open` throws `ClientError.Request` (not `.Response`) for some non-2xx statuses (e.g. 500 with a content-length body), and `RequestError` carries no `status` field — so the HTTP status code is not always recoverable; the CLI falls back to a generic `⚠ request failed` message. The REPL still continues and the turn rolls back correctly.
- Multi-turn history is held in memory; no persistence. Failed turns are removed from history, including incomplete streams that already printed partial text.
- Designed and verified for plain HTTP loopback; no authentication or TLS configuration is exposed; `package.lock` pins the `tls`/`tls.io` deps for upstream parity but the CLI does not exercise them.

## Upstream notices

Blood language and the `http`/`schedule`/`tls`/`tls.io` packages are from `anomalyco/blood`, MIT licensed. See `package.lock` for pinned commits and blake3 hashes. This project is an independent client; it is not affiliated with the Basalt inference engine.

## Tests

`tests/mock_sse.py` runs a local ephemeral-port mock server. It asserts actual time-separated stdout streaming, UTF-8 split across network writes, CRLF parsing, recovery from malformed JSON, clean EOF without `[DONE]`, HTTP 500, exact failed-turn history rollback, and successful exit.

```sh
python tests/mock_sse.py [path/to/basalt-cli.exe]
```