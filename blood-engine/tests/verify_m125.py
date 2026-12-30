#!/usr/bin/env python3
# M125 CPU verification: the genuine OpenAI-compatible SSE tool_calls delta lane for Qwen4.
#   Part S - m89stream (real pack tokenizer): encode_chat the text (parse_special, so <tool_call>
#     becomes its special id 248058), decode the ids back with the boundary specials preserved,
#     parse, and the exact SSE lane the server emits is printed raw. No GPU, no socket.
#   Part H - HTTP mock stream contract (m89chat mock server): tools+stream is served (not 400),
#     SSE headers + role chunk + buffered emission + finish + [DONE]; tool_choice stays strict
#     (auto 200 / required 400); the no-tools incremental SSE path is unchanged.
# The mock bridge emits synthetic tokens (no <tool_call>), so Part H exercises the tools+stream
# wiring + the buffered plain-text-on-tools path; the tool_calls delta lane itself is Part S.
import json, os, socket, subprocess, sys, time

if len(sys.argv) < 3: raise SystemExit("usage: python verify_m125.py <built-exe> <local-qwen4-pack>")
EXE = os.path.abspath(sys.argv[1])
STAGE = os.path.dirname(EXE)
PACK = os.path.abspath(sys.argv[2])
PORT = int(os.environ.get("BLOOD_TEST_PORT", "18775"))
MODEL = "qwen4-nvfp4-blood-chat"
NL = chr(10)

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.pop("BLOOD_BB88_REAL_AUTH", None)
with socket.socket() as _probe:
    _probe.bind(("127.0.0.1", PORT))
results = []
def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (("  | " + detail) if detail and not cond else ""))

def stream_fixture(obj):
    p = subprocess.run([EXE, PACK, "0", "m89stream"], input=json.dumps(obj).encode(),
                       capture_output=True, timeout=60)
    if p.returncode != 0:
        return None, False
    return parse_sse(p.stdout.decode("utf-8", "replace"))

def parse_sse(text):
    """Return (chunks, done). chunks = list of (delta_dict_or_error, finish_reason)."""
    chunks = []
    done = False
    for line in text.split(NL):
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            done = True
            continue
        j = json.loads(payload)
        if "error" in j:
            chunks.append(({"error": j["error"]}, None))
        else:
            ch = j["choices"][0]
            chunks.append((ch["delta"], ch["finish_reason"]))
    return chunks, done

def call_text(fn, param, val, pre=""):
    segs = ([pre] if pre else []) + ["<tool_call>", "<function=%s>" % fn, "<parameter=%s>" % param,
                                     val, "</parameter>", "</function>", "</tool_call>"]
    return NL.join(segs)

# ---------------- Part S: m89stream real-tokenizer SSE lane ----------------
# S1 pre-call text + a call: role chunk, content delta (pre-call), tool_calls delta, finish tool_calls, [DONE]
chunks, done = stream_fixture({"text": call_text("lookup_city_code", "city", "Shanghai", pre="Sure!"),
                               "declared": ["lookup_city_code"], "tag": 5})
ok = (chunks is not None and len(chunks) == 4 and done
      and chunks[0][0] == {"role": "assistant", "content": ""}
      and chunks[1][0] == {"content": "Sure!" + NL}
      and chunks[2][0].get("tool_calls", [{}])[0].get("index") == 0
      and chunks[2][0]["tool_calls"][0]["id"] == "call_m89-5-0"
      and chunks[2][0]["tool_calls"][0]["type"] == "function"
      and chunks[2][0]["tool_calls"][0]["function"]["name"] == "lookup_city_code"
      and json.loads(chunks[2][0]["tool_calls"][0]["function"]["arguments"]) == {"city": "Shanghai"}
      and chunks[3][1] == "tool_calls")
check("S1 pre-call text + call -> role/content/tool_calls/finish/[DONE]", ok, str(chunks)[:300] if chunks else "None")

# S2 bare call: no content delta (pre-call empty), role + tool_calls + finish + [DONE]
chunks, done = stream_fixture({"text": call_text("lookup_city_code", "city", "Shanghai"),
                               "declared": ["lookup_city_code"], "tag": 6})
ok = (chunks is not None and len(chunks) == 3 and done
      and chunks[0][0] == {"role": "assistant", "content": ""}
      and chunks[1][0]["tool_calls"][0]["id"] == "call_m89-6-0"
      and chunks[2][1] == "tool_calls")
check("S2 bare call -> no content delta, tool_calls, finish", ok, str(chunks)[:250] if chunks else "None")

# S3 malformed (missing </function>): role chunk + SSE error event + [DONE], no tool_calls
bad = NL.join(["<tool_call>", "<function=lookup_city_code>", "<parameter=city>", "Shanghai",
               "</parameter>", "", "</tool_call>"])
chunks, done = stream_fixture({"text": bad, "declared": ["lookup_city_code"], "tag": 7})
ok = (chunks is not None and done and len(chunks) == 2
      and chunks[0][0] == {"role": "assistant", "content": ""}
      and "error" in chunks[1][0] and chunks[1][1] is None)
check("S3 malformed -> SSE error event, no deceptive tool_calls", ok, str(chunks)[:250] if chunks else "None")

# S4 plain text on a tools request: buffered content delta + finish stop + [DONE]
chunks, done = stream_fixture({"text": "The weather is sunny.", "declared": ["lookup_city_code"], "tag": 8})
ok = (chunks is not None and len(chunks) == 3 and done
      and chunks[0][0] == {"role": "assistant", "content": ""}
      and chunks[1][0] == {"content": "The weather is sunny."}
      and chunks[2][1] == "stop")
check("S4 plain text on tools request -> buffered content, finish stop", ok, str(chunks)[:250] if chunks else "None")

# S5 two calls: two indexed tool_calls deltas, finish tool_calls
two = (call_text("lookup_city_code", "city", "Shanghai") + NL +
       call_text("get_weather", "city", "Paris"))
chunks, done = stream_fixture({"text": two, "declared": ["lookup_city_code", "get_weather"], "tag": 77})
ok = (chunks is not None and done
      and chunks[1][0]["tool_calls"][0]["index"] == 0 and chunks[1][0]["tool_calls"][0]["id"] == "call_m89-77-0"
      and chunks[2][0]["tool_calls"][0]["index"] == 1 and chunks[2][0]["tool_calls"][0]["id"] == "call_m89-77-1"
      and chunks[2][0]["tool_calls"][0]["function"]["name"] == "get_weather"
      and chunks[3][1] == "tool_calls")
check("S5 two calls -> indexed tool_calls deltas", ok, str(chunks)[:300] if chunks else "None")

# S6 undeclared function -> SSE error event
chunks, done = stream_fixture({"text": call_text("evil_fn", "x", "1"), "declared": ["lookup_city_code"], "tag": 9})
ok = (chunks is not None and done and any("error" in c[0] for c in chunks))
check("S6 undeclared function -> error event", ok, str(chunks)[:200] if chunks else "None")

# S7 ids unique per request tag
c5, _ = stream_fixture({"text": call_text("f", "p", "v"), "declared": ["f"], "tag": 5})
c99, _ = stream_fixture({"text": call_text("f", "p", "v"), "declared": ["f"], "tag": 99})
ok = (c5[1][0]["tool_calls"][0]["id"] == "call_m89-5-0" and c99[1][0]["tool_calls"][0]["id"] == "call_m89-99-0")
check("S7 call ids unique per request tag", ok, "%s vs %s" % (c5[1][0] if len(c5) > 1 else c5, c99[1][0] if len(c99) > 1 else c99))

# S8 no raw XML leaked: the content delta carries only the pre-call text; the <tool_call> markup is
# entirely in tool_calls.function (clean OpenAI structure).
chunks, done = stream_fixture({"text": call_text("lookup_city_code", "city", "Shanghai", pre="Hi there."),
                               "declared": ["lookup_city_code"], "tag": 3})
content_delta = chunks[1][0].get("content", "") if len(chunks) > 1 else ""
tc = chunks[2][0]["tool_calls"][0] if len(chunks) > 2 else {}
ok = ("<tool_call>" not in content_delta and "<function=" not in content_delta
      and content_delta == "Hi there." + NL
      and tc["function"]["name"] == "lookup_city_code"
      and "<" not in tc["function"]["arguments"])
check("S8 no raw XML in content; clean tool_calls.function", ok, "content=%r tc=%s" % (content_delta, tc))

# ---------------- Part H: HTTP mock stream contract ----------------
def http_raw(method, path, body=None, port=PORT):
    s = socket.create_connection(("127.0.0.1", port), timeout=20)
    bb = body.encode("utf-8") if body else b""
    req = ("%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nOrigin: http://127.0.0.1:%d\r\n"
           "Content-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"
           % (method, path, port, port, len(bb))).encode() + bb
    s.sendall(req)
    resp = b""
    s.settimeout(20)
    while True:
        try:
            c = s.recv(65536)
        except socket.timeout:
            break
        if not c:
            break
        resp += c
    s.close()
    head, _, b = resp.partition(b"\r\n\r\n")
    try:
        status = int(head.split(b" ")[1])
    except Exception:
        return 0, head.decode("utf-8", "replace"), b.decode("utf-8", "replace")
    return status, head.decode("utf-8", "replace"), b.decode("utf-8", "replace")

def chat_body(messages, tools=None, tool_choice=None, stream=None, max_tokens=16):
    o = {"model": MODEL, "messages": messages, "max_tokens": max_tokens}
    if tools is not None: o["tools"] = tools
    if tool_choice is not None: o["tool_choice"] = tool_choice
    if stream is not None: o["stream"] = stream
    return json.dumps(o)

WEATHER = [{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
UMSG = [{"role": "user", "content": "What is the weather in Paris?"}]

env = dict(os.environ); env["BLOOD_M89_PORT"] = str(PORT); env["CUDA_VISIBLE_DEVICES"] = "-1"
srv = subprocess.Popen([EXE, PACK, "0", "m89chat"], cwd=STAGE, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
up = False
for _ in range(60):
    try:
        socket.create_connection(("127.0.0.1", PORT), timeout=2).close(); up = True; break
    except OSError:
        time.sleep(0.5)
check("H0 mock server listening on %d" % PORT, up)

try:
    # H1 tools+stream served (not 400): SSE headers + role chunk + buffered emission + finish + [DONE]
    st, head, body = http_raw("POST", "/v1/chat/completions", chat_body(UMSG, tools=WEATHER, stream=True))
    chunks, done = parse_sse(body) if st == 200 else ([], False)
    ok = (st == 200 and "text/event-stream" in head and chunks and done
          and chunks[0][0] == {"role": "assistant", "content": ""})
    check("H1 tools+stream served: SSE headers + role chunk + [DONE]", ok, "st=%d done=%s n=%d" % (st, done, len(chunks)))

    # H2 tool_choice auto + stream -> 200 SSE
    st, head, body = http_raw("POST", "/v1/chat/completions", chat_body(UMSG, tools=WEATHER, tool_choice="auto", stream=True))
    check("H2 tool_choice=auto + stream 200 SSE", st == 200 and "text/event-stream" in head, "st=%d" % st)

    # H3 tool_choice required + stream -> 400 (strict tool_choice preserved)
    st, head, body = http_raw("POST", "/v1/chat/completions", chat_body(UMSG, tools=WEATHER, tool_choice="required", stream=True))
    check("H3 tool_choice=required + stream 400", st == 400, "st=%d" % st)

    # H4 no-tools stream: incremental SSE unchanged (role chunk + content deltas + finish + [DONE])
    st, head, body = http_raw("POST", "/v1/chat/completions", chat_body(UMSG, stream=True))
    chunks, done = parse_sse(body) if st == 200 else ([], False)
    has_content = any(c[0].get("content") for c in chunks if isinstance(c[0], dict))
    ok = (st == 200 and "text/event-stream" in head and done and chunks
          and chunks[0][0] == {"role": "assistant", "content": ""} and has_content)
    check("H4 no-tools stream incremental SSE unchanged", ok, "st=%d n=%d done=%s" % (st, len(chunks), done))

    # H5 tools+stream with a tool-result follow-up history -> 200 SSE
    hist = [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_m89-1-0", "type": "function",
             "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "call_m89-1-0", "content": "SAPPHIRE-42"},
    ]
    st, head, body = http_raw("POST", "/v1/chat/completions", chat_body(hist, tools=WEATHER, stream=True))
    chunks, done = parse_sse(body) if st == 200 else ([], False)
    check("H5 tools+stream tool-result follow-up 200 SSE", st == 200 and done and chunks,
          "st=%d done=%s" % (st, done))
finally:
    srv.terminate()
    try: srv.wait(timeout=10)
    except Exception: srv.kill()

npass = sum(1 for _, c, _ in results if c)
print("\n==== M125 verify: %d/%d ====" % (npass, len(results)))
sys.exit(0 if npass == len(results) else 1)