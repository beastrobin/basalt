#!/usr/bin/env python3
# M123 CPU verification: the Qwen4 native tool-call contract.
#   Part A - parse fixtures (m89parse mode): the exact server parse+serialize path over
#     deterministic <tool_call> text. No GPU, no synthetic-mock text.
#   Part B - HTTP contract (m89chat mock server): tool rendering, tool_choice strictness,
#     tools+stream refusal, tool envelope validation, tool-result follow-up, no-tools passthrough.
# The mock bridge emits synthetic tokens (no <tool_call> markup), so Part B exercises the request
# contract + the tools_present gate; Part A exercises the parse/emission itself.
import json, os, socket, subprocess, sys, time

if len(sys.argv) < 3: raise SystemExit("usage: python verify_m123.py <built-exe> <local-qwen4-pack>")
EXE = os.path.abspath(sys.argv[1])
STAGE = os.path.dirname(EXE)
DLL = os.path.join(STAGE, "bb88_bridge.dll")
PACK = os.path.abspath(sys.argv[2])
PORT = int(os.environ.get("BLOOD_TEST_PORT", "18773"))
MODEL = "qwen4-nvfp4-blood-chat"

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.pop("BLOOD_BB88_REAL_AUTH", None)
with socket.socket() as _probe:
    _probe.bind(("127.0.0.1", PORT))
results = []
def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (("  | " + detail) if detail and not cond else ""))

# ---------------- Part A: parse fixtures ----------------
def fixture(obj):
    p = subprocess.run([EXE, PACK, "0", "m89parse"], input=json.dumps(obj).encode(),
                       capture_output=True, timeout=30)
    if p.returncode != 0:
        return None, p.returncode, p.stderr.decode("utf-8", "replace")
    try:
        return json.loads(p.stdout.decode("utf-8", "replace").strip()), 0, ""
    except Exception as e:
        return None, -1, "json decode: %s / raw=%r" % (e, p.stdout[:200])

CALL = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"

# A1 simple call
r, rc, err = fixture({"text": CALL, "declared": ["get_weather"], "tag": 42})
ok = (r is not None and r.get("malformed") is False and r.get("finish_reason") == "tool_calls"
      and r.get("content") == "" and len(r.get("tool_calls", [])) == 1)
tc = r["tool_calls"][0] if ok else {}
ok = ok and tc.get("id") == "call_m89-42-0" and tc.get("type") == "function" \
     and tc["function"]["name"] == "get_weather" \
     and json.loads(tc["function"]["arguments"]) == {"city": "Paris"}
check("A1 simple call -> tool_calls", ok, str(r))

# A2 pre-call text becomes content
PRE = "Sure! Here is the call:\n" + CALL
r, rc, err = fixture({"text": PRE, "declared": ["get_weather"], "tag": 5})
ok = (r is not None and r.get("malformed") is False and r.get("finish_reason") == "tool_calls"
      and r.get("content") == "Sure! Here is the call:\n" and len(r.get("tool_calls", [])) == 1
      and r["tool_calls"][0]["id"] == "call_m89-5-0")
check("A2 pre-call text -> content", ok, str(r))

# A3 plain text, no markup -> content, finish stop, no calls
r, rc, err = fixture({"text": "Hello there, how are you?", "declared": ["get_weather"], "tag": 6})
ok = (r is not None and r.get("malformed") is False and r.get("finish_reason") == "stop"
      and r.get("content") == "Hello there, how are you?" and r.get("tool_calls") == [])
check("A3 plain text -> content, no calls", ok, str(r))

# A4 undeclared function -> malformed (fail closed)
r, rc, err = fixture({"text": "<tool_call>\n<function=evil_fn>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
                      "declared": ["get_weather"], "tag": 7})
check("A4 undeclared function -> malformed", r is not None and r.get("malformed") is True, str(r))

# A5 missing </tool_call> -> malformed
r, rc, err = fixture({"text": "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>",
                      "declared": ["get_weather"], "tag": 8})
check("A5 no </tool_call> -> malformed", r is not None and r.get("malformed") is True, str(r))

# A6 missing </function> -> malformed
r, rc, err = fixture({"text": "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>",
                      "declared": ["get_weather"], "tag": 9})
check("A6 no </function> -> malformed", r is not None and r.get("malformed") is True, str(r))

# A7 duplicate parameter -> malformed
DUP = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=city>\nLondon\n</parameter>\n</function>\n</tool_call>"
r, rc, err = fixture({"text": DUP, "declared": ["get_weather"], "tag": 10})
check("A7 duplicate parameter -> malformed", r is not None and r.get("malformed") is True, str(r))

# A8 two calls -> two tool_calls, ids tagged by index
TWO = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n"
       "<tool_call>\n<function=get_time>\n<parameter=zone>\nUTC\n</parameter>\n</function>\n</tool_call>")
r, rc, err = fixture({"text": TWO, "declared": ["get_weather", "get_time"], "tag": 77})
ok = (r is not None and r.get("malformed") is False and r.get("finish_reason") == "tool_calls"
      and len(r.get("tool_calls", [])) == 2
      and r["tool_calls"][0]["id"] == "call_m89-77-0" and r["tool_calls"][0]["function"]["name"] == "get_weather"
      and r["tool_calls"][1]["id"] == "call_m89-77-1" and r["tool_calls"][1]["function"]["name"] == "get_time"
      and json.loads(r["tool_calls"][1]["function"]["arguments"]) == {"zone": "UTC"})
check("A8 two calls -> tagged unique ids", ok, str(r))

# A9 no parameters -> empty JSON object arguments
NOP = "<tool_call>\n<function=get_time>\n</function>\n</tool_call>"
r, rc, err = fixture({"text": NOP, "declared": ["get_time"], "tag": 11})
ok = (r is not None and r.get("malformed") is False and len(r.get("tool_calls", [])) == 1
      and r["tool_calls"][0]["function"]["name"] == "get_time"
      and json.loads(r["tool_calls"][0]["function"]["arguments"]) == {})
check("A9 no parameters -> {}", ok, str(r))

# A10 multiline parameter value preserved
ML = "<tool_call>\n<function=write>\n<parameter=text>\nline1\nline2\n</parameter>\n</function>\n</tool_call>"
r, rc, err = fixture({"text": ML, "declared": ["write"], "tag": 12})
ok = (r is not None and r.get("malformed") is False
      and json.loads(r["tool_calls"][0]["function"]["arguments"]) == {"text": "line1\nline2"})
check("A10 multiline value preserved", ok, str(r))

# A11 unique ids across requests carry the request tag
r1, _, _ = fixture({"text": CALL, "declared": ["get_weather"], "tag": 1})
r2, _, _ = fixture({"text": CALL, "declared": ["get_weather"], "tag": 99})
ok = (r1 is not None and r2 is not None
      and r1["tool_calls"][0]["id"] == "call_m89-1-0" and r2["tool_calls"][0]["id"] == "call_m89-99-0"
      and r1["tool_calls"][0]["id"] != r2["tool_calls"][0]["id"])
check("A11 ids unique per request tag", ok, "%s vs %s" % (r1, r2))

# ---------------- Part B: HTTP contract (mock server) ----------------
def http_req(method, path, body=None, port=PORT):
    s = socket.create_connection(("127.0.0.1", port), timeout=15)
    body_b = body.encode("utf-8") if body else b""
    req = ("%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nOrigin: http://127.0.0.1:%d\r\n"
           "Content-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"
           % (method, path, port, port, len(body_b))).encode() + body_b
    s.sendall(req)
    resp = b""
    while True:
        try:
            chunk = s.recv(65536)
        except socket.timeout:
            break
        if not chunk:
            break
        resp += chunk
    s.close()
    head, _, b = resp.partition(b"\r\n\r\n")
    try:
        status = int(head.split(b" ")[1])
    except Exception:
        return 0, resp.decode("utf-8", "replace")
    return status, b.decode("utf-8", "replace")

def chat_body(messages, tools=None, tool_choice=None, stream=None, max_tokens=16):
    o = {"model": MODEL, "messages": messages, "max_tokens": max_tokens}
    if tools is not None: o["tools"] = tools
    if tool_choice is not None: o["tool_choice"] = tool_choice
    if stream is not None: o["stream"] = stream
    return json.dumps(o)

WEATHER = [{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
UMSG = [{"role": "user", "content": "What is the weather in Paris?"}]

# launch the mock server
env = dict(os.environ); env["BLOOD_M89_PORT"] = str(PORT); env["CUDA_VISIBLE_DEVICES"] = "-1"
srv = subprocess.Popen([EXE, PACK, "0", "m89chat"], cwd=STAGE, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
up = False
for _ in range(60):
    try:
        socket.create_connection(("127.0.0.1", PORT), timeout=2).close(); up = True; break
    except OSError:
        time.sleep(0.5)
check("B0 server listening on %d" % PORT, up)

try:
    # B1 models
    st, body = http_req("GET", "/v1/models")
    check("B1 /v1/models 200", st == 200 and MODEL in body, "st=%d" % st)

    # B2 normal chat (no tools)
    st, body = http_req("POST", "/v1/chat/completions", chat_body(UMSG))
    j = json.loads(body) if st == 200 else {}
    pt_plain = j.get("usage", {}).get("prompt_tokens", 0)
    ok = (st == 200 and j.get("choices", [{}])[0].get("message", {}).get("content") is not None
          and pt_plain > 0)
    check("B2 normal chat 200 + content", ok, "st=%d pt=%d" % (st, pt_plain))

    # B3 tools request renders the tool block (prompt_tokens grows)
    st, body = http_req("POST", "/v1/chat/completions", chat_body(UMSG, tools=WEATHER))
    j = json.loads(body) if st == 200 else {}
    pt_tools = j.get("usage", {}).get("prompt_tokens", 0)
    check("B3 tools request 200 + prompt_tokens grows", st == 200 and pt_tools > pt_plain,
          "st=%d plain=%d tools=%d" % (st, pt_plain, pt_tools))

    # B4 tool_choice auto accepted
    st, body = http_req("POST", "/v1/chat/completions", chat_body(UMSG, tools=WEATHER, tool_choice="auto"))
    check("B4 tool_choice=auto 200", st == 200, "st=%d %s" % (st, body[:120]))

    # B5 tool_choice required refused
    st, _ = http_req("POST", "/v1/chat/completions", chat_body(UMSG, tools=WEATHER, tool_choice="required"))
    check("B5 tool_choice=required 400", st == 400, "st=%d" % st)

    # B6 tool_choice none refused
    st, _ = http_req("POST", "/v1/chat/completions", chat_body(UMSG, tools=WEATHER, tool_choice="none"))
    check("B6 tool_choice=none 400", st == 400, "st=%d" % st)

    # B7 named (object) tool_choice refused
    st, _ = http_req("POST", "/v1/chat/completions", chat_body(UMSG, tools=WEATHER,
                    tool_choice={"type": "function", "function": {"name": "get_weather"}}))
    check("B7 named tool_choice 400", st == 400, "st=%d" % st)

    # B8 tool_choice without tools refused
    st, _ = http_req("POST", "/v1/chat/completions", chat_body(UMSG, tool_choice="auto"))
    check("B8 tool_choice w/o tools 400", st == 400, "st=%d" % st)

    # B9 (M125): tools+stream is now served - the genuine SSE tool_calls delta lane (buffered until
    # parsed); M123 refused it 400 until the deltas existed.
    st, body = http_req("POST", "/v1/chat/completions", chat_body(UMSG, tools=WEATHER, stream=True))
    check("B9 tools+stream served (M125 SSE lane)", st == 200 and "data:" in body, "st=%d" % st)

    # B10 malformed tool envelope (type != function) refused
    st, _ = http_req("POST", "/v1/chat/completions", chat_body(UMSG,
                    tools=[{"type": "bash", "function": {"name": "x"}}]))
    check("B10 tool envelope type!=function 400", st == 400, "st=%d" % st)

    # B10b tool missing function.name refused
    st, _ = http_req("POST", "/v1/chat/completions", chat_body(UMSG,
                    tools=[{"type": "function", "function": {"parameters": {}}}]))
    check("B10b tool missing name 400", st == 400, "st=%d" % st)

    # B11 tool-result follow-up (assistant tool_calls + role=tool) renders
    hist = [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_m89-1-0", "type": "function",
             "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "call_m89-1-0", "content": "Sunny, 22C"},
    ]
    st, body = http_req("POST", "/v1/chat/completions", chat_body(hist, tools=WEATHER))
    check("B11 tool-result follow-up 200", st == 200, "st=%d %s" % (st, body[:120]))

    # B12 stream without tools still works (SSE)
    st, body = http_req("POST", "/v1/chat/completions", chat_body(UMSG, stream=True))
    check("B12 no-tools stream 200 SSE", st == 200 and ("data:" in body or "tool_calls" in body),
          "st=%d" % st)
finally:
    srv.terminate()
    try: srv.wait(timeout=10)
    except Exception: srv.kill()

npass = sum(1 for _, c, _ in results if c)
print("\n==== M123 verify: %d/%d ====" % (npass, len(results)))
sys.exit(0 if npass == len(results) else 1)