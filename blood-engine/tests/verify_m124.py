#!/usr/bin/env python3
# M124 CPU verification: the Qwen4 tool-call boundary specials survive decode.
# Root's GPU hit: the model writes <tool_call> / </tool_call> as SPECIAL tokens (248058 / 248059
# on this pack), and bb_qwen_tok_decode skipped is_special - so the decoded reply lost the outer
# delimiters and the parser never saw a call. The fix preserves the tool-call boundary specials
# (identified by their own vocab literal, not a hardcoded id) on a tool request; every other
# special (think / im_end / endoftext / bos) stays suppressed, and the no-tools lane decodes
# exactly as before (preserve=0).
#
# These tests run the REAL pack tokenizer (m89tok): encode_chat the text (parse_special, so
# <tool_call> becomes its special id), decode the ids back, run the server parse. No GPU.
import json, os, subprocess, sys

if len(sys.argv) < 3: raise SystemExit("usage: python verify_m124.py <built-exe> <local-qwen4-pack>")
EXE = os.path.abspath(sys.argv[1])
STAGE = os.path.dirname(EXE)
PACK = os.path.abspath(sys.argv[2])
# this pack's special ids (from tokenizer/vocab.json): <tool_call>=248058, </tool_call>=248059,
# \n (metaspace C-cedilla)=198, <|im_end|>=248046, </think>=248069, <|endoftext|>=248044.
OPEN, CLOSE, NL, IM_END, THINK, EOT = 248058, 248059, 198, 248046, 248069, 248044

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.pop("BLOOD_BB88_REAL_AUTH", None)
results = []
def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (("  | " + detail) if detail and not cond else ""))

def tok(obj):
    p = subprocess.run([EXE, PACK, "0", "m89tok"], input=json.dumps(obj).encode(),
                       capture_output=True, timeout=60)
    if p.returncode != 0:
        return None, p.returncode, p.stderr.decode("utf-8", "replace")
    try:
        return json.loads(p.stdout.decode("utf-8", "replace").strip()), 0, ""
    except Exception as e:
        return None, -1, "json: %s raw=%r" % (e, p.stdout[:200])

CALL = "<tool_call>\n<function=lookup_city_code>\n<parameter=city>\nShanghai\n</parameter>\n</function>\n</tool_call>"

# T1 the GPU scenario: ordinary pre-call text + a tool call, preserve=1 (tool request).
r, rc, err = tok({"text": "Sure!\n" + CALL, "declared": ["lookup_city_code"], "tag": 5, "preserve": 1})
ok = (r is not None and OPEN in r["ids"] and CLOSE in r["ids"] and r["ids"].count(NL) >= 2
      and r["decoded"] == "Sure!\n" + CALL and r["malformed"] is False
      and r["finish_reason"] == "tool_calls" and r["content"] == "Sure!\n"
      and len(r["tool_calls"]) == 1 and r["tool_calls"][0]["id"] == "call_m89-5-0"
      and r["tool_calls"][0]["function"]["name"] == "lookup_city_code"
      and json.loads(r["tool_calls"][0]["function"]["arguments"]) == {"city": "Shanghai"})
check("T1 real-tokenizer tool call (pre-call text) -> parsed", ok, str(r)[:300] if r else err)

# T2 no pre-call text: content empty, the call parsed.
r, rc, err = tok({"text": CALL, "declared": ["lookup_city_code"], "tag": 9, "preserve": 1})
ok = (r is not None and r["decoded"] == CALL and r["malformed"] is False
      and r["finish_reason"] == "tool_calls" and r["content"] == ""
      and len(r["tool_calls"]) == 1 and r["tool_calls"][0]["function"]["name"] == "lookup_city_code")
check("T2 bare tool call -> content empty, parsed", ok, str(r)[:200] if r else err)

# T3 the no-tools decode (preserve=0): the boundary specials are skipped exactly as before, so the
# parser sees neither delimiter (the original behaviour, now gated to the no-tools lane only).
r, rc, err = tok({"text": "Sure!\n" + CALL, "declared": ["lookup_city_code"], "tag": 5, "preserve": 0})
ok = (r is not None and "<tool_call>" not in r["decoded"] and "</tool_call>" not in r["decoded"]
      and r["malformed"] is False and r["tool_calls"] == [] and r["finish_reason"] == "stop"
      and "<function=lookup_city_code>" in r["content"])
check("T3 preserve=0 (no-tools) skips the delimiters", ok, str(r)[:250] if r else err)

# T4 hidden-control behavior preserved: a trailing <|im_end|> (248046) stays suppressed even with
# preserve=1 (only the tool-call boundary literals are un-skipped).
r, rc, err = tok({"text": CALL + "<|im_end|>", "declared": ["lookup_city_code"], "tag": 6, "preserve": 1})
ok = (r is not None and IM_END in r["ids"] and "<|im_end|>" not in r["decoded"]
      and r["malformed"] is False and r["finish_reason"] == "tool_calls" and len(r["tool_calls"]) == 1)
check("T4 im_end stays hidden (preserve=1)", ok, str(r)[:250] if r else err)

# T5 </think> (248069) also stays hidden with preserve=1.
r, rc, err = tok({"text": CALL + "</think>", "declared": ["lookup_city_code"], "tag": 7, "preserve": 1})
ok = (r is not None and THINK in r["ids"] and "</think>" not in r["decoded"]
      and r["malformed"] is False and len(r["tool_calls"]) == 1)
check("T5 think stays hidden (preserve=1)", ok, str(r)[:250] if r else err)

# T6 two calls in one reply, both parsed, ids tagged by index.
TWO = ("<tool_call>\n<function=lookup_city_code>\n<parameter=city>\nShanghai\n</parameter>\n</function>\n</tool_call>\n"
       "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>")
r, rc, err = tok({"text": TWO, "declared": ["lookup_city_code", "get_weather"], "tag": 77, "preserve": 1})
ok = (r is not None and r["malformed"] is False and len(r["tool_calls"]) == 2
      and r["tool_calls"][0]["id"] == "call_m89-77-0" and r["tool_calls"][0]["function"]["name"] == "lookup_city_code"
      and r["tool_calls"][1]["id"] == "call_m89-77-1" and r["tool_calls"][1]["function"]["name"] == "get_weather"
      and json.loads(r["tool_calls"][1]["function"]["arguments"]) == {"city": "Paris"})
check("T6 two calls -> tagged unique ids", ok, str(r)[:300] if r else err)

# T7 undeclared function -> malformed (fail closed), real tokenizer round-trip.
r, rc, err = tok({"text": "<tool_call>\n<function=evil_fn>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
                  "declared": ["lookup_city_code"], "tag": 8, "preserve": 1})
check("T7 undeclared function -> malformed", r is not None and r["malformed"] is True, str(r)[:200] if r else err)

# T8 plain prose (no tool call) through the real tokenizer + parser -> content, no calls.
r, rc, err = tok({"text": "The capital of France is Paris.", "declared": ["lookup_city_code"], "tag": 3, "preserve": 1})
ok = (r is not None and r["malformed"] is False and r["finish_reason"] == "stop"
      and r["content"] == "The capital of France is Paris." and r["tool_calls"] == [])
check("T8 plain prose -> content, no calls", ok, str(r)[:200] if r else err)

# T9 the newline inside the call is the real \n (token 198 decodes via the undone byte alphabet).
r, rc, err = tok({"text": CALL, "declared": ["lookup_city_code"], "tag": 4, "preserve": 1})
ok = (r is not None and r["decoded"].count("\n") == 6 and "Ċ" not in r["decoded"])
check("T9 newlines decode to \\n (not the metaspace C-cedilla)", ok, repr(r["decoded"]) if r else err)

npass = sum(1 for _, c, _ in results if c)
print("\n==== M124 verify: %d/%d ====" % (npass, len(results)))
sys.exit(0 if npass == len(results) else 1)