#!/usr/bin/env python3
"""Prepare only an isolated git archive, never the original checkout."""
from pathlib import Path
import sys
root=Path(sys.argv[1])
assert (root/".bb_pin").read_text(encoding="utf-8-sig").strip()=="09a63c28966a905ba28752d74fd99a7ce970c961"
def edit(rel, anchor, replacement, marker):
    p=root/rel
    t=p.read_text(encoding="utf-8")
    if marker in t: return
    if t.count(anchor)!=1: raise RuntimeError(f"{rel}: anchor count={t.count(anchor)}")
    p.write_text(t.replace(anchor,replacement),encoding="utf-8",newline="\n")
edit("src/models/qwen4exp/load/dispatch.cpp",
 '#include "basalt/program/expert_spill.hpp"\n', '#include "basalt/program/expert_spill.hpp"\n'
 'namespace basalt::models::qwen4exp::bb88_hook {\nextern int (*serve_dispatch)(basalt::models::qwen4exp::serve::Context&);\n}\n',
 'namespace basalt::models::qwen4exp::bb88_hook')
# M115: the hook pointer's DEFINITION lives in dispatch.cpp (model_qwen4exp.lib), not only in the bridge
# DLL's bb88_bridge.cpp. The stock `basalt` CLI target links model_qwen4exp.lib but NOT bb88_bridge.cpp,
# so with the pointer only extern-declared here the stock CLI failed to link (LNK2019 unresolved
# bb88_hook::serve_dispatch). Defining it here (= nullptr) gives every linker of model_qwen4exp.lib the
# storage: the stock basalt.exe resolves it to null -> dispatch.cpp's `if (serve_dispatch)` is false ->
# the stock serve::run path, with the M115 graph trace still firing (capture.cpp is in the same lib); the
# bridge DLL links this same definition and bb88_bridge.cpp assigns &bb88_serve_hook over it at open.
# This migration rewrites the earlier extern-declaration namespace (present in the persistent stage) to
# the definition; idempotent via the definition marker.
edit("src/models/qwen4exp/load/dispatch.cpp",
 'namespace basalt::models::qwen4exp::bb88_hook {\nextern int (*serve_dispatch)(basalt::models::qwen4exp::serve::Context&);\n}\n',
 'namespace basalt::models::qwen4exp::bb88_hook {\nint (*serve_dispatch)(basalt::models::qwen4exp::serve::Context&) = nullptr;\n}\n',
 'int (*serve_dispatch)(basalt::models::qwen4exp::serve::Context&) = nullptr;')
edit("src/models/qwen4exp/load/dispatch.cpp",
 '        return basalt::models::qwen4exp::serve::run(serving);',
 '        if (basalt::models::qwen4exp::bb88_hook::serve_dispatch) return basalt::models::qwen4exp::bb88_hook::serve_dispatch(serving);\n'
 '        return basalt::models::qwen4exp::serve::run(serving);',
 'bb88_hook::serve_dispatch(serving)')
edit("src/models/qwen4exp/serve/engine.hpp",
 '    int batch_check(basalt::model::Started& started);',
 '    int batch_check(basalt::model::Started& started);\n    int warm_serving(Session& s);',
 'int warm_serving(Session& s);')
# M112: the opt-in stock-equivalent greedy req sampling configuration (BLOOD_M112_REQ_SAMPLING=1) gives the
# decode request the stock serve's greedy SamplerParams, so solo.cpp:163's per-window note_prompt stops firing
# (it only runs when r.sampling == nullptr). The stock solo read notes the whole prompt into the drafter's
# context rows via slot_read/fold_read_tail; the bridge's prefill_chunk read does not, so the bridge notes it
# once after the prefill read through a direct Session wrapper (fold_read_tail's own condition rejects a full
# prompt on a solo slot). Session is a friend of Engine, so e_.dflash2 is reachable from a Session method.
edit("src/models/qwen4exp/serve/session.hpp",
 '    bool fold_read_tail(const int32_t* tokens, int rows) override;\n',
 '    bool fold_read_tail(const int32_t* tokens, int rows) override;\n'
 '    // M112: note the whole prompt into the drafter\'s context rows directly (no fold_read_tail condition).\n'
 '    void note_prompt_raw(const int32_t* tokens, int rows);\n',
 'note_prompt_raw')
edit("src/models/qwen4exp/serve/session.cpp",
 'bool Session::fold_read_tail(const int32_t* tokens, int rows) {\n'
 '    if (rows < 1 || rows >= prompt_fold_window() || rows >= max_window() || !e_.solo_allowed() ||\n'
 '        e_.multi_gpu || e_.tp.active || e_.adapter_of(b_) >= 0) return false;\n'
 '    e_.dflash2.note_prompt(tokens, rows);\n'
 '    return true;\n'
 '}\n',
 'bool Session::fold_read_tail(const int32_t* tokens, int rows) {\n'
 '    if (rows < 1 || rows >= prompt_fold_window() || rows >= max_window() || !e_.solo_allowed() ||\n'
 '        e_.multi_gpu || e_.tp.active || e_.adapter_of(b_) >= 0) return false;\n'
 '    e_.dflash2.note_prompt(tokens, rows);\n'
 '    return true;\n'
 '}\n'
 'void Session::note_prompt_raw(const int32_t* tokens, int rows) {\n'
 '    if (rows > 0 && tokens != nullptr) e_.dflash2.note_prompt(tokens, rows);\n'
 '}\n',
 'Session::note_prompt_raw')
# M114: the verifier's stream (cs_) for the bridge's launch/sync device-timing diagnostic. PUBLIC (next to
# note_prompt_raw) so the bridge - which holds the session at the qwen4exp open - can record CUDA events on
# the actual non-blocking verify stream (cs_, verify/lifecycle.cpp:507) rather than the legacy default, which
# cs_/sh_cs_ (cudaStreamNonBlocking) do not synchronise with. e_.ver.stream() is the same stream
# Session::batch_stream() returns (session.cpp:169), but that one is protected.
edit("src/models/qwen4exp/serve/session.hpp",
 '    void note_prompt_raw(const int32_t* tokens, int rows);\n',
 '    void note_prompt_raw(const int32_t* tokens, int rows);\n'
 '    cudaStream_t verify_stream_cs() const { return e_.ver.stream(); }\n',
 'verify_stream_cs')
# M115: the compact graph-level trace harness. Verifier::capture(T) (capture.cpp:57) is the graph cache's
# decision point, called every spec window via run_begin (execution.cpp:268): a cache hit (exec_[T] already
# captured, :62) is a REPLAY, a miss is a CAPTURE (cudaStreamBeginCapture on cs_). Under
# BLOOD_M115_GRAPH_TRACE=1 it logs each window's graph event with its width T (= the verified rows that
# window), so a run's launches (cap+rep), captures, replays, rows and per-width mix are read straight off
# the trace. Both the stock serve and the Blood bridge drive this same patched Verifier, so Root runs the
# harness against either. basalt::log::warn goes to stderr; <cstdlib> for std::getenv.
edit("src/models/qwen4exp/decode/verify/capture.cpp",
 '#include <string>\n',
 '#include <string>\n#include <cstdlib>\n',
 'cstdlib')
edit("src/models/qwen4exp/decode/verify/capture.cpp",
 '    if (exec_t != nullptr && !stale_t) return true;\n',
 '    static const bool m115_trace = std::getenv("BLOOD_M115_GRAPH_TRACE") != nullptr;\n'
 '    if (exec_t != nullptr && !stale_t) {\n'
 '        if (m115_trace) basalt::log::warn("m115 graph", "rep T=%d", T);\n'
 '        return true;\n'
 '    }\n'
 '    if (m115_trace) basalt::log::warn("m115 graph", "cap T=%d", T);\n',
 'm115_trace')
p=root/"CMakeLists.txt"
t=p.read_text(encoding="utf-8")
line='include("${BB_REPO}/m86/v012-bridge.cmake")'
if line not in t: p.write_text(t+"\n"+line+"\n",encoding="utf-8",newline="\n")

# The patched archive is not an upstream checkout; pin its upstream stamp,
# and mark it dirty because the native dispatch hook is an intentional patch.
stamp = root / "cmake/git_stamp.cmake"
stamp.write_text(r"""
set(_text "#define BASALT_BENCH_GIT \"09a63c2896\"\n#define BASALT_BENCH_DIRTY 1\n")
set(_old "")
if(EXISTS ${OUT})
  file(READ ${OUT} _old)
endif()
if(NOT _old STREQUAL _text)
  file(WRITE ${OUT} "${_text}")
endif()
""", encoding="utf-8", newline="\n")
