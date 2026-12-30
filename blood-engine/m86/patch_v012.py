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
edit("src/models/qwen4exp/load/dispatch.cpp",
 '        return basalt::models::qwen4exp::serve::run(serving);',
 '        if (basalt::models::qwen4exp::bb88_hook::serve_dispatch) return basalt::models::qwen4exp::bb88_hook::serve_dispatch(serving);\n'
 '        return basalt::models::qwen4exp::serve::run(serving);',
 'bb88_hook::serve_dispatch(serving)')
edit("src/models/qwen4exp/serve/engine.hpp",
 '    int batch_check(basalt::model::Started& started);',
 '    int batch_check(basalt::model::Started& started);\n    int warm_serving(Session& s);',
 'int warm_serving(Session& s);')
p=root/"CMakeLists.txt"
t=p.read_text(encoding="utf-8")
line='include("${BB_REPO}/m86/v012-bridge.cmake")'
if line not in t: p.write_text(t+"\n"+line+"\n",encoding="utf-8",newline="\n")
