"""Check actual CMake compile/link graph and source bytes before native build.
Usage: python -B verify-native-candidate.py --src ROOT --build BUILD --commit SHA
Configure with CMAKE_EXPORT_COMPILE_COMMANDS=ON and file-api codemodel-v2.
No device access, no execution of generated binaries. Optionally --require-sidecars
also records the two freshly built DLL/import-lib pairs (hashes are not by
themselves proof of their source build). JSON output can be saved via --out.
"""
import argparse, hashlib, json, re, subprocess
from pathlib import Path

a=argparse.ArgumentParser(description=__doc__)
a.add_argument("--src",required=True,type=Path)
a.add_argument("--build",required=True,type=Path)
a.add_argument("--commit",required=True)
a.add_argument("--out",type=Path)
a.add_argument("--require-sidecars",action="store_true")
args=a.parse_args()
src=args.src.resolve(); build=args.build.resolve()
def git(*cmd):
    return subprocess.check_output(["git","-C",str(src),*cmd])
commit=git("rev-parse",args.commit).decode().strip()
head=git("rev-parse","HEAD").decode().strip()
errors=[]
if head!=commit: errors.append("source HEAD is not requested commit")
tree={}
for rec in git("ls-tree","-r","-z",commit).split(b"\0"):
    if not rec: continue
    info,path=rec.split(b"\t",1)
    mode,kind,blob=info.decode().split()
    if kind=="blob": tree[path.decode()]=blob
def blobhash(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
def relevant(p):
    return p=="CMakeLists.txt" or p.startswith(("src/","include/","cmake/","tools/vision/")) or (
        p.startswith(("blood-engine/app/","blood-engine/m193-lib/src/","blood-engine/m139-shared-engine/src/",
            "blood-engine/m88/src/","blood-engine/m279-stq-vision-merge/m287-mmproj/",
            "blood-engine/m279-stq-vision-merge/m299-video-routing/")) and
        (p.endswith((".c",".cpp",".h",".hpp",".blood",".def",".lock")) or p.endswith("package.blood"))) or p in (
        "blood-engine/m193-lib/package.blood","blood-engine/m193-lib/m193.h",
        "blood-engine/m139-shared-engine/v012-bridge-m139.def")
def verify(p):
    f=src/p
    if not f.is_file():errors.append("missing source "+p);return
    raw=f.read_bytes()
    expected=tree[p]
    if blobhash(raw)!=expected and blobhash(raw.replace(b"\r\n",b"\n"))!=expected:
        errors.append("source bytes mismatch "+p)
checked={p for p in tree if relevant(p)}
for p in sorted(checked):verify(p)
cc=json.loads((build/"compile_commands.json").read_text(encoding="utf-8"))
commands={}
for item in cc:
    f=Path(item["file"]).resolve()
    if not f.is_relative_to(src):
        if not f.is_relative_to(build):errors.append("compile input outside source/build: "+str(f))
        continue
    rel=f.relative_to(src).as_posix()
    if rel not in tree:
        if not f.is_relative_to(build):errors.append("untracked compile input "+rel)
        continue
    if rel not in checked:verify(rel);checked.add(rel)
    if Path(item["directory"]).resolve()!=build:
        errors.append("compile working directory not expected build: "+rel)
    commands.setdefault(rel,[]).append(item["command"])
units=[
"b3_conversation_policy","sol_slot_kv",
"m306_blood_restore","m309_blood_expert_cache","m312_blood_expert_cache_admit","m310_blood_tier_reclaim","m311_blood_fetch_scratch",
"mf35_deepseek41_session_host_orchestration","mf36_mistral5_session_host_lifecycle",
"mf37_glm5next_host_scheduling_metadata","mf38_deepseek41_session_step_host_lifecycle",
"mf39_mistral5_work_layout_batch_scratch_prompt_routing","mf40_gemma4_session_batch_adapter_planning",
"mf41_ernie55_pack_loader_metadata","mf42_inkling2_cpu_experts_adapter_lifecycle",
"mf43_qwen35_block_drafter_meta","mf44_ernie55_session_ring_lifecycle","mf45_inkling2_dflash2_dspark_host_planning",
"mf_mistral_kv_owner","glm_ring_route","glm_forward_state","mf67_69_glm_host","mf57_glm5next_pack_host","mf58_glm5next_adapter_host","mf59_glm5next_prompt_moe_host","mf60_ernie55_session_host","mf61_ernie55_dspark_host","mf65_ernie55_session_init_card_host",
"m315_blood_direct_load","m316_blood_merge_table","m317_blood_vocab_unspell","m318_blood_direct_read","m319_blood_loader_read","m320_blood_loader_file_open","m321_blood_loader_staging","m322_blood_filedreads_consumer","m323_blood_loader_task_dispatch","m324_blood_merges_parse","m325_blood_staged_batch","sol_filereads_buffered"]
MF39="BLOOD_MF39_MISTRAL5_WORK_LAYOUT_BATCH_SCRATCH_PROMPT_ROUTING"
MF40="BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING"
NATIVE_LATE={
    "m315_blood_direct_load":("expert_tier","BLOOD_M315_DIRECT_LOAD"),
    "m316_blood_merge_table":("tokenizer","BLOOD_M316_MERGE_TABLE"),
    "m317_blood_vocab_unspell":("tokenizer","BLOOD_M317_VOCAB_UNSPELL"),
    "m318_blood_direct_read":("core","BLOOD_M318_DIRECT_READ"),
    "m319_blood_loader_read":("core","BLOOD_M319_LOADER_READ"),
    "m320_blood_loader_file_open":("core","BLOOD_M320_LOADER_FILE_OPEN"),
    "m321_blood_loader_staging":("core","BLOOD_M321_LOADER_STAGING"),
    "m322_blood_filedreads_consumer":("core","BLOOD_M322_FILEREADS_CONSUMER"),
    "m323_blood_loader_task_dispatch":("core","BLOOD_M323_LOADER_TASK_DISPATCH"),
    "m324_blood_merges_parse":("tokenizer","BLOOD_M324_MERGES_PARSE"),
    "m325_blood_staged_batch":("core","BLOOD_M325_STAGED_BATCH"),
    "sol_filereads_buffered":("core","BLOOD_SOL_FILEREADS_BUFFERED"),
}
FAMILY_FLAGS={'mf_mistral_kv_owner':'BLOOD_MF_MISTRAL_KV_OWNER','glm_ring_route':'BLOOD_GLM_RING_ROUTE','glm_forward_state':'BLOOD_GLM_FORWARD_STATE','mf67_69_glm_host':'BLOOD_MF67_69_GLM_HOST','mf57_glm5next_pack_host': 'BLOOD_MF57_GLM5NEXT_PACK_HOST', 'mf58_glm5next_adapter_host': 'BLOOD_MF58_GLM5NEXT_ADAPTER_HOST', 'mf59_glm5next_prompt_moe_host': 'BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST', 'mf60_ernie55_session_host': 'BLOOD_MF60_ERNIE55_SESSION_HOST', 'mf61_ernie55_dspark_host': 'BLOOD_MF61_ERNIE55_DSPARK_HOST', 'mf65_ernie55_session_init_card_host': 'BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST'}
STRICT_FLAGS=set(FAMILY_FLAGS.values())|{MF39,MF40,"BLOOD_M312_EXPERT_CACHE_ADMIT","BLOOD_B3_CONVERSATION_POLICY","BLOOD_SOL_QWEN_SLOT_KV","BLOOD_B3_OWNER_TRACE","BLOOD_B4_FAMILY_TRACE"}|{v[1] for v in NATIVE_LATE.values()}
def command_ok(rel,target,flags=()):
    rows=commands.get(rel,[])
    if len(rows)!=1:errors.append(f"{rel} expected once, got {len(rows)}");return
    c=rows[0].replace("\\","/")
    if f"CMakeFiles/{target}.dir/" not in c:errors.append("wrong target "+rel)
    for flag in flags:
        if flag in STRICT_FLAGS:
            # An existing wrapper TU alone is NOT a registered runtime decision.
            # Require exactly one explicit numeric ON definition, no conflicting
            # definitions/undefs, in every actual wrapper/consumer compile row.
            defs=re.findall(r"(?:^|\s)(?:-D|/D)"+re.escape(flag)+r"(?:=(\S+))?(?=\s|$)",c)
            undefs=re.search(r"(?:^|\s)(?:-U|/U)"+re.escape(flag)+r"(?=\s|$)",c)
            if defs!=["1"] or undefs:
                errors.append("missing/conflicting explicit macro "+flag+"=1 "+rel)
            continue
        if not re.search(r"(?:-D|/D)"+re.escape(flag)+r"(?:=1)?(?:\s|$)",c):
            errors.append("missing macro "+flag+" "+rel)
for u in units:
    f=[]
    if u=="b3_conversation_policy":f=["BLOOD_B3_CONVERSATION_POLICY"]
    if u=="sol_slot_kv":f=["BLOOD_SOL_QWEN_SLOT_KV"]
    if u.startswith("m306"):f=["BLOOD_M306_RESTORE_PREDICATES"]
    if u.startswith("m312"):f=["BLOOD_M312_EXPERT_CACHE_ADMIT"]
    if u.startswith("m311"):f=["BLOOD_M311_FETCH_SCRATCH"]
    if u.startswith("mf39"):f=[MF39]
    if u.startswith("mf40"):f=[MF40]
    if u.startswith("mf43"):f=["BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META"]
    if u.startswith("mf44"):f=["BLOOD_MF44_ERNIE55_SESSION_RING_LIFECYCLE"]
    owner="core_host"
    if u in FAMILY_FLAGS:f=[FAMILY_FLAGS[u]]
    if u in NATIVE_LATE:
        owner,flag=NATIVE_LATE[u]
        f=[flag]
    command_ok("src/core/"+u+".cpp",owner,f)
consumers=[
('models/glm5next/pack.cpp', 'model_glm5next', 'BLOOD_MF57_GLM5NEXT_PACK_HOST BLOOD_MF67_69_GLM_HOST'),
('models/glm5next/adapter.cpp', 'model_glm5next', 'BLOOD_MF58_GLM5NEXT_ADAPTER_HOST BLOOD_MF67_69_GLM_HOST'),
('models/glm5next/prompt_moe.cpp', 'model_glm5next', 'BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST BLOOD_GLM_RING_ROUTE'),
('models/ernie55/session.cpp', 'model_ernie55', 'BLOOD_MF60_ERNIE55_SESSION_HOST BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST'),
('models/ernie55/dspark.cpp', 'model_ernie55', 'BLOOD_MF61_ERNIE55_DSPARK_HOST'),
("core/conversation_cache.cpp","core_host","BLOOD_B3_CONVERSATION_POLICY"),
("core/conversation_memory.cpp","core_host","BLOOD_B3_CONVERSATION_POLICY"),
("models/qwen4exp/serve/slots.cpp","model_qwen4exp","BLOOD_SOL_QWEN_SLOT_KV"),
("models/qwen4exp/load/sessions.cpp","model_qwen4exp","BLOOD_SOL_QWEN_SLOT_KV"),
("program/serve/protocol.cpp","serve_shared","BLOOD_B3_OWNER_TRACE"),
("program/serve/session_engine.cpp","serve_shared","BLOOD_B4_FAMILY_TRACE"),
("program/serve/request_finish.cpp","serve_shared","BLOOD_B4_FAMILY_TRACE"),
("core/expert_cache.cpp","tiers","BLOOD_M309_EXPERT_CACHE BLOOD_M312_EXPERT_CACHE_ADMIT"),
("core/expert_tier_lend.cpp","expert_tier","BLOOD_M306_RESTORE_PREDICATES BLOOD_M310_TIER_RECLAIM"),
("core/expert_tier_restore.cpp","expert_tier","BLOOD_M306_RESTORE_PREDICATES"),
("core/expert_tier_promo_stage.cpp","expert_tier","BLOOD_M311_FETCH_SCRATCH"),
("models/mistral5/prompt.cpp","model_mistral5","BLOOD_M306_RESTORE_PREDICATES"),
("models/mistral5/session_state.cpp","model_mistral5","BLOOD_MF_MISTRAL_KV_OWNER"),
("models/mistral5/session.cpp","model_mistral5","BLOOD_MF36_MISTRAL5_SESSION_HOST_LIFECYCLE "+MF39),
("models/mistral5/prompt_routed.cpp","model_mistral5",MF39),
("models/gemma4/adapter.cpp","model_gemma4",MF40),
("models/gemma4/session.cpp","model_gemma4",MF40),
("models/gemma4/session_decode.cpp","model_gemma4",MF40),
("models/gemma4/session_forward.cpp","model_gemma4",MF40),
("models/gemma4/session_prompt.cpp","model_gemma4",MF40),
("models/gemma4/session_state.cpp","model_gemma4",MF40),
("models/deepseek41/session.cpp","model_deepseek41","BLOOD_MF35_DEEPSEEK41_SESSION_HOST_ORCHESTRATION"),
("models/deepseek41/session_step.cpp","model_deepseek41","BLOOD_MF38_DEEPSEEK41_SESSION_STEP_HOST_LIFECYCLE"),
("models/glm5next/session.cpp","model_glm5next","BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA BLOOD_MF67_69_GLM_HOST"),
("models/glm5next/forward.cpp","model_glm5next","BLOOD_MF67_69_GLM_HOST BLOOD_GLM_FORWARD_STATE"),
("models/glm5next/forward_attn.cpp","model_glm5next","BLOOD_MF67_69_GLM_HOST"),
("models/glm5next/forward_mlp.cpp","model_glm5next","BLOOD_MF67_69_GLM_HOST"),
("models/glm5next/forward_proj.cpp","model_glm5next","BLOOD_MF67_69_GLM_HOST"),
("models/ernie55/pack.cpp","model_ernie55","BLOOD_MF41_ERNIE55_PACK_LOADER_METADATA"),
("models/ernie55/session_ring.cpp","model_ernie55","BLOOD_MF44_ERNIE55_SESSION_RING_LIFECYCLE"),
("models/inkling2/adapter.cpp","model_inkling2","BLOOD_MF42_INKLING2_CPU_EXPERTS_ADAPTER_LIFECYCLE BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING"),
("models/inkling2/cpu_experts.cpp","model_inkling2","BLOOD_MF42_INKLING2_CPU_EXPERTS_ADAPTER_LIFECYCLE"),
("models/inkling2/dflash2.cpp","model_inkling2","BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING"),
("models/qwen35/block_meta.cpp","model_qwen35","BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META"),
("core/expert_tier_direct.cpp","expert_tier","BLOOD_M315_DIRECT_LOAD"),
("program/tokenizer/bpe.cpp","tokenizer","BLOOD_M316_MERGE_TABLE BLOOD_M317_VOCAB_UNSPELL BLOOD_M324_MERGES_PARSE"),
("core/file_reads.cpp","core","BLOOD_M318_DIRECT_READ BLOOD_M322_FILEREADS_CONSUMER BLOOD_M325_STAGED_BATCH BLOOD_SOL_FILEREADS_BUFFERED"),
("core/loader.cpp","core","BLOOD_M319_LOADER_READ BLOOD_M320_LOADER_FILE_OPEN BLOOD_M321_LOADER_STAGING BLOOD_M323_LOADER_TASK_DISPATCH")]
for p,t,flags in consumers:command_ok("src/"+p,t,flags.split())
command_ok("blood-engine/m139-shared-engine/src/bb88_bridge_m139.cpp","bb88_bridge",["BLOOD_B3_OWNER_TRACE"])
# The compressed video helper is a genuine second Windows executable. The
# shared CPU preparation TU compiles once in each owner; no other duplicate
# consumer is allowed, and the helper has no device runtime dependency.
command_ok("blood-engine/m139-shared-engine/src/bb88_video_prep_main.cpp","blood-video-prep")
prep="blood-engine/m139-shared-engine/src/bb88_video_prepare.cpp"
prep_rows=[c.replace("\\","/") for c in commands.get(prep,[])]
if len(prep_rows)!=2 or any(sum(f"CMakeFiles/{t}.dir/" in r for r in prep_rows)!=1
                            for t in ("bb88_bridge","blood-video-prep")):
    errors.append("video preparation expected one compile in each bridge/helper")
mf39_compiled = mf40_compiled = False
for p,rows in commands.items():
    if re.search(r"mf39_",p) or any(re.search(r"(?:-D|/D)BLOOD_MF39_",r) for r in rows):
        mf39_compiled = True
    if re.search(r"mf40_",p) or any(re.search(r"(?:-D|/D)BLOOD_MF40_",r) for r in rows):
        mf40_compiled = True
if not mf39_compiled: errors.append("MF39 not compiled (required in core_host)")
if not mf40_compiled: errors.append("MF40 not compiled (required in core_host)")
reply=build/".cmake/api/v1/reply"
targets=list(reply.glob("target-bb88_bridge-Release-*.json"))
if len(targets)!=1:errors.append("expected one Release bb88_bridge codemodel")
else:
    target=json.loads(targets[0].read_text(encoding="utf-8"))
    dep={p["id"].split("::")[0] for p in target["dependencies"]}
    for t in {"core_host","core","tokenizer","tiers","expert_tier","model_qwen4exp","model_deepseek41","model_mistral5","model_gemma4","model_glm5next",
              "model_ernie55","model_inkling2","model_qwen35"}-dep:
        errors.append("bridge missing dependency "+t)
    libs=[x["fragment"].strip('"') for x in target["link"]["commandFragments"] if x["role"]=="libraries"]
    for n in ("m287_mmproj.lib","m299_video.lib"):
        found=[x for x in libs if x.lower().endswith(n)]
        if len(found)!=1 or not (build/Path(found[0])).resolve().is_relative_to(build/"blood-sidecars"):
            errors.append("bridge missing build-local sidecar "+n)
helpers=list(reply.glob("target-blood-video-prep-Release-*.json"))
if len(helpers)!=1:errors.append("expected one CPU helper Release codemodel")
else:
    helper=json.loads(helpers[0].read_text(encoding="utf-8"))
    dep={p["id"].split("::")[0] for p in helper.get("dependencies",[])}
    if not {"vision_core","platform"}<=dep or any(t.startswith("model_") and t!="model_file"
            or t in {"core","models","vision_cuda","engine_session","serve_shared","spec"} or "cuda" in t.lower() for t in dep):
        errors.append("CPU helper dependency scope mismatch")
    libs=[x["fragment"].lower() for x in helper["link"]["commandFragments"] if x["role"]=="libraries"]
    if any(re.search(r"(?:cudart|cublas|nvrtc|nvcuda|cuda\.lib)",x) for x in libs):
        errors.append("CPU helper has GPU runtime link")
sidecars={}
for lib in ("m287_mmproj","m299_video"):
    for ext in (".lib",".dll"):
        p=build/"blood-sidecars"/(lib+ext)
        if p.is_file():sidecars[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        elif args.require_sidecars:errors.append("missing fresh sidecar "+p.name)
result={"commit":commit,"tracked_inputs_checked":len(checked),"compile_commands":len(cc),
        "required_units":len(units),"required_consumers":len(consumers),"sidecar_sha256":sidecars,
        "errors":errors,"status":"FAIL" if errors else "PASS"}
s=json.dumps(result,indent=2)
print(s)
if args.out:args.out.write_text(s+"\n",encoding="utf-8")
raise SystemExit(bool(errors))
