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
"m306_blood_restore","m309_blood_expert_cache","m310_blood_tier_reclaim","m311_blood_fetch_scratch",
"mf35_deepseek41_session_host_orchestration","mf36_mistral5_session_host_lifecycle",
"mf37_glm5next_host_scheduling_metadata","mf38_deepseek41_session_step_host_lifecycle",
"mf41_ernie55_pack_loader_metadata","mf42_inkling2_cpu_experts_adapter_lifecycle",
"mf43_qwen35_block_drafter_meta","mf44_ernie55_session_ring_lifecycle","mf45_inkling2_dflash2_dspark_host_planning"]
def command_ok(rel,target,flags=()):
    rows=commands.get(rel,[])
    if len(rows)!=1:errors.append(f"{rel} expected once, got {len(rows)}");return
    c=rows[0].replace("\\","/")
    if f"CMakeFiles/{target}.dir/" not in c:errors.append("wrong target "+rel)
    for flag in flags:
        if not re.search(r"(?:-D|/D)"+re.escape(flag)+r"(?:=1)?(?:\s|$)",c):
            errors.append("missing macro "+flag+" "+rel)
for u in units:
    f=[]
    if u.startswith("m306"):f=["BLOOD_M306_RESTORE_PREDICATES"]
    if u.startswith("m311"):f=["BLOOD_M311_FETCH_SCRATCH"]
    if u.startswith("mf43"):f=["BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META"]
    if u.startswith("mf44"):f=["BLOOD_MF44_ERNIE55_SESSION_RING_LIFECYCLE"]
    command_ok("src/core/"+u+".cpp","core_host",f)
consumers=[
("core/expert_cache.cpp","tiers","BLOOD_M309_EXPERT_CACHE"),
("core/expert_tier_lend.cpp","expert_tier","BLOOD_M306_RESTORE_PREDICATES BLOOD_M310_TIER_RECLAIM"),
("core/expert_tier_restore.cpp","expert_tier","BLOOD_M306_RESTORE_PREDICATES"),
("core/expert_tier_promo_stage.cpp","expert_tier","BLOOD_M311_FETCH_SCRATCH"),
("models/mistral5/prompt.cpp","model_mistral5","BLOOD_M306_RESTORE_PREDICATES"),
("models/mistral5/session.cpp","model_mistral5","BLOOD_MF36_MISTRAL5_SESSION_HOST_LIFECYCLE"),
("models/deepseek41/session.cpp","model_deepseek41","BLOOD_MF35_DEEPSEEK41_SESSION_HOST_ORCHESTRATION"),
("models/deepseek41/session_step.cpp","model_deepseek41","BLOOD_MF38_DEEPSEEK41_SESSION_STEP_HOST_LIFECYCLE"),
("models/glm5next/session.cpp","model_glm5next","BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA"),
("models/ernie55/pack.cpp","model_ernie55","BLOOD_MF41_ERNIE55_PACK_LOADER_METADATA"),
("models/ernie55/session_ring.cpp","model_ernie55","BLOOD_MF44_ERNIE55_SESSION_RING_LIFECYCLE"),
("models/inkling2/adapter.cpp","model_inkling2","BLOOD_MF42_INKLING2_CPU_EXPERTS_ADAPTER_LIFECYCLE BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING"),
("models/inkling2/cpu_experts.cpp","model_inkling2","BLOOD_MF42_INKLING2_CPU_EXPERTS_ADAPTER_LIFECYCLE"),
("models/inkling2/dflash2.cpp","model_inkling2","BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING"),
("models/qwen35/block_meta.cpp","model_qwen35","BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META")]
for p,t,flags in consumers:command_ok("src/"+p,t,flags.split())
command_ok("blood-engine/m139-shared-engine/src/bb88_bridge_m139.cpp","bb88_bridge")
for p,rows in commands.items():
    if re.search(r"mf(?:39|40)_",p) or any(re.search(r"(?:-D|/D)BLOOD_MF(?:39|40)_",r) for r in rows):
        errors.append("excluded MF39/40 compiled: "+p)
reply=build/".cmake/api/v1/reply"
targets=list(reply.glob("target-bb88_bridge-Release-*.json"))
if len(targets)!=1:errors.append("expected one Release bb88_bridge codemodel")
else:
    target=json.loads(targets[0].read_text(encoding="utf-8"))
    dep={p["id"].split("::")[0] for p in target["dependencies"]}
    for t in {"core_host","tiers","expert_tier","model_deepseek41","model_mistral5","model_glm5next",
              "model_ernie55","model_inkling2","model_qwen35"}-dep:
        errors.append("bridge missing dependency "+t)
    libs=[x["fragment"].strip('"') for x in target["link"]["commandFragments"] if x["role"]=="libraries"]
    for n in ("m287_mmproj.lib","m299_video.lib"):
        found=[x for x in libs if x.lower().endswith(n)]
        if len(found)!=1 or not (build/Path(found[0])).resolve().is_relative_to(build/"blood-sidecars"):
            errors.append("bridge missing build-local sidecar "+n)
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
