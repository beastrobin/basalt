"""Fail-closed Blood frontend snapshot pre/post build verification; no executable launch."""
import argparse, hashlib, json, pathlib, re, subprocess, sys

def sh(*cmd):
    r=subprocess.run([str(c) for c in cmd],capture_output=True,check=True)
    return r.stdout

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    a=argparse.ArgumentParser()
    for name in ("repo","commit","snapshot","out"): a.add_argument("--"+name, required=True)
    a.add_argument("--before")
    a.add_argument("--llvm-readobj")
    a.add_argument("--tokenizer-pin",default="09a63c28966a905ba28752d74fd99a7ce970c961")
    p=a.parse_args()
    repo=pathlib.Path(p.repo).resolve(); src=repo/"blood-engine"/"app"; snap=pathlib.Path(p.snapshot).resolve()
    out=pathlib.Path(p.out).resolve()
    if out.exists(): raise RuntimeError("output receipt already exists")
    if src==snap or repo in snap.parents and "build" not in snap.relative_to(repo).parts: raise RuntimeError("require isolated build snapshot")
    commit=sh("git","-C",repo,"rev-parse",p.commit+"^{commit}").decode().strip()
    if len(p.commit)!=40 or commit!=p.commit.lower(): raise RuntimeError("full exact commit required")
    tree=sh("git","-C",repo,"ls-tree","-r","-z",commit,"--","blood-engine/app/package.blood","blood-engine/app/src").split(b"\0")
    prefix="blood-engine/app/"
    expected={}
    for rec in tree:
        if not rec: continue
        hdr,name=rec.split(b"\t",1); mode,typ,blob=hdr.decode().split(); rel=name.decode()
        if typ!="blob" or mode not in ("100644","100755") or not rel.startswith(prefix): raise RuntimeError("non-regular source")
        expected[rel[len(prefix):]]=blob
    if "package.blood" not in expected or "src/main.blood" not in expected: raise RuntimeError("not frontend source tree")
    actual={"package.blood"} if (snap/"package.blood").is_file() else set()
    actual.update(x.relative_to(snap).as_posix() for x in (snap/"src").rglob("*") if x.is_file())
    missing=sorted(expected.keys()-actual); extra=sorted(actual-expected.keys())
    if missing or extra: raise RuntimeError("snapshot set mismatch: missing="+repr(missing)+" extra="+repr(extra))
    files={}
    for rel,blob in sorted(expected.items()):
        orig=src/rel; copy=snap/rel
        if orig.is_symlink() or copy.is_symlink(): raise RuntimeError("symlink not allowed: "+rel)
        canon=sh("git","-C",repo,"hash-object","--path="+prefix+rel,orig).decode().strip()
        if canon!=blob or sha(orig)!=sha(copy): raise RuntimeError("source byte/blob mismatch: "+rel)
        files[rel]={"git_blob":blob,"bytes":copy.stat().st_size,"sha256":sha(copy)}
    package=(snap/"package.blood").read_text(encoding="utf-8-sig")
    main_src=(snap/"src/main.blood").read_text(encoding="utf-8-sig")
    if not re.search(r'\bentry:\s*"bbm5a\.main"',package) or "bb_qwen_tokenizer" not in package or "Ws2_32" not in package or "m89chat" not in main_src: raise RuntimeError("wrong package/entry")
    # Native adapter takes exact current app src; stock tokenizer source archive must be
    # verified independently via git pin before compiling/rebuilding these libraries.
    native={}
    for stem in ["bb_qwen_tokenizer"]+(["m299_video"] if '"m299_video"' in package else []):
        f=snap/"native"/(stem+".lib")
        if not f.is_file(): raise RuntimeError("missing source-built app native dependency: "+stem)
        native[f.name]={"sha256":sha(f),"bytes":f.stat().st_size}
    result={"status":"SOURCE_SNAPSHOT_MATCH","commit":commit,"source_files":files,"native_lib_identity":native,"tokenizer_pin":p.tokenizer_pin,"scope":"frontend source snapshot and exact native library identity; not proof of native library provenance, compiler invocation or actual execution"}
    exe=snap/"blood-basalt.exe"
    if not p.before:
        if exe.exists() or (snap/"blood-store").exists() or (snap/".blood").exists():
            raise RuntimeError("pre-build snapshot requires no prior exe/database/cache")
    else:
        pre=json.loads(pathlib.Path(p.before).read_text(encoding="utf-8-sig"))
        for key in ("commit","source_files","native_lib_identity","tokenizer_pin"):
            if result[key]!=pre[key]: raise RuntimeError("pre/post input changed: "+key)
        if pre.get("status")!="SOURCE_SNAPSHOT_MATCH": raise RuntimeError("pre receipt invalid")
        if not exe.is_file() or not p.llvm_readobj: raise RuntimeError("post-build EXE and llvm-readobj required")
        raw=exe.read_bytes()
        coff=sh(p.llvm_readobj,"--file-headers","--coff-imports",exe).decode(errors="replace")
        imports=[m.group(1).lower() for m in re.finditer(r"(?m)^  Name: ([^\r\n]+\.dll)\s*$",coff,re.I)]
        required_imports=["ws2_32.dll"]+(["m299_video.dll"] if '"m299_video"' in package else [])
        markers=[b"m89chat",b"m170cb",b"/v1/models",b"/v1/chat/completions",b"m89real"]
        bad=[m.decode() for m in markers if m not in raw]
        if "IMAGE_FILE_MACHINE_AMD64" not in coff or not all(x in imports for x in required_imports) or bad:
            raise RuntimeError("not Blood frontend PE: missing strings="+repr(bad)+" imports="+repr(imports))
        result.update(status="FRONTEND_STATIC_MATCH",before_sha256=sha(pathlib.Path(p.before)),exe_identity={"sha256":sha(exe),"bytes":len(raw),"imports":imports,"route_markers":[m.decode() for m in markers]},scope="snapshot unchanged, exact app native library identity unchanged, plausible PE with actual route markers/imports; build log/toolchain identity/native lib provenance and isolated actual CPU HTTP smoke still mandatory")
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(result["status"],len(files),"source files",out)
if __name__=="__main__":
    try: main()
    except Exception as e:
        print("FAIL:",str(e),file=sys.stderr); sys.exit(1)
