"""Fail-closed Blood frontend snapshot pre/post build verification; no executable launch."""
import argparse, hashlib, json, pathlib, re, subprocess, sys

def sh(*cmd):
    r=subprocess.run([str(c) for c in cmd],capture_output=True,check=True)
    return r.stdout

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

# Current public source snapshot: no stale upstream tokenizer archive substitution.
TOKEN_WRAPPERS = ["m316_blood_merge_table", "m317_blood_vocab_unspell", "m324_blood_merges_parse"]
TOKEN_MACROS = ["BLOOD_M316_MERGE_TABLE=1", "BLOOD_M317_VOCAB_UNSPELL=1", "BLOOD_M324_MERGES_PARSE=1"]
TOKEN_CPP = ["src/program/tokenizer/" + name + ".cpp" for name in
             ("bpe", "bpe_merge", "pretok_qwen35", "pretok_glm4", "pretok_cased", "unicode_flags")] + ["src/program/json_scan.cpp", "src/models/deepseek41/tokenizer/pretok_joyai.cpp"] + ["src/core/"+name+".cpp" for name in TOKEN_WRAPPERS]
TOKEN_ARCHIVE = ["include/basalt", "src/program/tokenizer", "src/program/json_scan.cpp", "src/models/deepseek41/adapter.hpp", "src/models/deepseek41/tokenizer/pretok_joyai.cpp"] + ["src/core/"+name+".cpp" for name in TOKEN_WRAPPERS]

def tokenizer_source(repo, commit, snap, nm):
    tok = snap / "tokenizer-source"
    expected = {}
    for row in sh("git", "-C", repo, "ls-tree", "-r", "-z", commit, "--", *TOKEN_ARCHIVE).split(b"\0"):
        if not row: continue
        hdr, name = row.split(b"\t", 1); mode, kind, blob = hdr.decode().split()
        if kind != "blob" or mode not in ("100644", "100755"): raise RuntimeError("nonregular tokenizer input")
        expected[name.decode()] = blob
    actual = {f.relative_to(tok).as_posix() for f in tok.rglob("*") if f.is_file()}
    if set(expected) != actual or not set(TOKEN_CPP) <= actual:
        raise RuntimeError("tokenizer archived source set mismatch")
    files = {}
    for rel, blob in sorted(expected.items()):
        f = tok / rel
        if f.is_symlink(): raise RuntimeError("tokenizer input symlink: " + rel)
        b = f.read_bytes()
        if hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest() != blob:
            raise RuntimeError("tokenizer source blob mismatch: "+rel)
        files[rel] = {"git_blob": blob, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
    proof = json.loads((snap/"tokenizer-build.json").read_text(encoding="utf-8-sig"))
    lib = snap/"native"/"bb_qwen_tokenizer.lib"
    if proof.get("source") != commit or proof.get("sources") != TOKEN_CPP+["blood-engine/app/src/tokenizer_adapter.cpp"] or proof.get("macros") != TOKEN_MACROS or proof.get("library_sha256") != sha(lib) or not all(re.fullmatch("[0-9a-f]{64}", proof.get(x,"")) for x in ("compiler_sha256","librarian_sha256")):
        raise RuntimeError("tokenizer build identity mismatch")
    symbols = sh(nm, "--defined-only", lib).decode(errors="replace")
    for rule in ("m316_calls","m317_calls","m324_calls","bb_qwen_tok_new",
                 "pretok_glm4","bb_glm_template_supported","bb_glm_tok_new",
                 "bb_glm_text_safe","bb_glm_tok_vocab","bb_family_tok_encode",
                 "bb_flash_template_supported","bb_flash_tok_new","bb_flash_text_safe",
                 "bb_flash_tok_vocab","bb_flash_tok_kind","bb_flash_profile_part","bb_flash_approval",
                 "bb_inkling_template_supported","bb_inkling_profile","bb_inkling_text_safe",
                 "bb_inkling_token_class","bb_inkling_profile_part","bb_inkling_approval",
                 "pretok_joyai","bb_ds41_tok_new","bb_ds41_text_safe","bb_ds41_tok_kind","bb_ds41_tok_vocab","bb_ds41_profile_part","bb_ds41_approval","bb_ernie_tok_new","bb_ernie_tok_plain"):
        if not any(re.search(r"\bT\s+.*"+re.escape(rule),line) for line in symbols.splitlines()):
            raise RuntimeError("tokenizer actual linked object symbol absent: "+rule)
    return files, proof

def main():
    a=argparse.ArgumentParser()
    for name in ("repo","commit","snapshot","out"): a.add_argument("--"+name, required=True)
    a.add_argument("--before")
    a.add_argument("--blood-exe")
    a.add_argument("--llvm-readobj")
    a.add_argument("--llvm-nm", required=True)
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
    glm_ref=sh("git", "-C", repo, "show", commit+":serve/tests/fixtures/glm5next_chat_template.jinja").replace(b"\r\n", b"\n")
    glm_header=(snap/"src/glm_template_literal.hpp").read_bytes().replace(b"\r\n", b"\n")
    if glm_header.split(b'R"glmref(',1)[1].split(b')glmref";',1)[0] != glm_ref:
        raise RuntimeError("GLM template fixture differs from embedded reference")
    flash_ref=sh("git", "-C", repo, "show", commit+":serve/chat_template.jinja").replace(b"\r\n", b"\n")
    flash_header=(snap/"src/flash_template_literal.hpp").read_bytes().replace(b"\r\n", b"\n")
    if flash_header.split(b'R"flashref(',1)[1].split(b')flashref";',1)[0] != flash_ref:
        raise RuntimeError("Flash-Next template fixture differs from embedded reference")
    ink_ref=sh("git", "-C", repo, "show", commit+":serve/tests/fixtures/inkling2_chat_template.jinja").replace(b"\r\n", b"\n")
    ink_header=(snap/"src/inkling_template_literal.hpp").read_bytes().replace(b"\r\n", b"\n")
    if ink_header.split(b'R"INKLING(',1)[1].split(b')INKLING";',1)[0] != ink_ref:
        raise RuntimeError("Inkling2 template fixture differs from embedded reference")
    token_files, token_build = tokenizer_source(repo, commit, snap, p.llvm_nm)
    native={}
    for stem in ["bb_qwen_tokenizer"]+(["m299_video"] if '"m299_video"' in package else []):
        f=snap/"native"/(stem+".lib")
        if not f.is_file(): raise RuntimeError("missing source-built app native dependency: "+stem)
        native[f.name]={"sha256":sha(f),"bytes":f.stat().st_size}
    result={"status":"SOURCE_SNAPSHOT_MATCH","commit":commit,"source_files":files,"native_lib_identity":native,"tokenizer_pin":commit,"tokenizer_source_files":token_files,"tokenizer_build":token_build,"scope":"frontend source snapshot and exact native library identity; not proof of native library provenance, compiler invocation or actual execution"}
    # Compiler 0.0.30 may emit split string constants. Bind the exact
    # compiler and original source route strings before using a versioned PE
    # marker heuristic; actual loopback HTTP remains the behavior proof.
    routes=["/v1/models","/v1/chat/completions"]
    actual_route_source=(snap/"src/m170cb.blood").read_text(encoding="utf-8-sig")
    if not all('"' + route + '"' in actual_route_source for route in routes):
        raise RuntimeError("actual frontend route source absent")
    modern=False
    if p.blood_exe:
        blood=pathlib.Path(p.blood_exe).resolve()
        version=sh(blood,"--version").decode().strip()
        modern=bool(re.match(r"^blood 0\.0\.30\b",version))
        if not modern and not re.match(r"^blood 0\.0\.21\b",version):
            raise RuntimeError("unexpected Blood compiler version")
        result["blood_toolchain"]={"version":version,"sha256":sha(blood)}
    exe=snap/"blood-basalt.exe"
    if not p.before:
        if exe.exists() or (snap/"blood-store").exists() or (snap/".blood").exists():
            raise RuntimeError("pre-build snapshot requires no prior exe/database/cache")
    else:
        pre=json.loads(pathlib.Path(p.before).read_text(encoding="utf-8-sig"))
        for key in ("commit","source_files","native_lib_identity","tokenizer_pin","tokenizer_source_files","tokenizer_build"):
            if result[key]!=pre[key]: raise RuntimeError("pre/post input changed: "+key)
        if result.get("blood_toolchain")!=pre.get("blood_toolchain"): raise RuntimeError("Blood compiler changed")
        if pre.get("status")!="SOURCE_SNAPSHOT_MATCH": raise RuntimeError("pre receipt invalid")
        if not exe.is_file() or not p.llvm_readobj: raise RuntimeError("post-build EXE and llvm-readobj required")
        raw=exe.read_bytes()
        coff=sh(p.llvm_readobj,"--file-headers","--coff-imports",exe).decode(errors="replace")
        imports=[m.group(1).lower() for m in re.finditer(r"(?m)^  Name: ([^\r\n]+\.dll)\s*$",coff,re.I)]
        required_imports=["ws2_32.dll"]+(["m299_video.dll"] if '"m299_video"' in package else [])
        markers=[b"m89chat",b"m170cb",b"/v1/models",b"/v1/chat/completions",b"m89real"]
        if modern:
            # Exact routes are established above from the source snapshot,
            # not inferred from disjoint machine-code constant fragments.
            markers=[b"m89chat",b"m170cb",b"/models",b"/v1/chat",b"completions",b"m89real"]
        bad=[m.decode() for m in markers if m not in raw]
        if "IMAGE_FILE_MACHINE_AMD64" not in coff or not all(x in imports for x in required_imports) or bad:
            raise RuntimeError("not Blood frontend PE: missing strings="+repr(bad)+" imports="+repr(imports))
        result.update(status="FRONTEND_STATIC_MATCH",before_sha256=sha(pathlib.Path(p.before)),exe_identity={"sha256":sha(exe),"bytes":len(raw),"imports":imports,"route_markers":[m.decode() for m in markers],"route_marker_mode":"split compiler 0.0.30 constants" if modern else "literal PE","source_routes":routes},scope="snapshot unchanged, exact app native library identity unchanged, plausible PE with actual route markers/imports; build log/toolchain identity/native lib provenance and isolated actual CPU HTTP smoke still mandatory")
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(result["status"],len(files),"source files",out)
if __name__=="__main__":
    try: main()
    except Exception as e:
        print("FAIL:",str(e),file=sys.stderr); sys.exit(1)
