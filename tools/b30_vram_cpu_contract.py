#!/usr/bin/env python3
"""B30 CPU-only VRAM read-only loopback contract (m89chat mock arm).

CPU-only by construction: the child runs with CUDA_VISIBLE_DEVICES=-1, mode m89chat
(bb88_open_mock, pure host, no CUDA anywhere per m89_chat.blood), and the fixture pack
is the synthetic BASALTMF produced by tools/b30_vram_cpu_fixture.py - no .basalt model
file, no real GPU query, no production service.

Usage: python b30_vram_cpu_contract.py <run-dir> <port> [dll-path]
  <run-dir>  holds blood-b28-vram.exe + runtime DLLs + the fixture pack
  [dll-path] optional bb88_bridge.dll to stage over the run dir's copy (old/new DLL arms)

Checks (mock arm):
  1. listener up; banner says MOCK pure host / no CUDA
  2. GET /v1/vram  -> 503 {status:unavailable, scope:bridge_owned_device, read_only:true, reason:mock}
  3. GET /vram     -> 503 reason=mock (alias route)
  4. POST /v1/vram -> 405 (read-only: POST only refuses)
  5. GET /v1/vram with body -> 400 (empty body required)
  6. repeat GET identical (read-only determinism)
  7. /health -> 200 mock:true
  8. no real VRAM numbers in any body (no *_bytes fields on the 503), no privacy IDs
     (no GPU- uuid, no PCI bus id, no M134 serial string), child env CUDA_VISIBLE_DEVICES=-1
"""
import json, os, socket, subprocess, sys, time, urllib.request, urllib.error

def req(port, method, path, body=b"", timeout=10, headers=None):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body if body else None,
                               method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()

def wait_up(port, deadline_s=30):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        try:
            s = socket.create_connection(("127.0.0.1", port), 1); s.close(); return True
        except OSError:
            time.sleep(0.3)
    return False

def main():
    run_dir, port = os.path.abspath(sys.argv[1]), int(sys.argv[2])
    dll = sys.argv[3] if len(sys.argv) > 3 else None
    if dll:
        import shutil; shutil.copy2(dll, os.path.join(run_dir, "bb88_bridge.dll"))
    fixture = os.path.join(run_dir, "syn-qwen4exp.basalt")
    if not os.path.exists(fixture):
        subprocess.check_call([sys.executable,
                               os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "b30_vram_cpu_fixture.py"), fixture])
    env = dict(os.environ)
    env.update({"BLOOD_M89_PORT": str(port), "CUDA_VISIBLE_DEVICES": "-1",
                "BLOOD_BASALT_ROOT": os.path.join(run_dir, "stock-root")})
    env.pop("BLOOD_BB88_REAL_AUTH", None)   # mock arm: no real auth
    log = open(os.path.join(run_dir, "stdout.log", ), "wb")
    err = open(os.path.join(run_dir, "stderr.log"), "wb")
    p = subprocess.Popen([os.path.join(run_dir, "blood-b28-vram.exe"), fixture, "0", "m89chat"],
                         cwd=run_dir, env=env, stdout=log, stderr=err)
    results, fails = {}, []
    def ck(name, cond, detail=""):
        results[name] = "PASS" if cond else "FAIL"
        if not cond: fails.append(f"{name} {detail}")
        print(f"[{results[name]}] {name} {detail}")
    try:
        ck("cpu_env_forced", env["CUDA_VISIBLE_DEVICES"] == "-1", "child env CUDA_VISIBLE_DEVICES=-1")
        ck("arm_up", wait_up(port), f"pid={p.pid} port={port}")
        st, bd = req(port, "GET", "/v1/vram")
        j = json.loads(bd) if bd else {}
        ck("mock_503_shape", st == 503 and j.get("status") == "unavailable"
           and j.get("scope") == "bridge_owned_device" and j.get("read_only") is True
           and j.get("reason") == "mock", f"status={st} body={bd[:160]}")
        ck("mock_no_real_numbers", not any(k.endswith("_bytes") for k in j), f"keys={sorted(j)}")
        st2, bd2 = req(port, "GET", "/vram")
        ck("alias_route", st2 == 503 and json.loads(bd2).get("reason") == "mock", f"status={st2}")
        st3, bd3 = req(port, "POST", "/v1/vram")
        ck("post_405", st3 == 405, f"status={st3} body={bd3[:80]}")
        st4, bd4 = req(port, "GET", "/v1/vram", body=b"x=1",
                       headers={"Content-Type": "application/json"})
        ck("body_400", st4 == 400 and "empty body" in bd4, f"status={st4} body={bd4[:120]}")
        st5, bd5 = req(port, "GET", "/v1/vram")
        ck("repeat_identical", (st5, bd5) == (st, bd), "read-only repeat")
        sth, bdh = req(port, "GET", "/health")
        jh = json.loads(bdh) if bdh else {}
        ck("health_mock_flag", sth == 200 and jh.get("mock") is True, f"status={sth} body={bdh[:120]}")
        # privacy audit over every observed body
        blob = bd + bd2 + bd3 + bd4 + bd5 + bdh
        ck("no_privacy_ids", ("GPU-" not in blob and "00000000:" not in blob
                              and "b28vram" not in blob and "b30vram" not in blob),
           "no uuid/pci/serial in bodies")
        time.sleep(1.0)
        p.kill()
        out = open(os.path.join(run_dir, "stdout.log"), "rb").read().decode(errors="replace")
        ck("banner_mock_no_cuda", "MOCK pure host" in out and "no CUDA" in out, out.strip()[:160])
    finally:
        if p.poll() is None: p.kill()
    print(f"\nTOTAL {len(results)} checks, fails={len(fails)}")
    for f in fails: print("FAIL:", f)
    sys.exit(1 if fails else 0)

if __name__ == "__main__":
    main()