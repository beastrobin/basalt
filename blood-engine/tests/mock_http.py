"""CPU-only frontend and guard smoke. Requires a user-supplied compatible pack for tokenizer metadata.
No real GPU authorization is used with a configured device. No service outside loopback is started.
"""
import argparse
import ctypes
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import time

MODEL="qwen4-nvfp4-blood-chat"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--exe", required=True, type=Path)
    ap.add_argument("--pack", required=True, type=Path)
    args=ap.parse_args()
    exe, pack=args.exe.resolve(),args.pack.resolve()
    env=os.environ.copy()
    for name in ("BLOOD_GPU_UUID","BLOOD_GPU_PCI","BLOOD_GPU_INDEX","BLOOD_BB88_REAL_AUTH","BLOOD_BB88_STOCK_AUTH","BLOOD_BB88_SPEC_MODE","BLOOD_BB88_SPEC_WIDTH","BLOOD_BB88_ADAPTIVE","BLOOD_BB88_PREFILL_MODE"):
        env.pop(name,None)
    env["CUDA_VISIBLE_DEVICES"]="-1"
    # Exercise the native entry separately, without the frontend shim. The test process
    # has devices hidden and no identity configuration; the native gate must return LIMIT
    # before looking at the sentinel path or allocating any context.
    os.environ.update(env)
    for name in ("BLOOD_GPU_UUID","BLOOD_GPU_PCI","BLOOD_GPU_INDEX","BLOOD_BB88_REAL_AUTH","BLOOD_BB88_STOCK_AUTH","BLOOD_BB88_SPEC_MODE","BLOOD_BB88_SPEC_WIDTH","BLOOD_BB88_ADAPTIVE","BLOOD_BB88_PREFILL_MODE"):
        os.environ.pop(name,None)
    native=ctypes.CDLL(str(exe.parent/"bb88_bridge.dll"))
    native.bb88_open_real.argtypes=(ctypes.c_char_p,ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p))
    native.bb88_open_real.restype=ctypes.c_int
    for auth in (None,"1"):
        if auth is not None: os.environ["BLOOD_BB88_REAL_AUTH"]=auth
        handle=ctypes.c_void_p()
        assert native.bb88_open_real(b"sentinel-not-a-pack",None,ctypes.byref(handle))==5 and not handle.value
    os.environ.pop("BLOOD_BB88_REAL_AUTH",None)
    # Both unauthorized and explicitly authorized-but-unconfigured opens must fail before GPU access.
    for auth in (None,"1"):
        blocked_env=env.copy()
        if auth is not None: blocked_env["BLOOD_BB88_REAL_AUTH"]=auth
        r=subprocess.run([str(exe),str(pack),"0","m89real"],env=blocked_env,
                         capture_output=True,timeout=30)
        assert r.returncode==3 and b"m89_dll_load_rc=-5" in r.stdout, ("real gate failed closed",r.returncode)
    # Configured-looking but nonexistent identity with no authorization also refuses
    # before native DLL loading; mock without the explicitly hidden-device mask refuses too.
    fake=env.copy()
    fake_uuid="GPU-"+"00000000-0000-0000-0000-000000000000"
    fake.update({"BLOOD_GPU_UUID":fake_uuid,"BLOOD_GPU_PCI":"0"*8+":00:00.0",
                 "BLOOD_GPU_INDEX":"0","CUDA_VISIBLE_DEVICES":fake_uuid})
    for role, refused_env in (("m89real",fake),("m89chat",dict(env,CUDA_VISIBLE_DEVICES=""))):
        r=subprocess.run([str(exe),str(pack),"0",role],env=refused_env,capture_output=True,timeout=30)
        assert r.returncode==3 and b"m89_dll_load_rc=-5" in r.stdout
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    env["BLOOD_M89_PORT"]=str(port)
    p=subprocess.Popen([str(exe),str(pack),"0","m89bench"], env=env,
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    def request(verb,route,body=None):
        c=http.client.HTTPConnection("127.0.0.1",port,timeout=10)
        try:
            data=json.dumps(body).encode() if body is not None else None
            headers={"Connection":"close"}
            if data is not None: headers["Content-Type"]="application/json"
            c.request(verb,route,body=data,headers=headers)
            r=c.getresponse()
            return r.status,r.read()
        finally: c.close()
    try:
        deadline=time.monotonic()+30
        while True:
            assert p.poll() is None, "mock server stopped"
            try:
                status,body=request("GET","/v1/models")
                if status==200: break
            except (OSError,http.client.HTTPException): pass
            assert time.monotonic()<deadline,"mock server readiness timeout"
            time.sleep(.15)
        assert MODEL in body.decode()
        status,body=request("POST","/bench/generate",{"ids":[9419,353],"max_new":5})
        value=json.loads(body)
        assert status==200 and value["prompt_ids"]==[9419,353] and value["generated_ids"]==[(1000+9419*131+i*17)%240000 for i in range(5)]
        assert value["usage"]["completion_tokens"]==5
        stats=value["x_blood"]
        assert all(stats[k]==0 for k in ("draft_offered","draft_accepted","spec_windows","draft_width_sum"))
        assert stats["prefill_calls"]==1 and stats["prefill_chunk"]==1024
        status,body=request("POST","/bench/generate",{"ids":[9419]+[353]*2048,"max_new":20})
        fixed=json.loads(body)["x_blood"]
        assert status==200 and fixed["prefill_calls"]==2 and fixed["prefill_chunk"]==1024
        assert request("POST","/bench/generate",{"ids":[248320],"max_new":1})[0]==400
        assert request("POST","/bench/generate",{"ids":[],"max_new":1})[0]==400
        status,body=request("POST","/v1/chat/completions",{"model":MODEL,"messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":5,"stream":False})
        value=json.loads(body)
        assert status==200 and value["usage"]["completion_tokens"]==5 and value["x_blood"]["prompt_ids"]
        assert request("POST","/v1/chat/completions",{"model":MODEL,"messages":[{"role":"user","content":"Hello"}],"temperature":0.6,"max_tokens":5,"stream":False})[0]==400
        status,body=request("POST","/v1/chat/completions",{"model":MODEL,"messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":3,"stream":True})
        assert status==200 and b"data: [DONE]" in body
        finals=[json.loads(line[6:]) for line in body.decode().splitlines() if line.startswith("data: {")]
        assert finals[-1]["x_blood"]["draft_offered"]==0
        assert finals[-1]["x_blood"]["prefill_chunk"]==1024
        print("PASS: real gate unauthorized+empty config, mock health, exact raw tokens, default fixed plan, invalid raw inputs, chat, sampling refusal and SSE.")
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait(timeout=10)
    # The opt-ins are exercised with synthetic mock tokens only. Stats demonstrate the actual
    # shared reply/plan arithmetic without claiming real draft acceptance or GPU throughput.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    tuned=dict(env,BLOOD_M89_PORT=str(port),BLOOD_BB88_SPEC_MODE="1",BLOOD_BB88_SPEC_WIDTH="5",
               BLOOD_BB88_ADAPTIVE="1",BLOOD_BB88_PREFILL_MODE="1")
    p=subprocess.Popen([str(exe),str(pack),"0","m89bench"],env=tuned,
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    def check_spec(st):
        assert st["draft_offered"]>0 and st["spec_windows"]>0
        assert 0<=st["draft_accepted"]<=st["draft_offered"]
        assert st["draft_width_sum"]-st["spec_windows"]==st["draft_offered"]
    try:
        deadline=time.monotonic()+30
        while True:
            assert p.poll() is None,"opt-in mock server stopped"
            try:
                status,body=request("GET","/v1/models")
                if status==200: break
            except (OSError,http.client.HTTPException): pass
            assert time.monotonic()<deadline,"opt-in mock readiness timeout"
            time.sleep(.15)
        status,body=request("POST","/bench/generate",{"ids":[9419]+[353]*2048,"max_new":20})
        value=json.loads(body)
        assert status==200 and value["usage"]["completion_tokens"]==20
        st=value["x_blood"]
        check_spec(st)
        assert st["prefill_calls"]==1 and st["prefill_chunk"]==2048
        chat={"model":MODEL,"messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":20}
        status,body=request("POST","/v1/chat/completions",dict(chat,stream=False))
        value=json.loads(body)
        assert status==200 and value["usage"]["completion_tokens"]==20
        check_spec(value["x_blood"]["stats"])
        assert value["x_blood"]["stats"]["prefill_calls"]==1
        status,body=request("POST","/v1/chat/completions",dict(chat,stream=True))
        assert status==200 and b"data: [DONE]" in body
        finals=[json.loads(line[6:]) for line in body.decode().splitlines() if line.startswith("data: {")]
        check_spec(finals[-1]["x_blood"])
        assert finals[-1]["x_blood"]["prefill_calls"]==1
        print("PASS: opt-in speculative/adaptive and large-read synthetic counters on raw, chat JSON and SSE.")
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait(timeout=10)
if __name__=="__main__": main()
