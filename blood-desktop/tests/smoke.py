"""Local deterministic smoke; no production API or GPU is used."""
from __future__ import annotations
import argparse, contextlib, http.client, http.server, json, os, pathlib, socket, subprocess, threading, time

class MockServer(http.server.ThreadingHTTPServer):
    def handle_error(self,request,client_address):
        # Intentional stop/timeout disconnects are normal for streaming tests.
        return

class Mock(http.server.BaseHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    def log_message(self,*args): pass
    def do_GET(self):
        if self.path=="/metrics":
            mode=getattr(self.server,"metrics_mode","valid")
            if mode=="missing": self.send_error(404); return
            if mode=="prometheus": data=b"requests_total 8\n"
            elif mode=="malformed": data=b'{"oops":true}'
            else:
                data=json.dumps({
                    "engine":{"model":"mock-qwen","engine":"0.12.0","commit":"test","quant":"NVFP4","kv":"fp16","context":524288,"spec":5},
                    "live":{"state":"idle","tok_s":None,"prefill_tok_s_mean":None,"queued":0,"slots":{"active":0,"total":4,"queue_depth":0},"kv":{"used_tokens":0,"capacity_tokens":2097152}},
                    "totals":{"requests":12,"prompt":123456,"reused":45678,"written":2048},
                    "hardware":{"cpu":7.2,"ram_used":32*2**30,"ram_total":128*2**30,"gpus":[{"index":1,"util":0,"mem_used":22*2**30,"mem_total":96*2**30,"temp":35,"power":67.5,"power_limit":300,"pcie_gen":4,"pcie_width":4}]},
                    "hardware_static":{"gpus":[{"index":1,"name":"Mock NVIDIA GPU"}]},
                    "requests":[{"id":"r_12","time":1798626645,"finish":"stop","prompt_tokens":1024,"reused":0,"output_tokens":64,"decode_tok_s":189.5,"ttft_s":0.3,"duration_s":0.8,"prompt":"PRIVATE_TRANSCRIPT_DO_NOT_FORWARD"},
                        {"id":"r_11","time":1798626600,"finish":"length","prompt_tokens":512,"reused":256,"output_tokens":32,"decode_tok_s":180.0,"ttft_s":0.25,"duration_s":0.5}],
                    "secret":"PRIVATE_TRANSCRIPT_DO_NOT_FORWARD"
                }).encode()
            self.send_response(200);self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data);return
        if self.path!="/v1/models": self.send_error(404); return
        data=json.dumps({"data":[{"id":"mock-qwen"},{"id":"mock-mistral"}]}).encode()
        self.send_response(200);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data)
    def do_POST(self):
        if self.path!="/v1/chat/completions": self.send_error(404); return
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt=body["messages"][-1]["content"]
        self.server.received.append(body)
        if prompt=="error":
            data=b'{"error":"test failure"}';self.send_response(500);self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data);return
        self.send_response(200);self.send_header("Content-Type","text/event-stream");self.send_header("Connection","close");self.end_headers();self.close_connection=True
        def emit(v):
            self.wfile.write(("data: "+json.dumps(v,ensure_ascii=False)+"\r\n\r\n").encode());self.wfile.flush()
        def delta(text): return {"choices":[{"delta":{"content":text},"finish_reason":None}]}
        try:
            if prompt=="eof":
                emit(delta("partial"));return
            if prompt=="stop":
                for _ in range(20): emit(delta("x"));time.sleep(.12)
            else:
                time.sleep(.12);emit({"choices":[{"delta":{"reasoning_content":"thinking"},"finish_reason":None}]})
                time.sleep(.18)
                split=("data: "+json.dumps(delta("你好"),ensure_ascii=False)+"\n\n").encode()
                at=split.index("你".encode())+1;self.wfile.write(split[:at]);self.wfile.flush();time.sleep(.05);self.wfile.write(split[at:]);self.wfile.flush()
                time.sleep(.9);emit(delta(" world"))
            emit({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":7,"prompt_tokens":10,"total_tokens":17}})
            self.wfile.write(b"data: [DONE]\n\n");self.wfile.flush()
        except (BrokenPipeError,ConnectionResetError,OSError): pass

def unused():
    with socket.socket() as s:s.bind(("127.0.0.1",0));return s.getsockname()[1]

def main():
    arg=argparse.ArgumentParser();arg.add_argument("--exe",type=pathlib.Path,default=pathlib.Path("build/BloodBasaltDesktop.exe"));arg.add_argument("--screenshot",action="store_true");a=arg.parse_args()
    exe=a.exe.resolve()
    mock=MockServer(("127.0.0.1",0),Mock);mock.received=[]
    threading.Thread(target=mock.serve_forever,daemon=True).start()
    base=f"http://127.0.0.1:{mock.server_port}"
    port=unused();origin=f"http://127.0.0.1:{port}"
    env=os.environ.copy();env.update(BLOOD_DESKTOP_PORT=str(port),CUDA_VISIBLE_DEVICES="-1")
    p=subprocess.Popen([str(exe),"--headless","--base",base],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    mock2=None
    def req(method,path,body=None,origin_override=None):
        conn=http.client.HTTPConnection("127.0.0.1",port,timeout=8)
        hdr={"Connection":"close"}
        if body is not None:hdr.update({"Content-Type":"application/json","Origin":origin if origin_override is None else origin_override})
        conn.request(method,path,body=None if body is None else json.dumps(body).encode(),headers=hdr)
        return conn,conn.getresponse()
    def jsonreq(method,path,body=None,origin_override=None):
        c,r=req(method,path,body,origin_override)
        try:return r.status,json.loads(r.read())
        finally:c.close()
    def stream(prompt):
        c,r=req("POST","/api/chat",{"prompt":prompt,"model":"mock-qwen","effort":"high","max_tokens":64})
        assert r.status==200,(r.status,r.read())
        return c,r
    def readstream(prompt):
        c,r=stream(prompt);events=[]
        try:
            while (line:=r.readline()):
                if line.startswith(b"data:"):events.append((time.monotonic(),json.loads(line[5:])))
        finally:c.close()
        return events
    try:
        end=time.monotonic()+20
        while True:
            if p.poll() is not None:raise AssertionError(("service exited",p.communicate()))
            try:
                if jsonreq("GET","/api/state")[0]==200:break
            except OSError:pass
            assert time.monotonic()<end,"startup timeout";time.sleep(.15)
        # Browser asset and explicit loopback origin.
        c,r=req("GET","/");html=r.read();c.close()
        assert r.status==200 and b"Blood Basalt" in html and b"http://127.0.0.1:8085" in html
        assert jsonreq("POST","/api/clear",{},"http://evil.invalid")[0]==400
        c,r=req("POST","/api/clear");assert r.status==400;c.close()
        code,st=jsonreq("GET","/api/discover");assert code==200 and st["models"]==["mock-qwen","mock-mistral"] and st["metrics"]["discovery_status"]==200
        assert jsonreq("POST","/api/connect",{"base":"http://example.com"})[0]==400
        assert jsonreq("POST","/api/connect",{"base":origin})[0]==400
        assert jsonreq("POST","/api/connect",{"base":"http://127.0.0.1:0"+str(port)})[0]==400
        code,metrics=jsonreq("GET","/api/monitor")
        assert code==200 and metrics["available"] and metrics["source"]==base+"/metrics",metrics
        assert metrics["gpus"][0]["name"]=="Mock NVIDIA GPU" and metrics["gpus"][0]["power"]==67.5,metrics
        assert metrics["gpus"][0]["util"]==0 and metrics["live"]["tok_s"] is None and metrics["slots"]["active"]==0,metrics
        assert metrics["requests"][0]["output_tokens"]==64 and metrics["totals"]["requests"]==12,metrics
        assert "PRIVATE_TRANSCRIPT_DO_NOT_FORWARD" not in json.dumps(metrics) and "prompt" not in metrics["requests"][0],metrics
        for mode in ("missing","prometheus","malformed"):
            mock.metrics_mode=mode
            code,m=jsonreq("GET","/api/monitor")
            assert code==200 and not m["available"] and "gpus" not in m,(mode,m)
        mock.metrics_mode="valid"
        e=readstream("normal")
        deltas=[(t,v["text"]) for t,v in e if v["type"]=="delta"]
        assert "".join(v for _,v in deltas)=="你好 world",e
        assert deltas[-1][0]-deltas[0][0]>.25,("not incremental",deltas)
        done=[v for _,v in e if v["type"]=="done"]
        assert len(done)==1 and done[0]["metrics"]["completion_tokens"]==7 and done[0]["metrics"]["usage_reported"],e
        _,st=jsonreq("GET","/api/state")
        assert st["history"]==[{"role":"user","content":"normal"},{"role":"assistant","content":"你好 world"}],st
        assert any(v["type"]=="reasoning" for _,v in e)
        assert mock.received[-1]["reasoning_effort"]=="high"
        for failure in ("error","eof"):
            e=readstream(failure);assert any(v["type"]=="error" for _,v in e) and not any(v["type"]=="done" for _,v in e),e
            assert len(jsonreq("GET","/api/state")[1]["history"])==2
        c,r=stream("stop")
        while True:
            line=r.readline()
            if line.startswith(b"data:") and json.loads(line[5:])["type"]=="delta":break
        r.close();c.close()
        assert len(jsonreq("GET","/api/state")[1]["history"])==2,"stopped turn committed"
        assert jsonreq("POST","/api/clear",{})[1]["history"]==[]
        mock2=MockServer(("127.0.0.1",0),Mock);mock2.received=[]
        threading.Thread(target=mock2.serve_forever,daemon=True).start()
        base2=f"http://127.0.0.1:{mock2.server_port}"
        code,switched=jsonreq("POST","/api/connect",{"base":base2})
        assert code==200 and switched["base"]==base2 and switched["models"]==["mock-qwen","mock-mistral"]
        assert not switched["metrics"]["request_observed"]
        assert any(v["type"]=="done" for _,v in readstream("normal"))
        assert len(mock2.received)==1
        assert jsonreq("POST","/api/clear",{})[1]["history"]==[]
        collision=subprocess.run([str(exe),"--headless","--base",base],env=env,capture_output=True,timeout=5)
        assert collision.returncode==3,collision.stdout
        if a.screenshot:
            edge=pathlib.Path(os.environ.get("ProgramFiles(x86)","C:/Program Files (x86)"))/"Microsoft/Edge/Application/msedge.exe"
            out=pathlib.Path("build/desktop-preview.png").resolve();profile=pathlib.Path("build/screenshot-profile").resolve()
            run=subprocess.run([str(edge),"--headless","--disable-gpu","--no-first-run","--disable-extensions",f"--user-data-dir={profile}",
                                 "--window-size=1360,900","--hide-scrollbars","--virtual-time-budget=3000",f"--screenshot={out}",origin],capture_output=True,timeout=30)
            assert out.exists() and out.stat().st_size>5000,run.stderr
        assert jsonreq("POST","/api/quit",{})[0]==200
        assert p.wait(timeout=5)==0
        print("PASS: metrics whitelist/zero-vs-null/missing/invalid schema, embedded UI, same-origin gate, live mock model discovery, loopback-only configuration, incremental UTF-8 SSE, usage/history, HTTP error/EOF rollback, stop recovery, clear, exclusive port, clean quit.")
        print(f"Observed delta separation: {(deltas[-1][0]-deltas[0][0])*1000:.0f} ms")
    finally:
        if p.poll() is None:p.terminate();p.wait(timeout=5)
        mock.shutdown();mock.server_close()
        if mock2:mock2.shutdown();mock2.server_close()
if __name__=="__main__":main()
