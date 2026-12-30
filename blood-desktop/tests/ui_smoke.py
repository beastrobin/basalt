"""Optional headless interaction test using the already-installed Edge and Playwright.
The application itself has no Playwright, Python or Node runtime dependency.
"""
import os, pathlib, subprocess, threading, time
from playwright.sync_api import sync_playwright, expect
from smoke import MockServer, Mock, unused

def main():
    root=pathlib.Path(__file__).resolve().parent.parent
    exe=root/"build/BloodBasaltDesktop.exe"
    edge=pathlib.Path(os.environ.get("ProgramFiles(x86)","C:/Program Files (x86)"))/"Microsoft/Edge/Application/msedge.exe"
    mock=MockServer(("127.0.0.1",0),Mock);mock.received=[]
    threading.Thread(target=mock.serve_forever,daemon=True).start()
    base=f"http://127.0.0.1:{mock.server_port}"
    port=unused();url=f"http://127.0.0.1:{port}"
    env=dict(os.environ,BLOOD_DESKTOP_PORT=str(port),CUDA_VISIBLE_DEVICES="-1")
    p=subprocess.Popen([str(exe),"--headless","--base",base],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        time.sleep(.3)
        assert p.poll() is None
        with sync_playwright() as pw:
            browser=pw.chromium.launch(executable_path=str(edge),headless=True,args=["--disable-gpu","--no-first-run","--disable-extensions"])
            page=browser.new_page(viewport={"width":1360,"height":900},device_scale_factor=1)
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.goto(url)
            expect(page.locator("#model")).to_have_value("mock-qwen",timeout=15000)
            expect(page.locator("#modelCount")).to_have_text("2")
            page.locator("#navMonitor").click()
            expect(page.locator("#dashboard")).to_be_visible()
            expect(page.locator("#gpuCards")).to_contain_text("Mock NVIDIA GPU")
            expect(page.locator("#gpuCards")).to_contain_text("67.5 W")
            expect(page.locator("#dashKPIs")).to_contain_text("0 / 4")
            page.screenshot(path=str(root/"build/desktop-monitor-preview.png"))
            page.locator("#navRequests").click()
            expect(page.locator("#requestsPage")).to_be_visible()
            expect(page.locator("#requestRows")).to_contain_text("r_12")
            expect(page.locator("#requestRows")).to_contain_text("189.5")
            assert "PRIVATE_TRANSCRIPT_DO_NOT_FORWARD" not in page.locator("#requestsPage").inner_text()
            page.screenshot(path=str(root/"build/desktop-requests-preview.png"))
            mock.metrics_mode="missing"
            page.locator("#requestRefresh").click()
            expect(page.locator("#requestSource")).to_contain_text("未提供")
            expect(page.locator("#requestRows")).to_be_empty()
            mock.metrics_mode="valid"
            page.locator("#navChat").click()
            page.evaluate("""() => { window.observedVisibleText=[];
                new MutationObserver(()=>{ const a=document.querySelector(".assistantText");
                    if(a)window.observedVisibleText.push(a.textContent); })
                .observe(document.querySelector("#messages"),{subtree:true,childList:true,characterData:true}); }""")
            page.locator("#prompt").fill("normal")
            page.locator("#send").click()
            answer=page.locator(".assistantText").last
            expect(answer).to_have_text("你好 world",timeout=10000)
            observed=page.evaluate("window.observedVisibleText")
            assert "你好" in observed,observed
            expect(page.locator("#tokens")).to_have_text("7")
            expect(page.locator("#turns")).to_have_text("1")
            expect(page.locator(".reasoning").last).to_have_text("thinking")
            page.screenshot(path=str(root/"build/desktop-chat-preview.png"))
            page.locator("#clear").click()
            expect(page.locator("#empty")).to_be_visible()
            page.locator("#prompt").fill("stop");page.locator("#send").click()
            expect(page.locator(".assistantText").last).to_contain_text("x")
            page.locator("#stop").click()
            expect(page.locator("#stop")).to_be_hidden(timeout=15000)
            expect(page.locator("#turns")).to_have_text("0")
            page.locator("#navSettings").click()
            expect(page.locator("#settings")).to_be_visible()
            page.locator("#base").fill("http://example.com")
            page.locator("#connect").click()
            expect(page.locator("#settingError")).to_be_visible()
            page.locator("#base").fill(base)
            page.locator("#connect").click()
            expect(page.locator("#settings")).to_be_hidden()
            expect(page.locator("#model")).to_have_value("mock-qwen")
            assert not errors,errors
            print("PASS: actual monitor/request tabs and unsupported endpoint recovery, Edge headless DOM interaction, live discovery, incremental displayed chat, reasoning/usage, clear, stop and invalid endpoint dialog.")
            browser.close()
    finally:
        if p.poll() is None:p.terminate();p.wait(timeout=5)
        mock.shutdown();mock.server_close()
if __name__=="__main__":main()
