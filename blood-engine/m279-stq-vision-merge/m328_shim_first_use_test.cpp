// Actual m161 frontend shim through failed and retried concurrent first use.
// The valid DLL is the owner fixture; real M294 routing, no real encoder.
#include <windows.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
extern "C" {
int64_t bb_m161_open(const uint8_t*,uint64_t,uint64_t);
int bb_m161_info(int64_t,uint64_t*,uint64_t);
int64_t bb_m161_image_count(int64_t);
int bb_m161_close(int64_t);
}
static int checks=0;
void ck(bool ok){++checks;if(!ok){std::printf("FAIL %d\n",checks);std::abort();}}
void wave(bool success){
    constexpr int count=16;
    std::atomic<int> ready{0},ok{0};
    std::atomic<bool> start{false};
    std::vector<std::thread> threads;
    for(int i=0;i<count;++i)threads.emplace_back([&]{
        ++ready;
        while(!start.load())std::this_thread::yield();
        const uint8_t name[]="synthetic-owner-fixture";
        const auto h=bb_m161_open(name,sizeof(name)-1,1);
        if(!success){if(!h)++ok;return;}
        uint64_t embd=0;
        if(h>0 && bb_m161_info(h,&embd,1)==0 && embd==4 &&
            bb_m161_image_count(h)==0 && bb_m161_close(h)==0)++ok;
    });
    while(ready.load()!=count)std::this_thread::yield();
    start=true;
    for(auto& t:threads)t.join();
    ck(ok==count);
}
int wmain(int argc,wchar_t** argv){
    ck(argc==3);
    wchar_t path[MAX_PATH];
    const DWORD n=GetModuleFileNameW(nullptr,path,MAX_PATH);
    ck(n>0&&n<MAX_PATH);
    wchar_t* slash=wcsrchr(path,L'\\');ck(slash!=nullptr);
    slash[1]=0;
    ck(wcscat_s(path,MAX_PATH,L"m161_pipeline.dll")==0);
    ck(GetFileAttributesW(path)==INVALID_FILE_ATTRIBUTES);
    wave(false);ck(!GetModuleHandleW(L"m161_pipeline.dll"));
    ck(CopyFileW(argv[1],path,TRUE));
    wave(false);ck(!GetModuleHandleW(L"m161_pipeline.dll"));
    ck(DeleteFileW(path));
    ck(CopyFileW(argv[2],path,TRUE));
    wave(true);ck(GetModuleHandleW(L"m161_pipeline.dll")!=nullptr);
    wave(true);
    std::printf("M328 actual frontend concurrent first-use/retry PASS %d checks (4 waves x16 callers)\n",checks);
}
