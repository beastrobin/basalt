// Real v2 DLL forwarding shim for bounded mark-plan fault injection.
#include <windows.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <atomic>
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
static HMODULE real(){static HMODULE h=LoadLibraryExW(L"m322_real.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);return h;}
static bool f(const char* n){char b[64]{};GetEnvironmentVariableA("M322_FAULT",b,sizeof b);return !strcmp(b,n);}
static std::atomic<uint64_t> calls{},faults{};
static std::atomic<bool> waiting{},released{};
extern "C" __declspec(dllexport) uint64_t fault_count(int n){return n?faults.load():calls.load();}
extern "C" __declspec(dllexport) bool wait_race(){
    const auto end=GetTickCount64()+5000;
    while(!waiting.load(std::memory_order_acquire)&&GetTickCount64()<end)Sleep(1);
    return waiting.load(std::memory_order_acquire);
}
extern "C" __declspec(dllexport) void release_race(){released.store(true,std::memory_order_release);}
extern "C" __declspec(dllexport) int32_t blood_thread_enter(){return f("thread")?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_thread_enter"))();}
extern "C" __declspec(dllexport) void blood_thread_leave(){reinterpret_cast<void(*)()>(GetProcAddress(real(),"blood_thread_leave"))();}
extern "C" __declspec(dllexport) int32_t blood_last_trap_code(){if(f("trap")){++faults;return 1;}return reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_last_trap_code"))();}
extern "C" __declspec(dllexport) uint64_t m322_filedreads_consumer_plan_v2(const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne){
    ++calls;
    if(f("race")){
        ++faults;waiting.store(true,std::memory_order_release);
        const auto end=GetTickCount64()+5000;
        while(!released.load(std::memory_order_acquire)&&GetTickCount64()<end)Sleep(1);
        return 1;
    }
    if(f("rc")){++faults;return 1;}
    if(f("native")){++faults;RaiseException(0xe0000322,0,0,nullptr);}
    auto rc=reinterpret_cast<Fn>(GetProcAddress(real(),"m322_filedreads_consumer_plan_v2"))(in,ni,out,no,err,ne);
    if(rc)return rc;
    auto* w=reinterpret_cast<uint64_t*>(out);
    if(f("code")){w[0]=2;++faults;}
    if(f("count")){w[1]=UINT64_MAX;++faults;}
    if(f("first")){w[2]=65;++faults;}
    if(f("failed")){w[3]^=1;++faults;}
    if(f("processed")){w[4]=65;++faults;}
    if(f("mask")){w[5]^=1;++faults;}
    if(f("marker")){w[6]=0;++faults;}
    return 0;
}
