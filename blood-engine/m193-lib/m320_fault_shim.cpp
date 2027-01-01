// CPU test shim for M320 ABI: real export with a selected fault.
#include <windows.h>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <atomic>
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
static HMODULE real(){static HMODULE h=LoadLibraryExW(L"m320_real.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);return h;}
static bool f(const char* n){char b[64]{};GetEnvironmentVariableA("M320_FAULT",b,sizeof b);return !strcmp(b,n);}
static std::atomic<uint64_t> calls{},hits{},faults{};
extern "C" __declspec(dllexport) uint64_t fault_count(int n){return n==0?calls.load():n==1?hits.load():faults.load();}
extern "C" __declspec(dllexport) int32_t blood_thread_enter(){return f("thread")?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_thread_enter"))();}
extern "C" __declspec(dllexport) void blood_thread_leave(){reinterpret_cast<void(*)()>(GetProcAddress(real(),"blood_thread_leave"))();}
extern "C" __declspec(dllexport) int32_t blood_last_trap_code(){if(f("trap")){++faults;return 1;}return reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_last_trap_code"))();}
extern "C" __declspec(dllexport) uint64_t m320_loader_file_open_plan(const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne){
    ++calls;const bool hit=reinterpret_cast<const uint64_t*>(in)[2]!=0;
    if(hit)++hits;
    if(f("rc")||(hit&&f("hit"))){++faults;return 1;}
    if(f("native")){++faults;RaiseException(0xe0000320,0,0,nullptr);}
    auto rc=reinterpret_cast<Fn>(GetProcAddress(real(),"m320_loader_file_open_plan"))(in,ni,out,no,err,ne);
    if(rc)return rc;
    auto* w=reinterpret_cast<uint64_t*>(out);
    if(f("code")){w[0]=2;++faults;}
    if(f("caller")){w[1]^=1;++faults;}
    if(f("owns")){w[2]^=1;++faults;}
    if(f("failed")){w[3]^=1;++faults;}
    if(f("open")){w[4]^=1;++faults;}
    if(f("direct")){w[5]^=1;++faults;}
    if(f("cache")){w[6]^=1;++faults;}
    if(f("marker")){w[7]=0;++faults;}
    return 0;
}
