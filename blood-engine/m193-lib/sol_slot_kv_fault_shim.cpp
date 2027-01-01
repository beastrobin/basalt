// CPU test shim for exact v1 ABI; forwards real export or injects a fault.
#include <windows.h>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <atomic>
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
static HMODULE real(){static HMODULE h=LoadLibraryExW(L"slot_kv_real.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);return h;}
static bool f(const char* name){char b[64]{};GetEnvironmentVariableA("SOL_SLOT_KV_FAULT",b,sizeof b);return !strcmp(b,name);}
static std::atomic<uint64_t> calls{},faults{};
extern "C" __declspec(dllexport) uint64_t fault_count(int n){return n?faults.load():calls.load();}
extern "C" __declspec(dllexport) int32_t blood_thread_enter(){return f("thread")?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_thread_enter"))();}
extern "C" __declspec(dllexport) void blood_thread_leave(){reinterpret_cast<void(*)()>(GetProcAddress(real(),"blood_thread_leave"))();}
extern "C" __declspec(dllexport) int32_t blood_last_trap_code(){if(f("trap")){++faults;return 1;}return reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_last_trap_code"))();}
extern "C" __declspec(dllexport) uint64_t sol_qwen_slot_kv_plan_v1(const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne){
    ++calls;
    const auto phase=*reinterpret_cast<const uint64_t*>(in);
    char ph[]="phase0";ph[5]=char('0'+phase);
    if(f("rc")||f(ph)){++faults;return 1;}
    if(f("native")){++faults;RaiseException(0xe0000347,0,0,nullptr);}
    auto rc=reinterpret_cast<Fn>(GetProcAddress(real(),"sol_qwen_slot_kv_plan_v1"))(in,ni,out,no,err,ne);
    if(rc)return rc;
    auto* w=reinterpret_cast<uint64_t*>(out);
    if(f("code")){w[0]=1;++faults;}
    if(f("action")){w[1]=1;++faults;} // fold-error could be valid, use impossible instead
    if(f("action"))w[1]=UINT64_MAX;
    if(f("value")){w[2]^=1;++faults;}
    if(f("marker")){w[3]=0;++faults;}
    return 0;
}
