#include <windows.h>
#include <cstdint>
#include <cstring>
#include <cstddef>
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
static HMODULE real(){static HMODULE h=LoadLibraryExW(L"real_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);return h;}
static bool f(const char* s){char b[64]{};GetEnvironmentVariableA("MISTRAL_KV_FAULT",b,sizeof b);return !strcmp(b,s);}
static void wr(uint8_t* b,size_t o,uint64_t x){memcpy(b+o,&x,8);}
static thread_local bool late=false;
extern "C" __declspec(dllexport) uint32_t mf_mistral_kv_owner_v1_abi(){return f("abi")?2:1;}
extern "C" __declspec(dllexport) int32_t blood_thread_enter(){
    late=false;
    if(f("enter_native"))RaiseException(0xe0000711,0,0,nullptr);
    return f("thread")?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_thread_enter"))();
}
extern "C" __declspec(dllexport) void blood_thread_leave(){
    reinterpret_cast<void(*)()>(GetProcAddress(real(),"blood_thread_leave"))();
    if(f("leave_native"))RaiseException(0xe0000712,0,0,nullptr);
}
extern "C" __declspec(dllexport) int32_t blood_last_trap_code(){return (f("trap")||late)?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_last_trap_code"))();}
extern "C" __declspec(dllexport) int32_t blood_cdylib_last_trap(){return f("cdtrap")?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_cdylib_last_trap"))();}
extern "C" __declspec(dllexport) uint64_t mf_mistral_kv_owner_v1(const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne){
    if(f("rc"))return 1;
    if(f("native"))RaiseException(0xe0000713,0,0,nullptr);
    if(f("short")){wr(out,0,1);return 0;}
    auto rc=reinterpret_cast<Fn>(GetProcAddress(real(),"mf_mistral_kv_owner_v1"))(in,ni,out,no,err,ne);
    if(rc)return rc;
    if(f("late"))late=true;
    if(f("marker"))wr(out,8,0);
    if(f("action"))wr(out,16,99);
    if(f("state"))wr(out,24,UINT64_MAX);
    if(f("bytes"))wr(out,56,UINT64_MAX);
    if(f("aux"))wr(out,64,UINT64_MAX);
    return 0;
}
