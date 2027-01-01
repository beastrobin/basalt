#include <windows.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
static HMODULE real(){static HMODULE h=LoadLibraryExW(L"real_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);return h;}
static bool f(const char* s){char b[64]{};GetEnvironmentVariableA("M312_TEST_FAULT",b,sizeof b);return !strcmp(b,s);}
static uint64_t rd(const uint8_t* b,size_t o){uint64_t v;memcpy(&v,b+o,8);return v;}
static void wr(uint8_t* b,size_t o,uint64_t v){memcpy(b+o,&v,8);}
extern "C" __declspec(dllexport) int32_t blood_thread_enter(){return f("thread")?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_thread_enter"))();}
extern "C" __declspec(dllexport) void blood_thread_leave(){reinterpret_cast<void(*)()>(GetProcAddress(real(),"blood_thread_leave"))();}
extern "C" __declspec(dllexport) int32_t blood_last_trap_code(){return f("trap")?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_last_trap_code"))();}
extern "C" __declspec(dllexport) uint32_t m312_expert_cache_admit_plan_v3_abi(){return f("abi")?2:3;}
extern "C" __declspec(dllexport) uint64_t m312_expert_cache_admit_plan_v3(const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne){
    if(f("rc"))return 1;if(f("native"))RaiseException(0xe0000312,0,0,nullptr);
    static std::atomic<unsigned> retires{0};
    if(f("partial")&&rd(in,8)==3&&++retires%2==0)return 1;
    auto rc=reinterpret_cast<Fn>(GetProcAddress(real(),"m312_expert_cache_admit_plan_v3"))(in,ni,out,no,err,ne);
    if(rc)return rc;
    if(f("marker"))wr(out,16,31202);
    if(f("result"))wr(out,24,UINT64_MAX-1);
    if(f("next"))wr(out,32,UINT64_MAX);
    if(f("admitted"))wr(out,40,UINT64_MAX);
    if(f("cursor"))wr(out,48,UINT64_MAX-1);
    if(f("write"))wr(out,56,3);
    if(f("slot"))wr(out,64,UINT64_MAX-1);
    return 0;
}
