#include <windows.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
static HMODULE real(){static HMODULE h=LoadLibraryExW(L"real_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);return h;}
static bool f(const char* s){char b[64]{};GetEnvironmentVariableA("MF65_TEST_FAULT",b,sizeof b);return !strcmp(b,s);}
static void wr(uint8_t* b,size_t o,uint64_t v){memcpy(b+o,&v,8);}
extern "C" __declspec(dllexport) int32_t blood_thread_enter(){return f("thread")?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_thread_enter"))();}
extern "C" __declspec(dllexport) void blood_thread_leave(){reinterpret_cast<void(*)()>(GetProcAddress(real(),"blood_thread_leave"))();}
extern "C" __declspec(dllexport) int32_t blood_last_trap_code(){return f("trap")?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_last_trap_code"))();}
extern "C" __declspec(dllexport) int32_t blood_cdylib_last_trap(){return f("cdtrap")?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_cdylib_last_trap"))();}
extern "C" __declspec(dllexport) uint32_t mf65_ernie55_session_init_card_host_v2_abi(){return f("abi")?1:2;}
extern "C" __declspec(dllexport) uint64_t mf65_ernie55_session_init_card_host_v2(const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne){
    if(f("rc"))return 1;if(f("native"))RaiseException(0xe0000650,0,0,nullptr);
    if(f("no_write"))return 0;
    if(f("short")){wr(out,0,0);wr(out,8,2);wr(out,16,65003);return 0;}
    auto rc=reinterpret_cast<Fn>(GetProcAddress(real(),"mf65_ernie55_session_init_card_host_v2"))(in,ni,out,no,err,ne);
    if(rc)return rc;
    if(f("marker"))wr(out,16,65002);
    if(f("first"))wr(out,24,UINT64_MAX-1);
    if(f("second"))wr(out,32,UINT64_MAX-1);
    if(f("third"))wr(out,40,UINT64_MAX-1);
    return 0;
}
