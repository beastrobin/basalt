#include <windows.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
static HMODULE real(){static HMODULE h=LoadLibraryExW(L"real_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);return h;}
static bool f(const char* s){char b[64]{};GetEnvironmentVariableA("M315_TEST_FAULT",b,sizeof b);return !strcmp(b,s);}
static void wr(uint8_t* b,size_t o,uint64_t v){memcpy(b+o,&v,8);}
static thread_local bool late=false;
static thread_local uint32_t entered=0,left=0,bodies=0;
extern "C" __declspec(dllexport) uint64_t m315_test_lifecycle(uint32_t which){
    return which==0?entered:which==1?left:bodies;
}
extern "C" __declspec(dllexport) int32_t blood_thread_enter(){
    late=false;
    if(f("enter_native"))RaiseException(0xe0000316,0,0,nullptr);
    if(f("thread"))return 1;
    const auto rc=reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_thread_enter"))();
    if(rc==0)++entered;
    return rc;
}
extern "C" __declspec(dllexport) void blood_thread_leave(){
    reinterpret_cast<void(*)()>(GetProcAddress(real(),"blood_thread_leave"))();
    ++left;
    if(f("leave_native"))RaiseException(0xe0000317,0,0,nullptr);
}
extern "C" __declspec(dllexport) int32_t blood_last_trap_code(){return (f("trap")||(late&&f("late_trap")))?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_last_trap_code"))();}
extern "C" __declspec(dllexport) int32_t blood_cdylib_last_trap(){return (f("cdtrap")||(late&&f("late_cdtrap")))?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_cdylib_last_trap"))();}
extern "C" __declspec(dllexport) uint32_t m315_direct_load_v2_abi(){return f("abi")?1:2;}
static uint64_t run(const char* sym,const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne){
    if(f("rc"))return 1;if(f("native"))RaiseException(0xe0000315,0,0,nullptr);
    if(f("empty"))return 0;
    if(f("partial")){wr(out,0,0);wr(out,8,2);wr(out,16,31503);return 0;}
    ++bodies;
    auto rc=reinterpret_cast<Fn>(GetProcAddress(real(),sym))(in,ni,out,no,err,ne);
    if(rc)return rc;
    late=true;
    if(f("marker"))wr(out,16,31502);
    return 0;
}
extern "C" __declspec(dllexport) uint64_t m315_direct_order_v2(const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne){
    auto rc=run("m315_direct_order_v2",in,ni,out,no,err,ne);if(rc)return rc;
    if(f("order_count"))wr(out,24,513);
    if(f("order_index"))wr(out,32,UINT64_MAX-1);
    if(f("order_dup")){uint64_t first;memcpy(&first,out+32,8);wr(out,40,first);}
    if(f("order_tail"))wr(out,no-8,UINT64_MAX);
    return 0;
}
extern "C" __declspec(dllexport) uint64_t m315_direct_stage_v2(const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne){
    auto rc=run("m315_direct_stage_v2",in,ni,out,no,err,ne);if(rc)return rc;
    if(f("stage_ss"))wr(out,24,UINT64_MAX);
    if(f("stage_next"))wr(out,32,UINT64_MAX);
    if(f("stage_skip"))wr(out,40,UINT64_MAX);
    if(f("stage_span"))wr(out,48,UINT64_MAX);
    if(f("stage_padded"))wr(out,56,UINT64_MAX);
    if(f("stage_fits"))wr(out,64,2);
    if(f("stage_admit"))wr(out,72,2);
    return 0;
}
