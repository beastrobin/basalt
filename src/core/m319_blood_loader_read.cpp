// M319 v2 checked synchronous read trajectory. No actual IO or ownership here.
#include "basalt/core/m319_blood_loader_read.hpp"
#include <array>
#include <atomic>
#include <cstdlib>
#include <limits>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
namespace {
using basalt::core::m319_loader::Status;
std::atomic<uint64_t> g_calls{0};
thread_local Status g_status=Status::Disabled;
bool fail(Status v){g_status=v;return false;}
#if defined(_WIN32) && defined(BLOOD_M319_LOADER_READ) && BLOOD_M319_LOADER_READ
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn run{};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};};
const Api& api() noexcept {
    static const Api a=[]() noexcept -> Api{
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return {};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"m319_loader_read_resolve_v2")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
              reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code"))};
        if(!x.run||!x.enter||!x.leave||!x.trap){FreeLibrary(h);return {};}
        return x;
    }();
    return a;
}
uint64_t call_raw(Fn f,const uint8_t* in,size_t ni,uint8_t* out,size_t no,
                  uint8_t* err,size_t ne,bool& trap) {
    __try{return f(in,ni,out,no,err,ne);}
    __except(EXCEPTION_EXECUTE_HANDLER){trap=true;return 1;}
}
using Input=std::array<uint64_t,7>;
using Output=std::array<uint64_t,12>;
bool run(const Input& in,Output& out) {
    const auto& a=api();
    if(!a.run)return fail(Status::DllFail);
    if(a.enter()!=0)return fail(Status::ThreadFail);
    struct Exit{const Api& a;~Exit(){a.leave();}} exit{a};
    std::array<uint8_t,512> err{};
    bool trap=false;uint64_t rc=1;
    try{rc=call_raw(a.run,reinterpret_cast<const uint8_t*>(in.data()),sizeof(in),
        reinterpret_cast<uint8_t*>(out.data()),sizeof(out),err.data(),err.size(),trap);}
    catch(...){return fail(Status::Exc);}
    if(trap||a.trap()!=0)return fail(Status::Trap);
    if(rc!=0)return fail(rc==2?Status::Unsupported:Status::BloodErr);
    return true;
}
#endif
}
namespace basalt::core::m319_loader {
Status last_status(){return g_status;}
uint64_t m319_calls(){return g_calls.load(std::memory_order_relaxed);}
bool blood_enabled(){
#if defined(BLOOD_M319_LOADER_READ) && BLOOD_M319_LOADER_READ
    const char* e=std::getenv("BLOOD_M319_LOADER_READ");
    return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool loader_read_resolve(uint64_t pos,uint64_t n,uint64_t align,bool direct,bool cached,
                         uint64_t mode,uint64_t got,ReadTraj& t) {
    t={};
    if(!blood_enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_M319_LOADER_READ) && BLOOD_M319_LOADER_READ
    constexpr auto max_file=uint64_t(std::numeric_limits<int64_t>::max());
    if(align!=4096||mode>1||pos>max_file||n>max_file-pos||(!direct&&got))
        return fail(Status::Unsupported);
    const uint64_t end=pos+n,pad=mode?0:(align-end%align)%align;
    if(pad>max_file-end)return fail(Status::Unsupported);
    const uint64_t a0=mode?pos:pos-pos%align,a1=end+pad,need=end-a0;
    if(got>a1-a0)return fail(Status::Unsupported);
    const Input in{pos,n,align,direct,cached,mode,got};Output out{};
    if(!run(in,out))return false;
    const bool dc=(mode||direct)&&got>=need;
    uint64_t ff=0,len=0,dst=0,count=0,ret=0,success=0;
    if(dc){ret=mode?0:pos-a0;success=1;}
    else if(cached){
        dst=mode?got:0;ff=pos+dst;len=n-dst;count=len;success=1;
    }
    // A wrong but well-formed range could read/write other file/host bytes;
    // require exact stock trajectory, including refusal and zero semantics.
    const Output expected{0,a0,a1,need,uint64_t(dc),ff,len,dst,count,ret,success,31912};
    if(out!=expected)return fail(Status::BadPlan);
    t={true,out[0],out[1],out[2],out[3],out[4],out[5],out[6],out[7],out[8],out[9],out[10]};
    g_status=Status::Ok;g_calls.fetch_add(1,std::memory_order_relaxed);return true;
#else
    (void)pos;(void)n;(void)align;(void)direct;(void)cached;(void)mode;(void)got;
    return fail(Status::DllFail);
#endif
}
}
