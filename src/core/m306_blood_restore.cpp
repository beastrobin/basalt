// M306 safe predicate bridge. The unsafe variable-length replay entry point is
// deliberately absent. Resolve only the new fixed-size ABI; default is stock.
#include "basalt/core/m306_blood_restore.hpp"
#include <array>
#include <atomic>
#include <cstdlib>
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
using basalt::core::m306::Status;
std::atomic<uint64_t> g_calls{0};
thread_local Status g_status=Status::DllFail;
#ifdef _WIN32
using Fn=uint64_t (*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api { Fn run{}; int32_t (*enter)(){}; void (*leave)(){}; int32_t (*trap)(){}; };
const Api& load() noexcept {
    static const Api api=[]() noexcept -> Api {
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,
                                 LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!h) return {};
        Api a{reinterpret_cast<Fn>(GetProcAddress(h,"m306_restore_predicate")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
              reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code"))};
        if(!a.run||!a.enter||!a.leave||!a.trap){FreeLibrary(h);return {};}
        return a;
    }();
    return api;
}
#endif
} // namespace

namespace basalt::core::m306 {
bool enabled() {
    const char* e=std::getenv("BLOOD_M306_RESTORE_PREDICATES");
    return e && e[0]=='1' && e[1]=='\0';
}
Status last_status(){return g_status;}
uint64_t call_count(){return g_calls.load(std::memory_order_relaxed);}

bool try_predicate(Predicate pred,bool a,bool b,bool c,bool& result) {
#ifdef _WIN32
    const auto& api=load();
    if(!api.run){g_status=Status::DllFail;return false;}
    if(api.enter()!=0){g_status=Status::ThreadFail;return false;}
    struct ThreadExit { const Api& api; ~ThreadExit(){api.leave();} } exit{api};
    const std::array<uint64_t,4> in{uint64_t(pred),uint64_t(a),uint64_t(b),uint64_t(c)};
    std::array<uint64_t,2> out{};
    std::array<uint8_t,128> err{};
    uint64_t rc=1;
    try {
        rc=api.run(reinterpret_cast<const uint8_t*>(in.data()),sizeof(in),
                   reinterpret_cast<uint8_t*>(out.data()),sizeof(out),err.data(),err.size());
    } catch (...) {g_status=Status::Exc;return false;}
    if(api.trap()!=0){g_status=Status::Trap;return false;}
    if(rc!=0){g_status=rc==2?Status::Unsupported:Status::BloodErr;return false;}
    if(out[0]!=30602u){g_status=Status::Truncated;return false;}
    if(out[1]>1){g_status=Status::BadPlan;return false;}
    result=out[1]!=0;
    g_status=Status::Ok;
    g_calls.fetch_add(1,std::memory_order_relaxed);
    return true;
#else
    (void)pred;(void)a;(void)b;(void)c;(void)result;
    g_status=Status::DllFail;return false;
#endif
}
} // namespace basalt::core::m306
