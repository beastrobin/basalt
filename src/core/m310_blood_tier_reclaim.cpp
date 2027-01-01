// M310 staged bridge: the input is a single immutable host-policy snapshot,
// recaptured by the caller for each decision. Runtime gate and trap-aware
// thread entry/leave follow the proven M248 integration pattern.
#include "basalt/core/m310_blood_tier_reclaim.hpp"
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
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
using basalt::core::m310::Status;
using Input = std::array<uint64_t, 8>;
using Output = std::array<uint64_t, 3>;
std::atomic<uint64_t> g_calls{0};
thread_local Status g_status = Status::DllFail;
#ifdef _WIN32
using Fn = uint64_t (*)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
struct Api {
    Fn run{};
    int32_t (*enter)(){};
    void (*leave)(){};
    int32_t (*trap)(){};
};

const Api& load() noexcept {
    static const Api api = []() noexcept -> Api {
        HMODULE h = LoadLibraryExW(L"blood_m193.dll", nullptr,
                                  LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!h) return {};
        Api a{reinterpret_cast<Fn>(GetProcAddress(h, "m310_tier_reclaim_stage_plan")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h, "blood_thread_enter")),
              reinterpret_cast<void(*)()>(GetProcAddress(h, "blood_thread_leave")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h, "blood_last_trap_code"))};
        if (!a.run || !a.enter || !a.leave || !a.trap) { FreeLibrary(h); return {}; }
        return a;
    }();
    return api;
}
#endif

bool run(const Input& in, Output& out) {
#ifdef _WIN32
    const auto& api = load();
    if (!api.run) { g_status=Status::DllFail; return false; }
    if (api.enter() != 0) { g_status=Status::ThreadFail; return false; }
    struct ThreadExit { const Api& api; ~ThreadExit() { api.leave(); } } exit{api};
    std::array<uint8_t, 512> err{};
    uint64_t rc = 1;
    try {
        rc = api.run(reinterpret_cast<const uint8_t*>(in.data()), sizeof(in),
                     reinterpret_cast<uint8_t*>(out.data()), sizeof(out), err.data(), err.size());
    } catch (...) {
        g_status=Status::Exc; return false;
    }
    if (api.trap() != 0) { g_status=Status::Trap; return false; }
    if (rc != 0) { g_status=rc == 2 ? Status::Unsupported : Status::BloodErr; return false; }
    // A missing/old/trapped/short output cannot masquerade as a successful zero plan.
    if (out[0] != 31002u) { g_status=Status::Truncated; return false; }
    return true;
#else
    (void) in; (void) out; g_status=Status::DllFail; return false;
#endif
}

bool success() { g_status=Status::Ok; g_calls.fetch_add(1, std::memory_order_relaxed); return true; }
bool bad() { g_status=Status::BadPlan; return false; }
} // namespace

namespace basalt::core::m310 {
bool enabled() {
    const char* e = std::getenv("BLOOD_M310_TIER_RECLAIM");
    return e && e[0] == '1' && e[1] == '\0';
}
Status last_status() { return g_status; }
uint64_t m310_calls() { return g_calls.load(std::memory_order_relaxed); }

bool room_plan(uint64_t modules, uint64_t reserve, int64_t main_homes, uint64_t floor,
               bool tiered, bool has_token, RoomPlan& result) {
    const Input in{0, modules, reserve, uint64_t(main_homes), floor, uint64_t(tiered), uint64_t(has_token), 0};
    Output out{};
    if (!run(in, out)) return false;
    if (out[1] > reserve || out[2] < floor) return bad();
    result={out[1], out[2]};
    return success();
}

bool regrow_plan(uint64_t free_b, uint64_t floor, uint64_t keep, int64_t mapped,
                 int64_t full, RegrowPlan& result) {
    const Input in{1,free_b,floor,keep,uint64_t(mapped),uint64_t(full),0,0};
    Output out{};
    if (!run(in, out)) return false;
    if (mapped < 0 || full < mapped || out[1] > 1 ||
        out[2] > uint64_t(std::numeric_limits<int64_t>::max())) return bad();
    const uint64_t lent=uint64_t(full-mapped);
    // all must mean all unmapped bytes can be restored while retaining the floor.
    // Partial budget may be smaller than a segment; VMM remains stock.
    if (out[1] != 0) {
        if (out[2] != lent || free_b < floor || free_b-floor < lent) return bad();
    } else {
        if (out[2] > (free_b > keep ? free_b-keep : 0)) return bad();
    }
    result={out[1] != 0, int64_t(out[2])};
    return success();
}

bool capacity_plan(uint64_t free_b, uint64_t room, uint64_t floor, uint64_t one_each,
                   int64_t want, int64_t& result) {
    const Input in{2,free_b,room,floor,one_each,uint64_t(want),0,0};
    Output out{};
    if (!run(in, out)) return false;
    if (out[1] > uint64_t(want > 0 ? want : 0) ||
        (out[1] > 0 && (one_each == 0 || out[1] > (free_b > floor ? (free_b-floor)/one_each : 0)))) return bad();
    result=int64_t(out[1]);
    return success();
}
} // namespace basalt::core::m310
