#include "sol_adapter_plan.hpp"
#include <atomic>
#include <array>

#if defined(_WIN32) && defined(BLOOD_SOL_ADAPTER_PLAN)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#ifdef BLOOD_SOL_ADAPTER_PLAN
namespace basalt::adapter::detail::sol {
namespace {
std::atomic<uint64_t> successes[Count]{};
#ifdef _WIN32
using Fn = uint64_t (*)(const uint8_t*, size_t, const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
struct Api {
    Fn run{};
    int32_t (*enter)(){};
    void (*leave)(){};
    int32_t (*trap)(){};
};
template<class T>
T sym(HMODULE dll, const char* name) noexcept { return std::bit_cast<T>(GetProcAddress(dll, name)); }
const Api& resolve() noexcept {
    static const Api api = []() noexcept -> Api {
        const HMODULE dll = LoadLibraryExW(L"blood_m193.dll", nullptr,
                                           LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!dll) return {};
        Api a{sym<Fn>(dll, "sol_adapter_plan_v1"), sym<int32_t(*)()>(dll, "blood_thread_enter"),
              sym<void(*)()>(dll, "blood_thread_leave"), sym<int32_t(*)()>(dll, "blood_last_trap_code")};
        if (!a.run || !a.enter || !a.leave || !a.trap) { FreeLibrary(dll); return {}; }
        return a;
    }();
    return api;
}
#endif
}

bool enabled() noexcept {
#ifdef _WIN32
    wchar_t value[2]{};
    return GetEnvironmentVariableW(L"BLOOD_SOL_ADAPTER_PLAN", value, 2) == 1 && value[0] == L'1';
#else
    return false;
#endif
}

Status run(std::span<const uint64_t> in, std::span<uint64_t> out, std::span<const uint8_t> payload) noexcept {
    if (!enabled()) return Status::Unavailable;
#ifdef _WIN32
    static_assert(std::endian::native == std::endian::little);
    const auto& api = resolve();
    if (!api.run || api.enter() != 0) return Status::Unavailable;
    const uint64_t empty{};
    uint64_t writable_empty{};
    std::array<uint8_t, 128> err{};
    // ABI sizes are byte counts; the flat buffers are aligned little-endian words.
    const uint64_t rc = api.run(reinterpret_cast<const uint8_t*>(in.empty() ? &empty : in.data()), in.size_bytes(), payload.empty() ? reinterpret_cast<const uint8_t*>(&empty) : payload.data(), payload.size(),
                                reinterpret_cast<uint8_t*>(out.empty() ? &writable_empty : out.data()), out.size_bytes(),
                                err.data(), err.size());
    const int trap = api.trap();
    api.leave();
    if (trap == 0 && rc <= static_cast<uint64_t>(Status::Unknown)) return static_cast<Status>(rc);
#else
    (void) in; (void) out; (void) payload;
#endif
    return Status::Unavailable;
}
void consumed(Op op) noexcept { successes[op].fetch_add(1, std::memory_order_relaxed); }
uint64_t calls(Op op) noexcept { return successes[op].load(std::memory_order_relaxed); }

bool geometry(Op op, std::span<const uint64_t> a, std::span<const uint64_t> b,
              bool one_hot, uint64_t experts, double config_rank, bool own_ranks, Geometry& result) {
    if (!enabled() || a.empty() || b.empty() || a.size() > 4 || b.size() > 4) return false;
    std::array<uint64_t, 15> in{op, a.size(), b.size(), (uint64_t) one_hot, experts,
                               std::bit_cast<uint64_t>(config_rank), (uint64_t) own_ranks};
    for (size_t i = 0; i < a.size(); ++i) in[7+i] = a[i];
    for (size_t i = 0; i < b.size(); ++i) in[11+i] = b[i];
    std::array<uint64_t, 10> out{};
    if (run(in,out) != Status::Ok || out[0] < 1 || out[0] > kMaxRank ||
        out[1] == 0 || out[2] == 0 || out[3] == 0 ||
        out[1] > INT32_MAX || out[2] > INT32_MAX || out[3] > INT32_MAX) return false;
    const uint64_t max_stride = (uint64_t) INT32_MAX * kMaxRank;
    for (size_t i = 4; i < out.size(); ++i) if (out[i] == 0 || out[i] > max_stride) return false;
    result = {out[0],out[1],out[2],out[3],out[4],out[5],out[6],out[7],out[8],out[9]};
    consumed(op);
    return true;
}
}
#endif
