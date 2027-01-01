#include "sol_conversation_restore.hpp"
#include <atomic>
#include <array>

#if defined(_WIN32) && defined(BLOOD_SOL_CONV_RESTORE)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#ifdef BLOOD_SOL_CONV_RESTORE
namespace basalt::core::sol_restore {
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
        Api a{sym<Fn>(dll, "sol_conversation_restore_v1"), sym<int32_t(*)()>(dll, "blood_thread_enter"),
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
    return GetEnvironmentVariableW(L"BLOOD_SOL_CONV_RESTORE", value, 2) == 1 && value[0] == L'1';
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

}
#endif
