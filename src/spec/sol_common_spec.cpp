#include "sol_common_spec.hpp"

#include <atomic>

#if defined(_WIN32) && defined(BLOOD_SOL_COMMON_SPEC)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#ifdef BLOOD_SOL_COMMON_SPEC
namespace basalt::spec::sol {
namespace {
std::atomic<uint64_t> successes[OpCount]{};
#ifdef _WIN32
using Fn = uint64_t (*)(const std::byte*, size_t, const std::byte*, size_t,
                         const std::byte*, size_t, std::byte*, size_t, std::byte*, size_t);

struct Api {
    Fn run{};
    int32_t (*enter)(){};
    void (*leave)(){};
    int32_t (*trap)(){};
};

template<class T>
T symbol(HMODULE dll, const char* name) noexcept { return std::bit_cast<T>(GetProcAddress(dll, name)); }

const Api& resolve() noexcept {
    // Search controlled DLL directories, not CWD or PATH; pin the validated module.
    static const Api api = []() noexcept -> Api {
        const HMODULE dll = LoadLibraryExW(L"blood_m193.dll", nullptr, LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!dll) return {};
        Api a;
        a.run = symbol<Fn>(dll, "sol_common_spec_v1");
        a.enter = symbol<decltype(a.enter)>(dll, "blood_thread_enter");
        a.leave = symbol<decltype(a.leave)>(dll, "blood_thread_leave");
        a.trap = symbol<decltype(a.trap)>(dll, "blood_last_trap_code");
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
    return GetEnvironmentVariableW(L"BLOOD_SOL_COMMON_SPEC", value, 2) == 1 && value[0] == L'1';
#else
    return false;
#endif
}

Status dispatch(std::span<const uint64_t> args, Bytes primary, Bytes extra, Writable out) noexcept {
    if (!enabled()) return Status::Unavailable;
#ifdef _WIN32
    static_assert(std::endian::native == std::endian::little);
    const auto& api = resolve();
    if (!api.run || api.enter() != 0) return Status::Unavailable;
    const auto words = std::as_bytes(args);
    // Never give FFI an absent pointer even for an empty slice.
    const std::byte empty{};
    std::byte writable_empty{};
    std::array<std::byte, 128> err{};
    const auto st = api.run(words.empty() ? &empty : words.data(), words.size(),
                       primary.empty() ? &empty : primary.data(), primary.size(),
                       extra.empty() ? &empty : extra.data(), extra.size(),
                       out.empty() ? &writable_empty : out.data(), out.size(), err.data(), err.size());
    // An embedded runtime trap returns a zero sentinel which is not a successful decision.
    const auto trap = api.trap();
    api.leave();
    if (trap == 0 && st <= static_cast<uint64_t>(Status::Unknown)) return static_cast<Status>(st);
#else
    (void) args; (void) primary; (void) extra; (void) out;
#endif
    return Status::Unavailable;
}

void consumed(Op op) noexcept { successes[op].fetch_add(1, std::memory_order_relaxed); }
uint64_t calls(Op op) noexcept { return successes[op].load(std::memory_order_relaxed); }
} // namespace basalt::spec::sol
#endif
