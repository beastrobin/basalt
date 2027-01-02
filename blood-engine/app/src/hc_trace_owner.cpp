// A single HTTP loop owns the recorder. No user data, engine state, or device
// identifiers enter the ring. The steady clock controls both stamps and expiry.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cwchar>
#include <stdint.h>

namespace {
constexpr size_t capacity = 4096;
constexpr const char* routes[] = {"", "models", "chat", "completions", "responses", "messages"};
struct Event { uint64_t tag, stamp_us; size_t route; };
std::array<Event, capacity> events{};
uint64_t written = 0, sequence = 0, window_us = 0;
wchar_t directory[768];

uint64_t steady_us() {
    using namespace std::chrono;
    return (uint64_t)duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}
}

extern "C" __declspec(dllexport) int64_t bb_hc_rec_start(int64_t sec, const char* dir, int64_t len) {
    if (window_us || sec <= 0 || sec > 60 || !dir || len <= 0 || len >= 480) return -1;
    for (int64_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)dir[i];
        if (c < 32 || c == 127) return -2;
    }
    wchar_t wide[480];
    int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, dir, (int)len, wide, _countof(wide) - 1);
    if (count <= 0) return -2;
    wide[count] = L'\0';
    auto chars = GetFullPathNameW(wide, _countof(directory), directory, nullptr);
    if (!chars || chars >= _countof(directory)) return -8;
    if (!CreateDirectoryW(directory, nullptr) && GetLastError() != ERROR_ALREADY_EXISTS) return -8;
    const auto attrs = GetFileAttributesW(directory);
    if (attrs == INVALID_FILE_ATTRIBUTES || !(attrs & FILE_ATTRIBUTE_DIRECTORY)) return -8;
    window_us = static_cast<uint64_t>(sec) * 1000000;
    return 0;
}

extern "C" __declspec(dllexport) int64_t bb_hc_rec_event(int64_t tag, int64_t route) {
    if (!window_us || tag <= 0 || route <= 0 || route >= (int64_t)_countof(routes)) return -3;
    events[written++ % capacity] = {static_cast<uint64_t>(tag), steady_us(), static_cast<size_t>(route)};
    return 0;
}

extern "C" __declspec(dllexport) int64_t bb_hc_rec_dump(char* out, int64_t cap) {
    if (!out || cap <= 0 || cap > INT32_MAX) return -6;
    if (!window_us) return -7;
    using namespace std::chrono;
    auto epoch_ms = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
    wchar_t path[1024];
    const int chars = swprintf(path, _countof(path), L"%ls\\blood-host-trace-%lld-%lu-%llu.json",
                               directory, (long long)epoch_ms, GetCurrentProcessId(),
                               (unsigned long long)++sequence);
    if (chars <= 0 || chars >= (int)_countof(path)) return -9;
    if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, path, -1, out, (int)cap, nullptr, nullptr)) return -9;
    FILE* file = _wfopen(path, L"wbx");
    if (!file) return -8;
    uint64_t now = steady_us(), kept = 0;
    const uint64_t first = written > capacity ? written - capacity : 0;
    std::fputs("{\"traceEvents\":[", file);
    for (uint64_t i = first; i < written; ++i) {
        const auto& e = events[i % capacity];
        if (now - e.stamp_us > window_us) continue;
        std::fprintf(file, "%s{\"name\":\"host_http_intake\",\"ph\":\"i\",\"s\":\"t\","
                     "\"ts\":%llu,\"pid\":1,\"tid\":1,\"args\":{\"request\":%llu,\"route\":\"%s\"}}",
                     kept++ ? "," : "", (unsigned long long)e.stamp_us,
                     (unsigned long long)e.tag, routes[e.route]);
    }
    std::fprintf(file, "],\"bloodHc\":{\"scope\":\"host_http_intake\",\"events\":%llu,\"ring_s\":%llu}}\n",
                 (unsigned long long)kept, (unsigned long long)(window_us / 1000000));
    const bool flushed = std::fflush(file) == 0 && !std::ferror(file);
    if (std::fclose(file) != 0 || !flushed) {
        DeleteFileW(path);
        return -8;
    }
    return 0;
}
