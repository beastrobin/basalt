// src/core/m214_blood_conv.cpp - the M214 conversation store container hash Blood ABI bridge.
// Loads blood_m193.dll once, runs the pure Blood m214_conv_hash export (the XXH64 container hash
// every container checksum is built on). The stock conversation_store_hash delegates to it under
// BLOOD_M214_BLOOD_CONV_META=1; write_container / read_index ensure the DLL first and fail closed
// (named) when it is missing, never a silent fallback to the stock C++ XXH64.
#include "basalt/core/m214_blood_conv.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace {
typedef uint64_t (*M214Fn)(const uint8_t*, size_t, uint64_t);
M214Fn g_m214 = nullptr;
std::atomic<uint64_t> g_m214_calls{0};
bool g_m214_tried = false;

bool m214_load(std::string& err) {
    if (g_m214 != nullptr) return true;
    if (g_m214_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m214_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M214_BLOOD_CONV_META=1 but blood_m193.dll did not load"; return false; }
    g_m214 = (M214Fn)GetProcAddress(h, "m214_conv_hash");
    if (g_m214 == nullptr) { err = "blood_m193.dll is missing m214_conv_hash"; return false; }
    return true;
}
}  // namespace

namespace basalt::core::m214 {

bool blood_conv_meta_enabled() {
    const char* e = std::getenv("BLOOD_M214_BLOOD_CONV_META");
    return e != nullptr && std::string(e) == "1";
}

bool ensure(std::string& err) { return m214_load(err); }

uint64_t conv_hash(const void* data, size_t n, uint64_t seed) {
    std::string err;
    // A bare hash call with the DLL missing returns 0; the container path (write_container /
    // read_index) ensures first and names the failure, so the 0 never reaches a container silently.
    if (!m214_load(err)) return 0;
    g_m214_calls.fetch_add(1, std::memory_order_relaxed);
    return g_m214((const uint8_t*) data, n, seed);
}

uint64_t call_count() { return g_m214_calls.load(std::memory_order_relaxed); }

}  // namespace basalt::core::m214

#else
namespace basalt::core::m214 {
bool blood_conv_meta_enabled() { return false; }
bool ensure(std::string& err) { err = "BLOOD_M214_BLOOD_CONV_META=1 but this build has no blood_m193.dll"; return false; }
uint64_t conv_hash(const void*, size_t, uint64_t) { return 0; }
uint64_t call_count() { return 0; }
}  // namespace basalt::core::m214
#endif