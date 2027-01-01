// src/core/m197_blood_experts.cpp - the M197 experts.layout Blood ABI bridge. Loads
// blood_m193.dll once (the engine is Windows; the cdylib sits beside it), calls the pure Blood
// m197_experts_layout export and hands the flat schedule back. The stock gemma4 / mistral5 pack
// loaders consume it under BLOOD_M197_BLOOD_EXPERTS=1; a missing DLL or a Blood error is fatal
// (fail closed), never a silent fallback to the C++ parse.
#include "basalt/core/m197_blood_experts.hpp"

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
typedef uint64_t (*M197FnPlan)(const uint8_t*, size_t, int64_t, uint8_t*, size_t, uint8_t*, size_t);
M197FnPlan g_m197_plan = nullptr;
std::atomic<uint64_t> g_m197_calls{0};
bool g_m197_tried = false;

bool m197_load(std::string& err) {
    if (g_m197_plan != nullptr) return true;
    if (g_m197_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m197_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M197_BLOOD_EXPERTS=1 but blood_m193.dll did not load"; return false; }
    g_m197_plan = (M197FnPlan)GetProcAddress(h, "m197_experts_layout");
    if (g_m197_plan == nullptr) { err = "blood_m193.dll is missing m197_experts_layout"; return false; }
    return true;
}

uint64_t m197_rd(const uint8_t* b, int off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }
}  // namespace

namespace basalt::core::m197 {

bool blood_experts_enabled() {
    const char* e = std::getenv("BLOOD_M197_BLOOD_EXPERTS");
    return e != nullptr && std::string(e) == "1";
}

bool blood_experts_plan(const std::string& text, int64_t n_layers, std::vector<int64_t>& gu,
                        std::vector<int64_t>& dt, std::vector<uint64_t>& off, std::vector<uint64_t>& by,
                        uint64_t& n_expert, uint64_t& total, std::string& err) {
    if (!m197_load(err)) return false;
    const uint64_t nl = n_layers > 0 ? (uint64_t) n_layers : 0;
    std::vector<uint8_t> out(24 + (size_t) nl * 32, 0);
    std::vector<uint8_t> errbuf(512, 0);
    g_m197_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m197_plan((const uint8_t*) text.data(), text.size(), n_layers, out.data(),
                                    out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood experts.layout plan failed";
        return false;
    }
    n_expert = m197_rd(out.data(), 0);
    total = m197_rd(out.data(), 8);
    const uint64_t onl = m197_rd(out.data(), 16);
    gu.assign((size_t) onl, 0);
    dt.assign((size_t) onl, 0);
    off.assign((size_t) onl, 0);
    by.assign((size_t) onl, 0);
    for (uint64_t l = 0; l < onl; ++l) {
        const int b = 24 + (int) l * 32;
        gu[(size_t) l] = (int64_t) m197_rd(out.data(), b);
        dt[(size_t) l] = (int64_t) m197_rd(out.data(), b + 8);
        off[(size_t) l] = m197_rd(out.data(), b + 16);
        by[(size_t) l] = m197_rd(out.data(), b + 24);
    }
    return true;
}

uint64_t call_count() { return g_m197_calls.load(std::memory_order_relaxed); }

}  // namespace basalt::core::m197

#else
// Non-Windows: the opt-in reports the DLL path unavailable, so the loaders fail closed.
namespace basalt::core::m197 {
bool blood_experts_enabled() { return false; }
bool blood_experts_plan(const std::string&, int64_t, std::vector<int64_t>&, std::vector<int64_t>&,
                        std::vector<uint64_t>&, std::vector<uint64_t>&, uint64_t&, uint64_t&,
                        std::string& err) {
    err = "BLOOD_M197_BLOOD_EXPERTS=1 but this build has no blood_m193.dll";
    return false;
}
uint64_t call_count() { return 0; }
}  // namespace basalt::core::m197
#endif