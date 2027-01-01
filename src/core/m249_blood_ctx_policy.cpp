// src/core/m249_blood_ctx_policy.cpp - the M249 deepseek41 context policy Blood ABI bridge. Loads
// blood_m193.dll once, packs each decision's flat input the pure Blood m249_ctx_policy export expects
// and hands the decision back. The stock ctxp (context_policy.hpp) consumes it under
// BLOOD_M249_CTX_POLICY=1; a missing DLL or a Blood error is fatal (fail closed).
#include "basalt/core/m249_blood_ctx_policy.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <vector>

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
void wr_u64(uint8_t* b, size_t off, uint64_t v) { memcpy(b + off, &v, 8); }
uint64_t rd_u64(const uint8_t* b, size_t off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }

std::atomic<uint64_t> g_m249_calls{0};
#ifdef _WIN32
typedef uint64_t (*M249Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M249Fn g_m249 = nullptr;
bool g_m249_tried = false;
bool m249_load(std::string& err) {
    if (g_m249 != nullptr) return true;
    if (g_m249_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m249_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M249_CTX_POLICY=1 but blood_m193.dll did not load"; return false; }
    g_m249 = (M249Fn) GetProcAddress(h, "m249_ctx_policy");
    if (g_m249 == nullptr) { err = "blood_m193.dll is missing m249_ctx_policy"; return false; }
    return true;
}
bool m249_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m249_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m249_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m249(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood context policy failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m249 {

bool blood_ctx_policy_enabled() {
    const char* e = std::getenv("BLOOD_M249_CTX_POLICY");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m249_calls.load(std::memory_order_relaxed); }

uint64_t blood_plan_context(int64_t requested, int64_t native, uint64_t free_bytes,
                            const std::vector<int>& ratios, int fmt, int64_t& context_out, int& refuse_code,
                            int& warn_code, uint64_t& need_out) {
#ifdef _WIN32
    const uint64_t n = ratios.size();
    std::vector<uint8_t> in(40 + n * 16, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) requested);
    wr_u64(in.data(), 16, (uint64_t) native);
    wr_u64(in.data(), 24, free_bytes);
    wr_u64(in.data(), 32, n);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 40 + i * 8, (uint64_t) ratios[i]);
    wr_u64(in.data(), 40 + n * 8, (uint64_t) fmt);
    if (!m249_run(in, out, err)) { context_out = 0; refuse_code = 3; warn_code = 0; need_out = 0; return 1; }
    context_out = (int64_t) rd_u64(out.data(), 0);
    refuse_code = (int) rd_u64(out.data(), 8);
    warn_code = (int) rd_u64(out.data(), 16);
    need_out = rd_u64(out.data(), 24);
    return 0;
#else
    (void) requested; (void) native; (void) free_bytes; (void) ratios; (void) fmt;
    context_out = 0; refuse_code = 3; warn_code = 0; need_out = 0; return 1;
#endif
}

int blood_choose_drafter_card(uint64_t room0, uint64_t room1, uint64_t base0, uint64_t base1, uint64_t exp0,
                              uint64_t exp1, uint64_t drafter_head, uint64_t drafter_card0, bool same_device) {
#ifdef _WIN32
    std::vector<uint8_t> in(80, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, room0);
    wr_u64(in.data(), 16, room1);
    wr_u64(in.data(), 24, base0);
    wr_u64(in.data(), 32, base1);
    wr_u64(in.data(), 40, exp0);
    wr_u64(in.data(), 48, exp1);
    wr_u64(in.data(), 56, drafter_head);
    wr_u64(in.data(), 64, drafter_card0);
    wr_u64(in.data(), 72, same_device ? 1 : 0);
    if (!m249_run(in, out, err)) return 1;
    return (int) rd_u64(out.data(), 0);
#else
    (void) room0; (void) room1; (void) base0; (void) base1; (void) exp0; (void) exp1; (void) drafter_head;
    (void) drafter_card0; (void) same_device; return 1;
#endif
}

uint64_t blood_cache_bytes(int64_t positions, const std::vector<int>& ratios, int fmt) {
#ifdef _WIN32
    const uint64_t n = ratios.size();
    std::vector<uint8_t> in(24 + n * 16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, n);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 24 + i * 8, (uint64_t) ratios[i]);
    wr_u64(in.data(), 24 + n * 8, (uint64_t) fmt);
    if (!m249_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) positions; (void) ratios; (void) fmt; return 0;
#endif
}

uint64_t blood_workspace_bytes(int64_t positions) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) positions);
    if (!m249_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) positions; return 0;
#endif
}

uint64_t blood_context_bytes(int64_t positions, const std::vector<int>& ratios, int fmt) {
#ifdef _WIN32
    const uint64_t n = ratios.size();
    std::vector<uint8_t> in(24 + n * 16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, n);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 24 + i * 8, (uint64_t) ratios[i]);
    wr_u64(in.data(), 24 + n * 8, (uint64_t) fmt);
    if (!m249_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) positions; (void) ratios; (void) fmt; return 0;
#endif
}

uint64_t blood_cache_rows(int64_t positions, int64_t ratio) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, (uint64_t) ratio);
    if (!m249_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) positions; (void) ratio; return 0;
#endif
}

bool blood_owns_cache(int layer, int ratio) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, (uint64_t) layer);
    wr_u64(in.data(), 16, (uint64_t) ratio);
    if (!m249_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) layer; (void) ratio; return false;
#endif
}

std::vector<int> blood_split_cuts(int n_layers) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8 + 4 * 8, 0);
    std::string err;
    wr_u64(in.data(), 0, 7);
    wr_u64(in.data(), 8, (uint64_t) n_layers);
    if (!m249_run(in, out, err)) return {};
    const uint64_t nc = rd_u64(out.data(), 0);
    std::vector<int> cuts(nc);
    for (uint64_t i = 0; i < nc; ++i) cuts[i] = (int) rd_u64(out.data(), 8 + i * 8);
    return cuts;
#else
    (void) n_layers; return {};
#endif
}

bool blood_pool_refusal(uint64_t budget, uint64_t first) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 8);
    wr_u64(in.data(), 8, budget);
    wr_u64(in.data(), 16, first);
    if (!m249_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) budget; (void) first; return false;
#endif
}

void blood_mean_expert_slot_bytes(const std::vector<uint64_t>& layer_avg_blob, int cut, uint64_t out[2]) {
#ifdef _WIN32
    const uint64_t n = layer_avg_blob.size();
    std::vector<uint8_t> in(24 + n * 8, 0), o(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 9);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, (uint64_t) cut);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 24 + i * 8, layer_avg_blob[i]);
    if (!m249_run(in, o, err)) { out[0] = 0; out[1] = 0; return; }
    out[0] = rd_u64(o.data(), 0);
    out[1] = rd_u64(o.data(), 8);
#else
    (void) layer_avg_blob; (void) cut; out[0] = 0; out[1] = 0;
#endif
}

}  // namespace basalt::core::m249