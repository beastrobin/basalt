// src/core/m261_blood_qwen4_grouped_plan.cpp - the M261 Qwen4exp grouped-plan + Alloc Blood ABI bridge.
// Loads blood_m193.dll once, packs each decision's flat input the pure Blood m261_qwen4_grouped_plan
// export expects and hands the decision back. The stock prefill::detail (grouped_plan.hpp + layout.hpp
// Alloc) consumes it under BLOOD_M261_QWEN4_GROUPED_PLAN=1; a missing DLL or a Blood error is fatal
// (fail closed).
#include "basalt/core/m261_blood_qwen4_grouped_plan.hpp"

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
void wr_f64(uint8_t* b, size_t off, double v) { uint64_t u; memcpy(&u, &v, 8); wr_u64(b, off, u); }
double rd_f64(const uint8_t* b, size_t off) { uint64_t u = rd_u64(b, off); double v; memcpy(&v, &u, 8); return v; }

std::atomic<uint64_t> g_m261_calls{0};
#ifdef _WIN32
typedef uint64_t (*M261Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M261Fn g_m261 = nullptr;
bool g_m261_tried = false;
bool m261_load(std::string& err) {
    if (g_m261 != nullptr) return true;
    if (g_m261_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m261_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M261_QWEN4_GROUPED_PLAN=1 but blood_m193.dll did not load"; return false; }
    g_m261 = (M261Fn) GetProcAddress(h, "m261_qwen4_grouped_plan");
    if (g_m261 == nullptr) { err = "blood_m193.dll is missing m261_qwen4_grouped_plan"; return false; }
    return true;
}
bool m261_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m261_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m261_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m261(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood Qwen4 grouped-plan failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m261 {

bool blood_qwen4_grouped_plan_enabled() {
    const char* e = std::getenv("BLOOD_M261_QWEN4_GROUPED_PLAN");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m261_calls.load(std::memory_order_relaxed); }

std::vector<LayerGroupM> blood_build_layer_groups(int64_t lb, int64_t le, int64_t qsa_interval,
                                                  int64_t qsa_per_group) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8 + 256 * 32, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) lb);
    wr_u64(in.data(), 16, (uint64_t) le);
    wr_u64(in.data(), 24, (uint64_t) qsa_interval);
    wr_u64(in.data(), 32, (uint64_t) qsa_per_group);
    std::vector<LayerGroupM> groups;
    if (!m261_run(in, out, err)) return groups;
    const uint64_t ng = rd_u64(out.data(), 0);
    for (uint64_t i = 0; i < ng && i < 256; ++i) {
        LayerGroupM g;
        g.lb = (int64_t) rd_u64(out.data(), 8 + i * 32);
        g.le = (int64_t) rd_u64(out.data(), 16 + i * 32);
        g.qsa_begin = (int64_t) rd_u64(out.data(), 24 + i * 32);
        g.qsa_end = (int64_t) rd_u64(out.data(), 32 + i * 32);
        groups.push_back(g);
    }
    return groups;
#else
    (void) lb; (void) le; (void) qsa_interval; (void) qsa_per_group; return {};
#endif
}

int64_t blood_tap_write_layer(int64_t target_layer, int64_t n_layers, bool hc_mean) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) target_layer);
    wr_u64(in.data(), 16, (uint64_t) n_layers);
    wr_u64(in.data(), 24, hc_mean ? 1 : 0);
    if (!m261_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) target_layer; (void) n_layers; (void) hc_mean; return 0;
#endif
}

uint64_t blood_grouped_host_budget_bytes(uint64_t avail_mib) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, avail_mib);
    if (!m261_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) avail_mib; return 0;
#endif
}

std::vector<SuperWindowM> blood_partition_super_windows(const std::vector<int64_t>& chunk_lens,
                                                        uint64_t rb_row_bytes, uint64_t tap_bytes_per_chunk,
                                                        uint64_t budget_bytes) {
#ifdef _WIN32
    const uint64_t n = chunk_lens.size();
    std::vector<uint8_t> in(40 + n * 8, 0), out(8 + (n + 1) * 32, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, rb_row_bytes);
    wr_u64(in.data(), 24, tap_bytes_per_chunk);
    wr_u64(in.data(), 32, budget_bytes);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 40 + i * 8, (uint64_t) chunk_lens[i]);
    std::vector<SuperWindowM> wins;
    if (!m261_run(in, out, err)) return wins;
    const uint64_t nw = rd_u64(out.data(), 0);
    for (uint64_t i = 0; i < nw; ++i) {
        SuperWindowM w;
        w.chunk_begin = rd_u64(out.data(), 8 + i * 32);
        w.chunk_end = rd_u64(out.data(), 16 + i * 32);
        w.tok_begin = (int64_t) rd_u64(out.data(), 24 + i * 32);
        w.tok_count = (int64_t) rd_u64(out.data(), 32 + i * 32);
        wins.push_back(w);
    }
    return wins;
#else
    (void) chunk_lens; (void) rb_row_bytes; (void) tap_bytes_per_chunk; (void) budget_bytes; return {};
#endif
}

GroupedPlanM blood_plan_layer_grouped(const GroupedPlanInputM& in) {
#ifdef _WIN32
    const uint64_t n = in.chunk_lens.size();
    const uint64_t cl_base = 16;
    std::vector<uint8_t> buf(cl_base + n * 8 + 96, 0), out(128 + (n + 1) * 32, 0);
    std::string err;
    wr_u64(buf.data(), 0, 4);
    wr_u64(buf.data(), 8, n);
    for (uint64_t i = 0; i < n; ++i) wr_u64(buf.data(), cl_base + i * 8, (uint64_t) in.chunk_lens[i]);
    const uint64_t sc = cl_base + n * 8;
    wr_u64(buf.data(), sc, (uint64_t) in.pos0);
    wr_u64(buf.data(), sc + 8, (uint64_t) in.n_groups);
    wr_u64(buf.data(), sc + 16, (uint64_t) in.n_qsa_groups);
    wr_u64(buf.data(), sc + 24, in.rb_row_bytes);
    wr_u64(buf.data(), sc + 32, in.tap_bytes_per_chunk);
    wr_u64(buf.data(), sc + 40, in.kv_block_bytes);
    wr_u64(buf.data(), sc + 48, (uint64_t) in.page_size);
    wr_u64(buf.data(), sc + 56, in.disk_kv ? 1 : 0);
    wr_f64(buf.data(), sc + 64, in.link_gbps);
    wr_f64(buf.data(), sc + 72, in.card_bw_gbps);
    wr_u64(buf.data(), sc + 80, (uint64_t) in.qsa_interval);
    wr_u64(buf.data(), sc + 88, in.host_budget_bytes);
    GroupedPlanM plan;
    if (!m261_run(buf, out, err)) return plan;
    plan.use_grouped = rd_u64(out.data(), 0) != 0;
    plan.max_win_tokens = (int64_t) rd_u64(out.data(), 8);
    plan.max_win_chunks = rd_u64(out.data(), 16);
    plan.est_kv_saved_ms = rd_f64(out.data(), 24);
    plan.est_rb_ms = rd_f64(out.data(), 32);
    const uint64_t nw = rd_u64(out.data(), 40);
    for (uint64_t i = 0; i < nw; ++i) {
        SuperWindowM w;
        w.chunk_begin = rd_u64(out.data(), 128 + i * 32);
        w.chunk_end = rd_u64(out.data(), 136 + i * 32);
        w.tok_begin = (int64_t) rd_u64(out.data(), 144 + i * 32);
        w.tok_count = (int64_t) rd_u64(out.data(), 152 + i * 32);
        plan.windows.push_back(w);
    }
    return plan;
#else
    (void) in; return {};
#endif
}

AllocM blood_alloc_take(uint64_t n, uint64_t sizeof_t, bool count_only, bool has_base, uint64_t used,
                        uint64_t cap) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, sizeof_t);
    wr_u64(in.data(), 24, count_only ? 1 : 0);
    wr_u64(in.data(), 32, has_base ? 1 : 0);
    wr_u64(in.data(), 40, used);
    wr_u64(in.data(), 48, cap);
    AllocM a;
    if (!m261_run(in, out, err)) return a;
    a.bytes = rd_u64(out.data(), 0);
    a.used_after = rd_u64(out.data(), 8);
    a.ok = rd_u64(out.data(), 16) != 0;
    a.p_off = rd_u64(out.data(), 24);
    return a;
#else
    (void) n; (void) sizeof_t; (void) count_only; (void) has_base; (void) used; (void) cap; return {};
#endif
}

}  // namespace basalt::core::m261