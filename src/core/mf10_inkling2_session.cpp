// src/core/mf10_inkling2_session.cpp - the MF10 Inkling-2 session / layer-split / cache planning Blood ABI
// bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood mf10_inkling2_session export
// expects and hands the decision back. The stock inkling2 memory_plan.cpp (layer_dense_bytes, split_visit_kv,
// split_bytes s.layer, plan_memory p.experts_total_bytes / p.host.pinned) + caches.hpp (visit_cells) consume it
// under BLOOD_MF10_INKLING2_SESSION=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf10_inkling2_session.hpp"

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

std::atomic<uint64_t> g_mf10_calls{0};
thread_local basalt::core::mf10::Mf10Status g_mf10_status = basalt::core::mf10::Mf10Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf10Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf10Fn g_mf10 = nullptr;
bool g_mf10_tried = false;
bool mf10_load(std::string& err) {
    if (g_mf10 != nullptr) return true;
    if (g_mf10_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf10_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF10_INKLING2_SESSION=1 but blood_m193.dll did not load"; return false; }
    g_mf10 = (Mf10Fn) GetProcAddress(h, "mf10_inkling2_session");
    if (g_mf10 == nullptr) { err = "blood_m193.dll is missing mf10_inkling2_session"; return false; }
    return true;
}
bool mf10_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf10::Mf10Status;
    if (!mf10_load(err)) { g_mf10_status = Mf10Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf10(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf10_status = Mf10Status::Exc; err = "Blood mf10 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf10_status = Mf10Status::Ok;
        g_mf10_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf10 typed unsupported";
        g_mf10_status = Mf10Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf10 plan failed";
    g_mf10_status = Mf10Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf10 {

bool blood_mf10_enabled() {
    const char* e = std::getenv("BLOOD_MF10_INKLING2_SESSION");
    return e != nullptr && std::string(e) == "1";
}
Mf10Status last_status() { return g_mf10_status; }
uint64_t call_count() { return g_mf10_calls.load(std::memory_order_relaxed); }

uint64_t blood_layer_dense_bytes(int64_t n_embd, int64_t k_proj, int64_t k_q8_row, uint64_t spq, uint64_t spkv,
                                 uint64_t spn, bool bf16_trunk) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) n_embd);
    wr_u64(in.data(), 16, (uint64_t) k_proj);
    wr_u64(in.data(), 24, (uint64_t) k_q8_row);
    wr_u64(in.data(), 32, spq);
    wr_u64(in.data(), 40, spkv);
    wr_u64(in.data(), 48, spn);
    wr_u64(in.data(), 56, bf16_trunk ? 1 : 0);
    if (!mf10_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_embd; (void) k_proj; (void) k_q8_row; (void) spq; (void) spkv; (void) spn; (void) bf16_trunk; return 0;
#endif
}

uint64_t blood_split_visit_kv(int64_t k_kv_heads, uint64_t kv_row_bytes, int64_t want, uint64_t n_sess, bool swa,
                              uint64_t gran, uint64_t visit_cache_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) k_kv_heads);
    wr_u64(in.data(), 16, kv_row_bytes);
    wr_u64(in.data(), 24, (uint64_t) want);
    wr_u64(in.data(), 32, n_sess);
    wr_u64(in.data(), 40, swa ? 1 : 0);
    wr_u64(in.data(), 48, gran);
    wr_u64(in.data(), 56, visit_cache_bytes);
    if (!mf10_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) k_kv_heads; (void) kv_row_bytes; (void) want; (void) n_sess; (void) swa; (void) gran; (void) visit_cache_bytes; return 0;
#endif
}

uint64_t blood_visit_cells(bool ring, int64_t window, int64_t context, int64_t k_decode_rows) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, ring ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) window);
    wr_u64(in.data(), 24, (uint64_t) context);
    wr_u64(in.data(), 32, (uint64_t) k_decode_rows);
    if (!mf10_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) ring; (void) window; (void) context; (void) k_decode_rows; return 0;
#endif
}

uint64_t blood_expert_layer_bytes(int64_t n_expert, uint64_t expert_stride, uint64_t dense, int64_t visits,
                                  uint64_t split_visit_kv) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) n_expert);
    wr_u64(in.data(), 16, expert_stride);
    wr_u64(in.data(), 24, dense);
    wr_u64(in.data(), 32, (uint64_t) visits);
    wr_u64(in.data(), 40, split_visit_kv);
    if (!mf10_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_expert; (void) expert_stride; (void) dense; (void) visits; (void) split_visit_kv; return 0;
#endif
}

uint64_t blood_experts_total_bytes(int64_t n_layers, int64_t n_expert, uint64_t blob_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) n_layers);
    wr_u64(in.data(), 16, (uint64_t) n_expert);
    wr_u64(in.data(), 24, blob_bytes);
    if (!mf10_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_layers; (void) n_expert; (void) blob_bytes; return 0;
#endif
}

uint64_t blood_host_pinned_bytes(int64_t n_vocab, int64_t n_embd, uint64_t vision_size) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) n_vocab);
    wr_u64(in.data(), 16, (uint64_t) n_embd);
    wr_u64(in.data(), 24, vision_size);
    if (!mf10_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_vocab; (void) n_embd; (void) vision_size; return 0;
#endif
}

}  // namespace basalt::core::mf10
