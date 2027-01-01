// src/core/mf20_glm5next_cache_decision.cpp - the MF20 GLM-5.2-Next actual cache planning / decision host control
// Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// mf20_glm5next_cache_decision export expects and hands the decision back. The stock glm5next prefill_plan.hpp
// (window_units, kda_units, max_chunk) and cache_buf.cpp (GlmCaches::alloc) consume it under
// BLOOD_MF20_GLM5NEXT_CACHE_DECISION=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf20_glm5next_cache_decision.hpp"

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

std::atomic<uint64_t> g_mf20_calls{0};
thread_local basalt::core::mf20::Mf20Status g_mf20_status = basalt::core::mf20::Mf20Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf20Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf20Fn g_mf20 = nullptr;
bool g_mf20_tried = false;
bool mf20_load(std::string& err) {
    if (g_mf20 != nullptr) return true;
    if (g_mf20_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf20_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF20_GLM5NEXT_CACHE_DECISION=1 but blood_m193.dll did not load"; return false; }
    g_mf20 = (Mf20Fn) GetProcAddress(h, "mf20_glm5next_cache_decision");
    if (g_mf20 == nullptr) { err = "blood_m193.dll is missing mf20_glm5next_cache_decision"; return false; }
    return true;
}
bool mf20_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf20::Mf20Status;
    if (!mf20_load(err)) { g_mf20_status = Mf20Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf20(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf20_status = Mf20Status::Exc; err = "Blood mf20 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf20_status = Mf20Status::Ok;
        g_mf20_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf20 typed unsupported";
        g_mf20_status = Mf20Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf20 plan failed";
    g_mf20_status = Mf20Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf20 {

bool blood_mf20_enabled() {
    const char* e = std::getenv("BLOOD_MF20_GLM5NEXT_CACHE_DECISION");
    return e != nullptr && std::string(e) == "1";
}
Mf20Status last_status() { return g_mf20_status; }
uint64_t call_count() { return g_mf20_calls.load(std::memory_order_relaxed); }

WindowUnitsCheck blood_window_units(uint64_t n_embd, uint64_t n_head, uint64_t kda_head_dim, uint64_t idx_dim,
                                    uint64_t kpool, uint64_t idx_top_k, uint64_t kv_lora, uint64_t v_dim,
                                    uint64_t qk_dim, uint64_t q_lora, uint64_t idx_heads, uint64_t n_ff,
                                    uint64_t n_ff_exp, uint64_t n_shared, uint64_t n_expert, uint64_t n_used,
                                    uint64_t nextn, uint64_t conv, uint64_t context, uint64_t tokens) {
#ifdef _WIN32
    std::vector<uint8_t> in(168, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, n_embd);
    wr_u64(in.data(), 16, n_head);
    wr_u64(in.data(), 24, kda_head_dim);
    wr_u64(in.data(), 32, idx_dim);
    wr_u64(in.data(), 40, kpool);
    wr_u64(in.data(), 48, idx_top_k);
    wr_u64(in.data(), 56, kv_lora);
    wr_u64(in.data(), 64, v_dim);
    wr_u64(in.data(), 72, qk_dim);
    wr_u64(in.data(), 80, q_lora);
    wr_u64(in.data(), 88, idx_heads);
    wr_u64(in.data(), 96, n_ff);
    wr_u64(in.data(), 104, n_ff_exp);
    wr_u64(in.data(), 112, n_shared);
    wr_u64(in.data(), 120, n_expert);
    wr_u64(in.data(), 128, n_used);
    wr_u64(in.data(), 136, nextn);
    wr_u64(in.data(), 144, conv);
    wr_u64(in.data(), 152, context);
    wr_u64(in.data(), 160, tokens);
    WindowUnitsCheck r{0};
    if (!mf20_run(in, out, err)) return r;
    r.units = rd_u64(out.data(), 0);
    return r;
#else
    (void) n_embd; (void) n_head; (void) kda_head_dim; (void) idx_dim; (void) kpool; (void) idx_top_k; (void) kv_lora;
    (void) v_dim; (void) qk_dim; (void) q_lora; (void) idx_heads; (void) n_ff; (void) n_ff_exp; (void) n_shared;
    (void) n_expert; (void) n_used; (void) nextn; (void) conv; (void) context; (void) tokens;
    return {0};
#endif
}

uint64_t blood_kda_units(uint64_t n_head, uint64_t kda_head_dim, uint64_t conv, uint64_t kKdaRows, uint64_t tokens) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, n_head);
    wr_u64(in.data(), 16, kda_head_dim);
    wr_u64(in.data(), 24, conv);
    wr_u64(in.data(), 32, kKdaRows);
    wr_u64(in.data(), 40, tokens);
    if (!mf20_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_head; (void) kda_head_dim; (void) conv; (void) kKdaRows; (void) tokens; return 0;
#endif
}

MaxChunkCheck blood_max_chunk(uint64_t n_embd, uint64_t n_head, uint64_t context, uint64_t free_bytes, uint64_t kMargin,
                              uint64_t kMaxChunk, uint64_t one, uint64_t zero, uint64_t extra_units_per_token) {
#ifdef _WIN32
    std::vector<uint8_t> in(80, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, n_embd);
    wr_u64(in.data(), 16, n_head);
    wr_u64(in.data(), 24, context);
    wr_u64(in.data(), 32, free_bytes);
    wr_u64(in.data(), 40, kMargin);
    wr_u64(in.data(), 48, kMaxChunk);
    wr_u64(in.data(), 56, one);
    wr_u64(in.data(), 64, zero);
    wr_u64(in.data(), 72, extra_units_per_token);
    MaxChunkCheck r{false, 0};
    if (!mf20_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.chunk = rd_u64(out.data(), 8);
    return r;
#else
    (void) n_embd; (void) n_head; (void) context; (void) free_bytes; (void) kMargin; (void) kMaxChunk; (void) one;
    (void) zero; (void) extra_units_per_token; return {false, 0};
#endif
}

CacheAllocStridesCheck blood_cache_alloc_strides(uint64_t n_head, uint64_t head_dim, uint64_t conv, uint64_t context,
                                                 uint64_t kv_lora, uint64_t n_pools, uint64_t idx_dim, uint64_t kpool,
                                                 uint64_t kIndexerPendingRows) {
#ifdef _WIN32
    std::vector<uint8_t> in(80, 0), out(40, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, n_head);
    wr_u64(in.data(), 16, head_dim);
    wr_u64(in.data(), 24, conv);
    wr_u64(in.data(), 32, context);
    wr_u64(in.data(), 40, kv_lora);
    wr_u64(in.data(), 48, n_pools);
    wr_u64(in.data(), 56, idx_dim);
    wr_u64(in.data(), 64, kpool);
    wr_u64(in.data(), 72, kIndexerPendingRows);
    CacheAllocStridesCheck r{0, 0, 0, 0, 0};
    if (!mf20_run(in, out, err)) return r;
    r.state_stride = rd_u64(out.data(), 0);
    r.conv_stride = rd_u64(out.data(), 8);
    r.mla_stride = rd_u64(out.data(), 16);
    r.pooled_stride = rd_u64(out.data(), 24);
    r.pend_stride = rd_u64(out.data(), 32);
    return r;
#else
    (void) n_head; (void) head_dim; (void) conv; (void) context; (void) kv_lora; (void) n_pools; (void) idx_dim;
    (void) kpool; (void) kIndexerPendingRows; return {0, 0, 0, 0, 0};
#endif
}

CacheAllocBytesCheck blood_cache_alloc_bytes(uint64_t n_seq, uint64_t n_kda, uint64_t n_mla, uint64_t n_mla_draft,
                                             uint64_t n_idx, uint64_t state_stride, uint64_t conv_stride,
                                             uint64_t mla_stride, uint64_t dlat_stride, uint64_t pooled_stride,
                                             uint64_t pend_stride) {
#ifdef _WIN32
    std::vector<uint8_t> in(96, 0), out(56, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, n_seq);
    wr_u64(in.data(), 16, n_kda);
    wr_u64(in.data(), 24, n_mla);
    wr_u64(in.data(), 32, n_mla_draft);
    wr_u64(in.data(), 40, n_idx);
    wr_u64(in.data(), 48, state_stride);
    wr_u64(in.data(), 56, conv_stride);
    wr_u64(in.data(), 64, mla_stride);
    wr_u64(in.data(), 72, dlat_stride);
    wr_u64(in.data(), 80, pooled_stride);
    wr_u64(in.data(), 88, pend_stride);
    CacheAllocBytesCheck r{0, 0, 0, 0, 0, 0, 0};
    if (!mf20_run(in, out, err)) return r;
    r.f_state = rd_u64(out.data(), 0);
    r.f_conv = rd_u64(out.data(), 8);
    r.f_latent = rd_u64(out.data(), 16);
    r.f_dlat = rd_u64(out.data(), 24);
    r.f_pooled = rd_u64(out.data(), 32);
    r.f_pend = rd_u64(out.data(), 40);
    r.bytes = rd_u64(out.data(), 48);
    return r;
#else
    (void) n_seq; (void) n_kda; (void) n_mla; (void) n_mla_draft; (void) n_idx; (void) state_stride; (void) conv_stride;
    (void) mla_stride; (void) dlat_stride; (void) pooled_stride; (void) pend_stride; return {0, 0, 0, 0, 0, 0, 0};
#endif
}

CacheAllocValidateCheck blood_cache_alloc_validate(int64_t n_seq, int64_t context, uint64_t n_kda, uint64_t n_mla) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) n_seq);
    wr_u64(in.data(), 16, (uint64_t) context);
    wr_u64(in.data(), 24, n_kda);
    wr_u64(in.data(), 32, n_mla);
    CacheAllocValidateCheck r{false, 0};
    if (!mf20_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_seq; (void) context; (void) n_kda; (void) n_mla; return {false, 0};
#endif
}

}  // namespace basalt::core::mf20
