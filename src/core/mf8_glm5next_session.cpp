// src/core/mf8_glm5next_session.cpp - the MF8 GLM5Next session memory / cache planning Blood ABI bridge. Loads
// blood_m193.dll once, packs each decision's flat input the pure Blood mf8_glm5next_session export expects and
// hands the decision back. The stock glm5next cache.cpp (cache_dims, cache_bytes) + cache.hpp (CacheDims::n_pools)
// + session.cpp (the checkpoint / parked conversation state) consume it under BLOOD_MF8_GLM5NEXT_SESSION=1; a
// missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf8_glm5next_session.hpp"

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

std::atomic<uint64_t> g_mf8_calls{0};
thread_local basalt::core::mf8::Mf8Status g_mf8_status = basalt::core::mf8::Mf8Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf8Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf8Fn g_mf8 = nullptr;
bool g_mf8_tried = false;
bool mf8_load(std::string& err) {
    if (g_mf8 != nullptr) return true;
    if (g_mf8_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf8_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF8_GLM5NEXT_SESSION=1 but blood_m193.dll did not load"; return false; }
    g_mf8 = (Mf8Fn) GetProcAddress(h, "mf8_glm5next_session");
    if (g_mf8 == nullptr) { err = "blood_m193.dll is missing mf8_glm5next_session"; return false; }
    return true;
}
bool mf8_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf8::Mf8Status;
    if (!mf8_load(err)) { g_mf8_status = Mf8Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf8(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf8_status = Mf8Status::Exc; err = "Blood mf8 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf8_status = Mf8Status::Ok;
        g_mf8_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf8 typed unsupported";
        g_mf8_status = Mf8Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf8 plan failed";
    g_mf8_status = Mf8Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf8 {

bool blood_mf8_enabled() {
    const char* e = std::getenv("BLOOD_MF8_GLM5NEXT_SESSION");
    return e != nullptr && std::string(e) == "1";
}
Mf8Status last_status() { return g_mf8_status; }
uint64_t call_count() { return g_mf8_calls.load(std::memory_order_relaxed); }

CacheDimsElems blood_cache_dims_elems(int64_t n_kda, int64_t n_mla, int64_t n_idx, int64_t n_head, int64_t head_dim,
                                      int64_t conv, int64_t kv_lora, int64_t idx_dim, int64_t kpool, int64_t nextn) {
#ifdef _WIN32
    std::vector<uint8_t> in(88, 0), out(48, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) n_kda);
    wr_u64(in.data(), 16, (uint64_t) n_mla);
    wr_u64(in.data(), 24, (uint64_t) n_idx);
    wr_u64(in.data(), 32, (uint64_t) n_head);
    wr_u64(in.data(), 40, (uint64_t) head_dim);
    wr_u64(in.data(), 48, (uint64_t) conv);
    wr_u64(in.data(), 56, (uint64_t) kv_lora);
    wr_u64(in.data(), 64, (uint64_t) idx_dim);
    wr_u64(in.data(), 72, (uint64_t) kpool);
    wr_u64(in.data(), 80, (uint64_t) nextn);
    CacheDimsElems d;
    if (!mf8_run(in, out, err)) return d;
    d.kda_state_elems = rd_u64(out.data(), 0);
    d.kda_conv_elems = rd_u64(out.data(), 8);
    d.mla_latent_elems = rd_u64(out.data(), 16);
    d.draft_latent_elems = rd_u64(out.data(), 24);
    d.idx_pooled_elems = rd_u64(out.data(), 32);
    d.idx_pending_elems = rd_u64(out.data(), 40);
    return d;
#else
    (void) n_kda; (void) n_mla; (void) n_idx; (void) n_head; (void) head_dim; (void) conv; (void) kv_lora; (void) idx_dim; (void) kpool; (void) nextn; return {};
#endif
}

uint64_t blood_cache_bytes(uint64_t kda_state_elems, uint64_t kda_conv_elems, uint64_t idx_pending_elems,
                           uint64_t mla_latent_elems, uint64_t draft_latent_elems, uint64_t idx_pooled_elems,
                           uint64_t n_pools, uint64_t context, uint64_t n_seq) {
#ifdef _WIN32
    std::vector<uint8_t> in(80, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, kda_state_elems);
    wr_u64(in.data(), 16, kda_conv_elems);
    wr_u64(in.data(), 24, idx_pending_elems);
    wr_u64(in.data(), 32, mla_latent_elems);
    wr_u64(in.data(), 40, draft_latent_elems);
    wr_u64(in.data(), 48, idx_pooled_elems);
    wr_u64(in.data(), 56, n_pools);
    wr_u64(in.data(), 64, context);
    wr_u64(in.data(), 72, n_seq);
    if (!mf8_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) kda_state_elems; (void) kda_conv_elems; (void) idx_pending_elems; (void) mla_latent_elems; (void) draft_latent_elems; (void) idx_pooled_elems; (void) n_pools; (void) context; (void) n_seq; return 0;
#endif
}

uint64_t blood_n_pools(uint64_t context, uint64_t kpool) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, context);
    wr_u64(in.data(), 16, kpool);
    if (!mf8_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) context; (void) kpool; return 0;
#endif
}

uint64_t blood_state_restoration_bytes(uint64_t kda_state_elems, uint64_t kda_conv_elems, uint64_t idx_pending_elems,
                                       uint64_t n_seq) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, kda_state_elems);
    wr_u64(in.data(), 16, kda_conv_elems);
    wr_u64(in.data(), 24, idx_pending_elems);
    wr_u64(in.data(), 32, n_seq);
    if (!mf8_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) kda_state_elems; (void) kda_conv_elems; (void) idx_pending_elems; (void) n_seq; return 0;
#endif
}

}  // namespace basalt::core::mf8
