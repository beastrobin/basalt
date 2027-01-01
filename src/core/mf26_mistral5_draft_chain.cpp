// src/core/mf26_mistral5_draft_chain.cpp - the MF26 Mistral5 session_mtp.cpp draft chain host sequencing Blood ABI
// bridge. Loads blood_m193.dll once, packs each mode's flat input the pure Blood mf26_mistral5_draft_chain export
// expects and hands the decision back. The stock session_mtp.cpp draft_batch fallback route, draft_most_keys,
// draft_io_fill, draft_rows_grid, draft_ready clamp, draft_begin keys + graph key, draft_end read consume it under
// BLOOD_MF26_MISTRAL5_DRAFT_CHAIN=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf26_mistral5_draft_chain.hpp"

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

std::atomic<uint64_t> g_mf26_calls{0};
thread_local basalt::core::mf26::Mf26Status g_mf26_status = basalt::core::mf26::Mf26Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf26Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf26Fn g_mf26 = nullptr;
bool g_mf26_tried = false;
bool mf26_load(std::string& err) {
    if (g_mf26 != nullptr) return true;
    if (g_mf26_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf26_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF26_MISTRAL5_DRAFT_CHAIN=1 but blood_m193.dll did not load"; return false; }
    g_mf26 = (Mf26Fn) GetProcAddress(h, "mf26_mistral5_draft_chain");
    if (g_mf26 == nullptr) { err = "blood_m193.dll is missing mf26_mistral5_draft_chain"; return false; }
    return true;
}
bool mf26_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf26::Mf26Status;
    if (!mf26_load(err)) { g_mf26_status = Mf26Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf26(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf26_status = Mf26Status::Exc; err = "Blood mf26 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf26_status = Mf26Status::Ok;
        g_mf26_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf26 typed unsupported";
        g_mf26_status = Mf26Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf26 plan failed";
    g_mf26_status = Mf26Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf26 {

bool blood_mf26_enabled() {
    const char* e = std::getenv("BLOOD_MF26_MISTRAL5_DRAFT_CHAIN");
    return e != nullptr && std::string(e) == "1";
}
Mf26Status last_status() { return g_mf26_status; }
uint64_t call_count() { return g_mf26_calls.load(std::memory_order_relaxed); }

DraftBatchRouteCheck blood_draft_batch_route(int64_t count, bool has_mtp, int64_t batch_rows) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) count);
    wr_u64(in.data(), 16, has_mtp ? 1 : 0);
    wr_u64(in.data(), 24, (uint64_t) batch_rows);
    DraftBatchRouteCheck r{false, 0};
    if (!mf26_run(in, out, err)) return r;
    r.use_batch = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) count; (void) has_mtp; (void) batch_rows; return {false, 0};
#endif
}

DraftMostKeysCheck blood_draft_most_keys(uint64_t most, int64_t pos) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, most);
    wr_u64(in.data(), 16, (uint64_t) pos);
    DraftMostKeysCheck r{0, 0};
    if (!mf26_run(in, out, err)) return r;
    r.keys_at = rd_u64(out.data(), 0);
    r.most_keys = rd_u64(out.data(), 8);
    return r;
#else
    (void) most; (void) pos; return {0, 0};
#endif
}

DraftIoFillCheck blood_draft_io_fill(int64_t pos, uint64_t j, uint64_t k_max_drafts, uint64_t anchor) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, j);
    wr_u64(in.data(), 24, k_max_drafts);
    wr_u64(in.data(), 32, anchor);
    DraftIoFillCheck r{0, 0};
    if (!mf26_run(in, out, err)) return r;
    r.is_anchor_slot = rd_u64(out.data(), 0);
    r.io_value = rd_u64(out.data(), 8);
    return r;
#else
    (void) pos; (void) j; (void) k_max_drafts; (void) anchor; return {0, 0};
#endif
}

DraftRowsGridCheck blood_draft_rows_grid(uint64_t j, uint64_t k_max_drafts, uint64_t S, uint64_t k_logprob_stride,
                                         bool single_slot) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, j);
    wr_u64(in.data(), 16, k_max_drafts);
    wr_u64(in.data(), 24, S);
    wr_u64(in.data(), 32, k_logprob_stride);
    wr_u64(in.data(), 40, single_slot ? 1 : 0);
    DraftRowsGridCheck r{0, 0, 0};
    if (!mf26_run(in, out, err)) return r;
    r.tok_off = rd_u64(out.data(), 0);
    r.pick_off = rd_u64(out.data(), 8);
    r.lp_off = rd_u64(out.data(), 16);
    return r;
#else
    (void) j; (void) k_max_drafts; (void) S; (void) k_logprob_stride; (void) single_slot; return {0, 0, 0};
#endif
}

DraftReadyClampCheck blood_draft_ready_clamp(int64_t n, int64_t drafts, int64_t k_max_drafts, int64_t pos,
                                             int64_t context, bool ensured_ok, bool stale, bool settle_ok,
                                             int64_t mtp_next) {
#ifdef _WIN32
    std::vector<uint8_t> in(80, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) n);
    wr_u64(in.data(), 16, (uint64_t) drafts);
    wr_u64(in.data(), 24, (uint64_t) k_max_drafts);
    wr_u64(in.data(), 32, (uint64_t) pos);
    wr_u64(in.data(), 40, (uint64_t) context);
    wr_u64(in.data(), 48, ensured_ok ? 1 : 0);
    wr_u64(in.data(), 56, stale ? 1 : 0);
    wr_u64(in.data(), 64, settle_ok ? 1 : 0);
    wr_u64(in.data(), 72, (uint64_t) mtp_next);
    DraftReadyClampCheck r{0, 0};
    if (!mf26_run(in, out, err)) return r;
    r.n_out = rd_u64(out.data(), 0);
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n; (void) drafts; (void) k_max_drafts; (void) pos; (void) context; (void) ensured_ok; (void) stale;
    (void) settle_ok; (void) mtp_next; return {0, 0};
#endif
}

DraftBeginKeysCheck blood_draft_begin_keys(uint64_t keys, uint64_t n, bool ram, bool off_card, int64_t pos) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, keys);
    wr_u64(in.data(), 16, n);
    wr_u64(in.data(), 24, ram ? 1 : 0);
    wr_u64(in.data(), 32, off_card ? 1 : 0);
    wr_u64(in.data(), 40, (uint64_t) pos);
    DraftBeginKeysCheck r{0, 0};
    if (!mf26_run(in, out, err)) return r;
    r.keys_at = rd_u64(out.data(), 0);
    r.graph_key = rd_u64(out.data(), 8);
    return r;
#else
    (void) keys; (void) n; (void) ram; (void) off_card; (void) pos; return {0, 0};
#endif
}

DraftEndReadCheck blood_draft_end_read(int64_t pending, int64_t max_n, uint64_t k_max_drafts,
                                       uint64_t k_logprob_stride, bool has_draft_map, uint64_t i) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, (uint64_t) pending);
    wr_u64(in.data(), 16, (uint64_t) max_n);
    wr_u64(in.data(), 24, k_max_drafts);
    wr_u64(in.data(), 32, k_logprob_stride);
    wr_u64(in.data(), 40, has_draft_map ? 1 : 0);
    wr_u64(in.data(), 48, i);
    DraftEndReadCheck r{0, 0, 0};
    if (!mf26_run(in, out, err)) return r;
    r.n_out = rd_u64(out.data(), 0);
    r.ids_off = rd_u64(out.data(), 8);
    r.conf_form = rd_u64(out.data(), 16);
    return r;
#else
    (void) pending; (void) max_n; (void) k_max_drafts; (void) k_logprob_stride; (void) has_draft_map; (void) i;
    return {0, 0, 0};
#endif
}

}  // namespace basalt::core::mf26
