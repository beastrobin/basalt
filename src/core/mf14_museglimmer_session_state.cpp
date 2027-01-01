// src/core/mf14_museglimmer_session_state.cpp - the MF14 Muse Glimmer session state / continuation / cache lifecycle
// Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// mf14_museglimmer_session_state export expects and hands the decision back. The stock museglimmer session_state.cpp
// (running_bytes / running_state ring checkpoint / disk_identity_extra / cells_bytes / reusable_prefix / kv_fits_after)
// consumes it under BLOOD_MF14_MUSEGLIMMER_SESSION_STATE=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf14_museglimmer_session_state.hpp"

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

std::atomic<uint64_t> g_mf14_calls{0};
thread_local basalt::core::mf14::Mf14Status g_mf14_status = basalt::core::mf14::Mf14Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf14Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf14Fn g_mf14 = nullptr;
bool g_mf14_tried = false;
bool mf14_load(std::string& err) {
    if (g_mf14 != nullptr) return true;
    if (g_mf14_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf14_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF14_MUSEGLIMMER_SESSION_STATE=1 but blood_m193.dll did not load"; return false; }
    g_mf14 = (Mf14Fn) GetProcAddress(h, "mf14_museglimmer_session_state");
    if (g_mf14 == nullptr) { err = "blood_m193.dll is missing mf14_museglimmer_session_state"; return false; }
    return true;
}
bool mf14_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf14::Mf14Status;
    if (!mf14_load(err)) { g_mf14_status = Mf14Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf14(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf14_status = Mf14Status::Exc; err = "Blood mf14 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf14_status = Mf14Status::Ok;
        g_mf14_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf14 typed unsupported";
        g_mf14_status = Mf14Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf14 plan failed";
    g_mf14_status = Mf14Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf14 {

bool blood_mf14_enabled() {
    const char* e = std::getenv("BLOOD_MF14_MUSEGLIMMER_SESSION_STATE");
    return e != nullptr && std::string(e) == "1";
}
Mf14Status last_status() { return g_mf14_status; }
uint64_t call_count() { return g_mf14_calls.load(std::memory_order_relaxed); }

uint64_t blood_running_bytes(uint64_t window, uint64_t caches_cs, uint64_t n_cards) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, window);
    wr_u64(in.data(), 16, caches_cs);
    wr_u64(in.data(), 24, n_cards);
    if (!mf14_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) window; (void) caches_cs; (void) n_cards; return 0;
#endif
}

RingCheckpointCheck blood_running_state_ring_checkpoint(int64_t pos, int64_t window, int64_t cap, uint64_t cs,
                                                         int64_t hist_size, int64_t kChunk, bool save) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(48, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) window);
    wr_u64(in.data(), 24, (uint64_t) cap);
    wr_u64(in.data(), 32, cs);
    wr_u64(in.data(), 40, (uint64_t) hist_size);
    wr_u64(in.data(), 48, (uint64_t) kChunk);
    wr_u64(in.data(), 56, save ? 1 : 0);
    RingCheckpointCheck r{false, 0, 0, 0, 0, 0};
    if (!mf14_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    r.first = (int64_t) rd_u64(out.data(), 16);
    r.run = (int64_t) rd_u64(out.data(), 24);
    r.w_minus_run = (int64_t) rd_u64(out.data(), 32);
    r.regions_bytes = rd_u64(out.data(), 40);
    return r;
#else
    (void) pos; (void) window; (void) cap; (void) cs; (void) hist_size; (void) kChunk; (void) save;
    return {false, 0, 0, 0, 0, 0};
#endif
}

std::string blood_disk_identity_extra(uint64_t n_cards, uint64_t cut_begin_1, uint64_t cut_begin_2, uint64_t cut_begin_3) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, n_cards);
    wr_u64(in.data(), 16, cut_begin_1);
    wr_u64(in.data(), 24, cut_begin_2);
    wr_u64(in.data(), 32, cut_begin_3);
    if (!mf14_run(in, out, err)) return "rings cut";
    // out[0]=n_cards, out[8]=cut_begin(1), out[16]=cut_begin(2), out[24]=cut_begin(3).
    std::string s = "rings cut";
    uint64_t nc = rd_u64(out.data(), 0);
    for (uint64_t c = 1; c < nc && c < 4; ++c) {
        uint64_t cb = rd_u64(out.data(), c * 8);
        s += " " + std::to_string((long long) cb);
    }
    return s;
#else
    (void) n_cards; (void) cut_begin_1; (void) cut_begin_2; (void) cut_begin_3; return "rings cut";
#endif
}

uint64_t blood_cells_bytes(uint64_t positions, uint64_t cell_bytes, uint64_t n_layers, uint64_t n_swa) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, positions);
    wr_u64(in.data(), 16, cell_bytes);
    wr_u64(in.data(), 24, n_layers);
    wr_u64(in.data(), 32, n_swa);
    if (!mf14_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) positions; (void) cell_bytes; (void) n_layers; (void) n_swa; return 0;
#endif
}

int64_t blood_reusable_prefix(int64_t positions, int64_t context, int64_t restored_tokens, int64_t unchanged_tokens,
                              int64_t captured_tokens, uint64_t n_stages, bool has_kv, bool restored_image_match) {
#ifdef _WIN32
    std::vector<uint8_t> in(72, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, (uint64_t) context);
    wr_u64(in.data(), 24, (uint64_t) restored_tokens);
    wr_u64(in.data(), 32, (uint64_t) unchanged_tokens);
    wr_u64(in.data(), 40, (uint64_t) captured_tokens);
    wr_u64(in.data(), 48, n_stages);
    wr_u64(in.data(), 56, has_kv ? 1 : 0);
    wr_u64(in.data(), 64, restored_image_match ? 1 : 0);
    if (!mf14_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) positions; (void) context; (void) restored_tokens; (void) unchanged_tokens; (void) captured_tokens; (void) n_stages; (void) has_kv; (void) restored_image_match; return 0;
#endif
}

KvFitsAfterCheck blood_kv_fits_after(int64_t positions, int64_t context, int64_t backed, uint64_t growth,
                                     uint64_t pool_free, uint64_t pool_held) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, (uint64_t) context);
    wr_u64(in.data(), 24, (uint64_t) backed);
    wr_u64(in.data(), 32, growth);
    wr_u64(in.data(), 40, pool_free);
    wr_u64(in.data(), 48, pool_held);
    KvFitsAfterCheck r{0, 0, false};
    if (!mf14_run(in, out, err)) return r;
    r.want = (int64_t) rd_u64(out.data(), 0);
    r.need = rd_u64(out.data(), 8);
    r.fits = rd_u64(out.data(), 16) != 0;
    return r;
#else
    (void) positions; (void) context; (void) backed; (void) growth; (void) pool_free; (void) pool_held;
    return {0, 0, false};
#endif
}

}  // namespace basalt::core::mf14
