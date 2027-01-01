// src/core/mf36_mistral5_session_host_lifecycle.cpp - the MF36 Mistral5 session host lifecycle Blood ABI bridge. Loads
// blood_m193.dll once, packs each mode's flat input the pure Blood mf36_mistral5_session_host_lifecycle export expects and
// hands the decision back. The stock mistral5 session.cpp (q8_bytes, proj_width, lp_floats, cell_bytes, slot_bytes, lay_own,
// lay_batch_drafts) consumes it under BLOOD_MF36_MISTRAL5_SESSION_HOST_LIFECYCLE=1; a missing DLL or a Blood error falls
// back to stock (safe).
#include "basalt/core/mf36_mistral5_session_host_lifecycle.hpp"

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

std::atomic<uint64_t> g_mf36_calls{0};
thread_local basalt::core::mf36::Mf36Status g_mf36_status = basalt::core::mf36::Mf36Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf36Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf36Fn g_mf36 = nullptr;
bool g_mf36_tried = false;
bool mf36_load(std::string& err) {
    if (g_mf36 != nullptr) return true;
    if (g_mf36_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf36_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF36_MISTRAL5_SESSION_HOST_LIFECYCLE=1 but blood_m193.dll did not load"; return false; }
    g_mf36 = (Mf36Fn) GetProcAddress(h, "mf36_mistral5_session_host_lifecycle");
    if (g_mf36 == nullptr) { err = "blood_m193.dll is missing mf36_mistral5_session_host_lifecycle"; return false; }
    return true;
}
bool mf36_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf36::Mf36Status;
    if (!mf36_load(err)) { g_mf36_status = Mf36Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf36(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf36_status = Mf36Status::Exc; err = "Blood mf36 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf36_status = Mf36Status::Ok;
        g_mf36_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf36 typed unsupported";
        g_mf36_status = Mf36Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf36 plan failed";
    g_mf36_status = Mf36Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf36 {

bool blood_mf36_enabled() {
    const char* e = std::getenv("BLOOD_MF36_MISTRAL5_SESSION_HOST_LIFECYCLE");
    return e != nullptr && std::string(e) == "1";
}
Mf36Status last_status() { return g_mf36_status; }
uint64_t call_count() { return g_mf36_calls.load(std::memory_order_relaxed); }

uint64_t blood_q8_bytes(uint64_t rows, uint64_t K) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, rows);
    wr_u64(in.data(), 16, K);
    if (!mf36_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) rows; (void) K; return 0;
#endif
}

int64_t blood_proj_width(int64_t conv_cols, int64_t out_cols, int64_t n_head, int64_t head_dim, int64_t n_embd) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) conv_cols);
    wr_u64(in.data(), 16, (uint64_t) out_cols);
    wr_u64(in.data(), 24, (uint64_t) n_head);
    wr_u64(in.data(), 32, (uint64_t) head_dim);
    wr_u64(in.data(), 40, (uint64_t) n_embd);
    if (!mf36_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) conv_cols; (void) out_cols; (void) n_head; (void) head_dim; (void) n_embd; return 0;
#endif
}

uint64_t blood_lp_floats(uint64_t rows, uint64_t n_vocab) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, rows);
    wr_u64(in.data(), 16, n_vocab);
    if (!mf36_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) rows; (void) n_vocab; return 0;
#endif
}

uint64_t blood_cell_bytes(uint64_t sdsa_layers, uint64_t kv_row_bytes, uint64_t kIdxRowBytes, bool mtp,
                          uint64_t kv_row_bytes_bf16) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, sdsa_layers);
    wr_u64(in.data(), 16, kv_row_bytes);
    wr_u64(in.data(), 24, kIdxRowBytes);
    wr_u64(in.data(), 32, mtp ? 1 : 0);
    wr_u64(in.data(), 40, kv_row_bytes_bf16);
    if (!mf36_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) sdsa_layers; (void) kv_row_bytes; (void) kIdxRowBytes; (void) mtp; (void) kv_row_bytes_bf16; return 0;
#endif
}

uint64_t blood_slot_bytes(uint64_t fixed_bytes_val) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, fixed_bytes_val);
    if (!mf36_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) fixed_bytes_val; return 0;
#endif
}

uint64_t blood_lay_own_h_last(uint64_t rows, uint64_t n_embd) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, rows);
    wr_u64(in.data(), 16, n_embd);
    if (!mf36_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) rows; (void) n_embd; return 0;
#endif
}

uint64_t blood_lay_own_logits(uint64_t rows, uint64_t n_vocab) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, rows);
    wr_u64(in.data(), 16, n_vocab);
    if (!mf36_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) rows; (void) n_vocab; return 0;
#endif
}

}  // namespace basalt::core::mf36
