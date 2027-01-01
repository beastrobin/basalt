// src/core/mf33_glm5next_session_lifecycle.cpp - the MF33 GLM5Next session host lifecycle Blood ABI bridge. Loads
// blood_m193.dll once, packs each mode's flat input the pure Blood mf33_glm5next_session_lifecycle export expects and
// hands the decision back. The stock glm5next session.cpp (max_window, draft_begin, draft_end, running_state,
// running_restored, cells_bytes, can_copy_cells_from) consumes it under BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE=1; a
// missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf33_glm5next_session_lifecycle.hpp"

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

std::atomic<uint64_t> g_mf33_calls{0};
thread_local basalt::core::mf33::Mf33Status g_mf33_status = basalt::core::mf33::Mf33Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf33Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf33Fn g_mf33 = nullptr;
bool g_mf33_tried = false;
bool mf33_load(std::string& err) {
    if (g_mf33 != nullptr) return true;
    if (g_mf33_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf33_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE=1 but blood_m193.dll did not load"; return false; }
    g_mf33 = (Mf33Fn) GetProcAddress(h, "mf33_glm5next_session_lifecycle");
    if (g_mf33 == nullptr) { err = "blood_m193.dll is missing mf33_glm5next_session_lifecycle"; return false; }
    return true;
}
bool mf33_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf33::Mf33Status;
    if (!mf33_load(err)) { g_mf33_status = Mf33Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf33(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf33_status = Mf33Status::Exc; err = "Blood mf33 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf33_status = Mf33Status::Ok;
        g_mf33_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf33 typed unsupported";
        g_mf33_status = Mf33Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf33 plan failed";
    g_mf33_status = Mf33Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf33 {

bool blood_mf33_enabled() {
    const char* e = std::getenv("BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE");
    return e != nullptr && std::string(e) == "1";
}
Mf33Status last_status() { return g_mf33_status; }
uint64_t call_count() { return g_mf33_calls.load(std::memory_order_relaxed); }

uint64_t blood_max_window(bool wide_windows_asked, int64_t nextn, bool index_share_mtp) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, wide_windows_asked ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) nextn);
    wr_u64(in.data(), 24, index_share_mtp ? 1 : 0);
    if (!mf33_run(in, out, err)) return 1;
    return rd_u64(out.data(), 0);
#else
    (void) wide_windows_asked; (void) nextn; (void) index_share_mtp; return 1;
#endif
}

uint64_t blood_draft_begin_guard(uint64_t max_window, int64_t n) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, max_window);
    wr_u64(in.data(), 16, (uint64_t) n);
    if (!mf33_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) max_window; (void) n; return 0;
#endif
}

uint64_t blood_draft_end_n(bool draft_ready, int64_t max_n) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, draft_ready ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) max_n);
    if (!mf33_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) draft_ready; (void) max_n; return 0;
#endif
}

RunningStateValidateCheck blood_running_state_validate(int64_t pos, uint64_t context, bool save, uint64_t cells_valid) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, context);
    wr_u64(in.data(), 24, save ? 1 : 0);
    wr_u64(in.data(), 32, cells_valid);
    RunningStateValidateCheck r{true, 0};
    if (!mf33_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) pos; (void) context; (void) save; (void) cells_valid; return {true, 0};
#endif
}

RunningStateValidateCheck blood_running_restored_validate(int64_t pos, uint64_t cells_valid) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, cells_valid);
    RunningStateValidateCheck r{true, 0};
    if (!mf33_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) pos; (void) cells_valid; return {true, 0};
#endif
}

uint64_t blood_cells_bytes(uint64_t positions, uint64_t kv_lora, uint64_t kpool, uint64_t idx_dim, uint64_t n_mla,
                           uint64_t n_mla_draft) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, positions);
    wr_u64(in.data(), 16, kv_lora);
    wr_u64(in.data(), 24, kpool);
    wr_u64(in.data(), 32, idx_dim);
    wr_u64(in.data(), 40, n_mla);
    wr_u64(in.data(), 48, n_mla_draft);
    if (!mf33_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) positions; (void) kv_lora; (void) kpool; (void) idx_dim; (void) n_mla; (void) n_mla_draft; return 0;
#endif
}

uint64_t blood_can_copy_cells_validate(bool same_model, bool device_neq, bool positions_neg, bool positions_gt_context,
                                       bool positions_gt_src_valid, bool context_neq, bool n_seq_neq, bool shape_neq) {
#ifdef _WIN32
    std::vector<uint8_t> in(72, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, same_model ? 1 : 0);
    wr_u64(in.data(), 16, device_neq ? 1 : 0);
    wr_u64(in.data(), 24, positions_neg ? 1 : 0);
    wr_u64(in.data(), 32, positions_gt_context ? 1 : 0);
    wr_u64(in.data(), 40, positions_gt_src_valid ? 1 : 0);
    wr_u64(in.data(), 48, context_neq ? 1 : 0);
    wr_u64(in.data(), 56, n_seq_neq ? 1 : 0);
    wr_u64(in.data(), 64, shape_neq ? 1 : 0);
    if (!mf33_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) same_model; (void) device_neq; (void) positions_neg; (void) positions_gt_context;
    (void) positions_gt_src_valid; (void) context_neq; (void) n_seq_neq; (void) shape_neq; return 0;
#endif
}

}  // namespace basalt::core::mf33
