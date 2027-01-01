// src/core/astra_session_cells_host.cpp - the Astra P2 (M321) qwen4exp session_cells.cpp host planning Blood ABI bridge.
// Loads blood_m193.dll once, packs the flat input the pure Blood astra_session_cells_host export expects (mode 0
// cells_capture_bytes / mode 1 boolean planning / mode 2 copy_idle_end validation / mode 3 cells_source gate) and hands
// the decision back. The stock session_cells.cpp Session methods consume it under BLOOD_ASTRA_SESSION_CELLS=1; a missing
// DLL or a Blood error falls back to stock (safe).
#include "basalt/core/astra_session_cells_host.hpp"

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
int64_t rd_i64(const uint8_t* b, size_t off) { return (int64_t) rd_u64(b, off); }

std::atomic<uint64_t> g_ac_calls{0};
thread_local basalt::core::astra_cells::M321Status g_ac_status = basalt::core::astra_cells::M321Status::Ok;

#ifdef _WIN32
typedef uint64_t (*AcFn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
AcFn g_ac = nullptr;
bool g_ac_tried = false;
bool ac_load(std::string& err) {
    if (g_ac != nullptr) return true;
    if (g_ac_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_ac_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_ASTRA_SESSION_CELLS=1 but blood_m193.dll did not load"; return false; }
    g_ac = (AcFn) GetProcAddress(h, "astra_session_cells_host");
    if (g_ac == nullptr) { err = "blood_m193.dll is missing astra_session_cells_host"; return false; }
    return true;
}
bool ac_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::astra_cells::M321Status;
    if (!ac_load(err)) { g_ac_status = M321Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_ac(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_ac_status = M321Status::Exc; err = "Blood astra-cells dispatch threw"; return false;
    }
    if (rc == 0) {
        g_ac_status = M321Status::Ok;
        g_ac_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {
        if (err.empty()) err = "Blood astra-cells typed unsupported";
        g_ac_status = M321Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood astra-cells plan failed";
    g_ac_status = M321Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::astra_cells {

bool blood_m321_enabled() {
    const char* e = std::getenv("BLOOD_ASTRA_SESSION_CELLS");
    return e != nullptr && std::string(e) == "1";
}
M321Status last_status() { return g_ac_status; }
uint64_t call_count() { return g_ac_calls.load(std::memory_order_relaxed); }

CellsCapturePlan blood_cells_capture_plan(uint64_t base, int64_t n_qsa, bool reuse_short, bool any_capture_error,
                                          const std::vector<QsaCapture>& qsa) {
    CellsCapturePlan p;
#ifdef _WIN32
    std::vector<uint8_t> in(48 + (size_t) n_qsa * 16, 0), out(8, 0);
    wr_u64(in.data(), 0, 0);                       // mode 0
    wr_u64(in.data(), 8, base);
    wr_u64(in.data(), 16, (uint64_t) n_qsa);
    wr_u64(in.data(), 24, reuse_short ? 1 : 0);
    wr_u64(in.data(), 32, any_capture_error ? 1 : 0);
    wr_u64(in.data(), 40, 48);                     // qsa_data_offset
    for (int64_t i = 0; i < n_qsa; ++i) {
        wr_u64(in.data(), 48 + (size_t) i * 16, (uint64_t) qsa[i].peak);
        wr_u64(in.data(), 48 + (size_t) i * 16 + 8, (uint64_t) qsa[i].fresh);
    }
    std::string err;
    if (!ac_run(in, out, err)) { p.bytes = 0; return p; }   // failure -> the consumer falls back to stock
    p.bytes = rd_u64(out.data(), 0);
    return p;
#else
    (void) base; (void) n_qsa; (void) reuse_short; (void) any_capture_error; (void) qsa;
    p.bytes = 0; return p;
#endif
}

BoolPlan blood_bool_plan(int64_t batch, bool draft_cells, bool batch_spec, bool same_engine, bool diff_slot,
                         bool can_copy_store, bool multi_gpu, bool tp_active, bool stages_empty, bool df_on,
                         bool dm_on, bool peer_valid, bool xpeers_empty, bool mtp_on, bool kv_int8,
                         int64_t short_read, int64_t n_stages) {
    BoolPlan bp;
#ifdef _WIN32
    std::vector<uint8_t> in(144, 0), out(32, 0);
    wr_u64(in.data(), 0, 1);                        // mode 1
    wr_u64(in.data(), 8, (uint64_t) batch);
    wr_u64(in.data(), 16, draft_cells ? 1 : 0);
    wr_u64(in.data(), 24, batch_spec ? 1 : 0);
    wr_u64(in.data(), 32, same_engine ? 1 : 0);
    wr_u64(in.data(), 40, diff_slot ? 1 : 0);
    wr_u64(in.data(), 48, can_copy_store ? 1 : 0);
    wr_u64(in.data(), 56, multi_gpu ? 1 : 0);
    wr_u64(in.data(), 64, tp_active ? 1 : 0);
    wr_u64(in.data(), 72, stages_empty ? 1 : 0);
    wr_u64(in.data(), 80, df_on ? 1 : 0);
    wr_u64(in.data(), 88, dm_on ? 1 : 0);
    wr_u64(in.data(), 96, peer_valid ? 1 : 0);
    wr_u64(in.data(), 104, xpeers_empty ? 1 : 0);
    wr_u64(in.data(), 112, mtp_on ? 1 : 0);
    wr_u64(in.data(), 120, kv_int8 ? 1 : 0);
    wr_u64(in.data(), 128, (uint64_t) short_read);
    wr_u64(in.data(), 136, (uint64_t) n_stages);
    std::string err;
    if (!ac_run(in, out, err)) return bp;           // failure -> the consumer falls back to stock
    bp.copies_cells = rd_u64(out.data(), 0) != 0;
    bp.can_copy_from = rd_u64(out.data(), 8) != 0;
    bp.idle_copy_limit = rd_i64(out.data(), 16);
    bp.streams_cells = rd_u64(out.data(), 24) != 0;
    return bp;
#else
    (void) batch; (void) draft_cells; (void) batch_spec; (void) same_engine; (void) diff_slot; (void) can_copy_store;
    (void) multi_gpu; (void) tp_active; (void) stages_empty; (void) df_on; (void) dm_on; (void) peer_valid;
    (void) xpeers_empty; (void) mtp_on; (void) kv_int8; (void) short_read; (void) n_stages;
    return bp;
#endif
}

CopyIdleValidate blood_copy_idle_validate(bool idle_limit_le0, bool can_copy, int64_t head_src, int64_t head_dst,
                                          int64_t n_reg_src, int64_t n_reg_dst, const std::vector<RegionLayout>& regions) {
    CopyIdleValidate v;
#ifdef _WIN32
    std::vector<uint8_t> in(64 + (size_t) n_reg_src * 32, 0), out(24, 0);
    wr_u64(in.data(), 0, 2);                        // mode 2
    wr_u64(in.data(), 8, idle_limit_le0 ? 1 : 0);
    wr_u64(in.data(), 16, can_copy ? 1 : 0);
    wr_u64(in.data(), 24, (uint64_t) head_src);
    wr_u64(in.data(), 32, (uint64_t) head_dst);
    wr_u64(in.data(), 40, (uint64_t) n_reg_src);
    wr_u64(in.data(), 48, (uint64_t) n_reg_dst);
    wr_u64(in.data(), 56, 64);                      // region_data_offset
    for (int64_t i = 0; i < n_reg_src; ++i) {
        wr_u64(in.data(), 64 + (size_t) i * 32, (uint64_t) regions[i].bytes_src);
        wr_u64(in.data(), 64 + (size_t) i * 32 + 8, (uint64_t) regions[i].bytes_dst);
        wr_u64(in.data(), 64 + (size_t) i * 32 + 16, regions[i].dev_src ? 1 : 0);
        wr_u64(in.data(), 64 + (size_t) i * 32 + 24, regions[i].dev_dst ? 1 : 0);
    }
    std::string err;
    if (!ac_run(in, out, err)) { v.validation_code = 0; v.gate_error = false; v.sync_on_copy_failure = false; return v; }
    v.validation_code = (int) rd_u64(out.data(), 0);
    v.gate_error = rd_u64(out.data(), 8) != 0;
    v.sync_on_copy_failure = rd_u64(out.data(), 16) != 0;
    return v;
#else
    (void) idle_limit_le0; (void) can_copy; (void) head_src; (void) head_dst; (void) n_reg_src; (void) n_reg_dst; (void) regions;
    return v;
#endif
}

CellsSourceGate blood_cells_source_gate(bool streams_cells) {
    CellsSourceGate g;
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(16, 0);
    wr_u64(in.data(), 0, 3);                        // mode 3
    wr_u64(in.data(), 8, streams_cells ? 1 : 0);
    std::string err;
    if (!ac_run(in, out, err)) return g;
    g.cells_source_not_implemented = rd_u64(out.data(), 0) != 0;
    g.restore_cells_read_not_implemented = rd_u64(out.data(), 8) != 0;
    return g;
#else
    (void) streams_cells; return g;
#endif
}

}  // namespace basalt::core::astra_cells