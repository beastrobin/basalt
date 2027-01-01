// src/core/astra_slot_window_host.cpp - the Astra P1 (M320) qwen4exp batch.cpp window assembly + result adjudication
// Blood ABI bridge. Loads blood_m193.dll once, packs the flat input the pure Blood astra_slot_window_host export
// expects (mode 0 window assembly / mode 1 S0-S1 adjudication) and hands the decision back. The stock batch.cpp
// Engine::slot_windows / slot_windows_s0 / slot_windows_s1 consume it under BLOOD_ASTRA_SLOT_WINDOW=1; a missing DLL
// or a Blood error falls back to stock (safe).
#include "basalt/core/astra_slot_window_host.hpp"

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
void wr_i32(uint8_t* b, size_t off, int32_t v) { int32_t t = v; memcpy(b + off, &t, 4); }
int32_t rd_i32(const uint8_t* b, size_t off) { int32_t v = 0; memcpy(&v, b + off, 4); return v; }

std::atomic<uint64_t> g_astra_calls{0};
thread_local basalt::core::astra::M320Status g_astra_status = basalt::core::astra::M320Status::Ok;

#ifdef _WIN32
typedef uint64_t (*AstraFn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
AstraFn g_astra = nullptr;
bool g_astra_tried = false;
bool astra_load(std::string& err) {
    if (g_astra != nullptr) return true;
    if (g_astra_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_astra_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_ASTRA_SLOT_WINDOW=1 but blood_m193.dll did not load"; return false; }
    g_astra = (AstraFn) GetProcAddress(h, "astra_slot_window_host");
    if (g_astra == nullptr) { err = "blood_m193.dll is missing astra_slot_window_host"; return false; }
    return true;
}
bool astra_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::astra::M320Status;
    if (!astra_load(err)) { g_astra_status = M320Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_astra(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_astra_status = M320Status::Exc; err = "Blood astra dispatch threw"; return false;
    }
    if (rc == 0) {
        g_astra_status = M320Status::Ok;
        g_astra_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {
        if (err.empty()) err = "Blood astra typed unsupported";
        g_astra_status = M320Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood astra plan failed";
    g_astra_status = M320Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::astra {

bool blood_m320_enabled() {
    const char* e = std::getenv("BLOOD_ASTRA_SLOT_WINDOW");
    return e != nullptr && std::string(e) == "1";
}
M320Status last_status() { return g_astra_status; }
uint64_t call_count() { return g_astra_calls.load(std::memory_order_relaxed); }

WindowAssembly blood_window_assemble(int n, int mr, bool df_on, bool pipe_batch_on, bool draw_scale_positive,
                                     bool piped, bool experts, int64_t chain, int64_t top_k,
                                     const std::vector<ReqInput>& reqs, const std::vector<SlotInput>& slots) {
    WindowAssembly wa;
#ifdef _WIN32
    if (n < 1) return wa;   // code 0, empty (the stock validates n itself too)
    // R + pen_h (the out layout depends on them).
    int64_t R = 0, pen_h = 0;
    for (auto& r : reqs) { R += r.n_tokens; if (r.has_history && r.history_len > pen_h) pen_h = r.history_len; }
    // pack the header (104 bytes) + row data + slot data + adapter data. Compute the full input size first
    // (the header + every row's 64-byte prefix + tokens + history + every slot's 56-byte prefix + dr_ + the adapters),
    // then resize once - writing past a 104-byte vector is a heap overflow.
    size_t in_sz = 104;
    for (auto& r : reqs) in_sz += 64 + (size_t) r.n_tokens * 4 + (r.has_history ? (size_t) r.n_tokens * (size_t) r.history_len * 4 : 0);
    for (auto& s : slots) in_sz += 56 + (size_t) s.n_dr * 4;
    in_sz += (size_t) n * 8;
    std::vector<uint8_t> in(in_sz, 0);
    wr_u64(in.data(), 0, 0);                       // mode 0
    wr_u64(in.data(), 8, (uint64_t) n);
    wr_u64(in.data(), 16, (uint64_t) mr);
    wr_u64(in.data(), 24, df_on ? 1 : 0);
    wr_u64(in.data(), 32, pipe_batch_on ? 1 : 0);
    wr_u64(in.data(), 40, draw_scale_positive ? 1 : 0);
    size_t row_off = 104;
    wr_u64(in.data(), 48, row_off);
    // row data.
    for (int i = 0; i < n; ++i) {
        const ReqInput& r = reqs[i];
        size_t o = row_off;
        wr_u64(in.data(), o, (uint64_t) r.n_tokens); o += 8;
        wr_u64(in.data(), o, (uint64_t) r.pos); o += 8;
        wr_u64(in.data(), o, r.drawn_drafts ? 1 : 0); o += 8;
        wr_u64(in.data(), o, (uint64_t) r.history_len); o += 8;
        wr_u64(in.data(), o, r.has_history ? 1 : 0); o += 8;
        wr_u64(in.data(), o, r.sp_draw_drafts ? 1 : 0); o += 8;
        wr_u64(in.data(), o, r.sp_greedy ? 1 : 0); o += 8;
        wr_u64(in.data(), o, r.sp_temperature_positive ? 1 : 0); o += 8;
        for (int64_t j = 0; j < r.n_tokens; ++j) { wr_i32(in.data(), o, r.tokens[j]); o += 4; }
        if (r.has_history) { for (int64_t j = 0; j < r.n_tokens * r.history_len; ++j) { wr_i32(in.data(), o, r.history[j]); o += 4; } }
        row_off = o;
    }
    size_t slot_off = row_off;
    wr_u64(in.data(), 56, slot_off);
    for (int i = 0; i < n; ++i) {
        const SlotInput& s = slots[i];
        size_t o = slot_off;
        wr_u64(in.data(), o, (uint64_t) s.b); o += 8;
        wr_u64(in.data(), o, s.drawn_valid ? 1 : 0); o += 8;
        wr_u64(in.data(), o, (uint64_t) s.drawn_pos); o += 8;
        wr_u64(in.data(), o, (uint64_t) s.drawn_anchor); o += 8;
        wr_u64(in.data(), o, (uint64_t) s.drawn_n); o += 8;
        wr_u64(in.data(), o, (uint64_t) s.drawn_bank); o += 8;
        wr_u64(in.data(), o, (uint64_t) s.n_dr); o += 8;
        for (int64_t j = 0; j < s.n_dr; ++j) { wr_i32(in.data(), o, s.dr[j]); o += 4; }
        slot_off = o;
    }
    size_t adapter_off = slot_off;
    wr_u64(in.data(), 64, adapter_off);
    for (int i = 0; i < n; ++i) { wr_u64(in.data(), adapter_off + (size_t) i * 8, (uint64_t) slots[i].adapter_of); }
    wr_u64(in.data(), 72, piped ? 1 : 0);
    wr_u64(in.data(), 80, experts ? 1 : 0);
    wr_u64(in.data(), 88, (uint64_t) chain);
    wr_u64(in.data(), 96, (uint64_t) top_k);
    // out layout: header 48 + slots 4n + lens 4n + pos 8n + tok 4R + n_drawn 4n + penalty 4*R*pen_h + row_adapter 4R.
    size_t out_sz = 48 + (size_t) n * 4 + (size_t) n * 4 + (size_t) n * 8 + (size_t) R * 4 + (size_t) n * 4
                  + (size_t) R * (size_t) pen_h * 4 + ((piped && experts && slots[0].adapter_of >= 0) ? (size_t) R * 4 : 0) + 64;
    std::vector<uint8_t> out(out_sz, 0);
    std::string err;
    if (!astra_run(in, out, err)) { wa.code = -1; return wa; }   // DllFail/BloodErr/Unsupported -> the consumer falls back to stock
    wa.code = (int) rd_u64(out.data(), 0);
    wa.R = (int64_t) rd_u64(out.data(), 8);
    wa.pen_h = (int64_t) rd_u64(out.data(), 16);
    wa.draft_top_k = (int64_t) rd_u64(out.data(), 24);
    wa.reuse_count = (int64_t) rd_u64(out.data(), 32);
    wa.row_adapter_active = rd_u64(out.data(), 40) != 0;
    if (wa.code != 0) return wa;   // Blood validated-and-rejected (code 1/2): only the header, the data sections empty (as stock)
    size_t d = 48;
    wa.slots.resize(n); for (int i = 0; i < n; ++i) { wa.slots[i] = rd_i32(out.data(), d); d += 4; }
    wa.lens.resize(n);  for (int i = 0; i < n; ++i) { wa.lens[i] = rd_i32(out.data(), d); d += 4; }
    wa.pos.resize(n);   for (int i = 0; i < n; ++i) { wa.pos[i] = (int64_t) rd_u64(out.data(), d); d += 8; }
    wa.tok.resize(R);   for (int64_t j = 0; j < R; ++j) { wa.tok[j] = rd_i32(out.data(), d); d += 4; }
    wa.n_drawn.resize(n); for (int i = 0; i < n; ++i) { wa.n_drawn[i] = rd_i32(out.data(), d); d += 4; }
    if (wa.pen_h > 0) { wa.penalty.resize((size_t) wa.R * (size_t) wa.pen_h); for (size_t j = 0; j < wa.penalty.size(); ++j) { wa.penalty[j] = rd_i32(out.data(), d); d += 4; } }
    if (wa.row_adapter_active) { wa.row_adapter.resize(wa.R); for (int64_t j = 0; j < wa.R; ++j) { wa.row_adapter[j] = rd_i32(out.data(), d); d += 4; } }
    return wa;
#else
    (void) n; (void) mr; (void) df_on; (void) pipe_batch_on; (void) draw_scale_positive; (void) piped; (void) experts;
    (void) chain; (void) top_k; (void) reqs; (void) slots;
    wa.code = -1; return wa;
#endif
}

Adjudication blood_adjudicate(bool s0_ok, bool s1_ok, bool piped, bool zdb0, bool zdb1, bool drive_failed,
                              bool drive_fail_present, bool loan_return_active) {
    Adjudication a;
#ifdef _WIN32
    std::vector<uint8_t> in(72, 0), out(32, 0);
    wr_u64(in.data(), 0, 1);                        // mode 1
    wr_u64(in.data(), 8, s0_ok ? 1 : 0);
    wr_u64(in.data(), 16, s1_ok ? 1 : 0);
    wr_u64(in.data(), 24, piped ? 1 : 0);
    wr_u64(in.data(), 32, zdb0 ? 1 : 0);
    wr_u64(in.data(), 40, zdb1 ? 1 : 0);
    wr_u64(in.data(), 48, drive_failed ? 1 : 0);
    wr_u64(in.data(), 56, drive_fail_present ? 1 : 0);
    wr_u64(in.data(), 64, loan_return_active ? 1 : 0);
    std::string err;
    if (!astra_run(in, out, err)) { a.final_ok = false; a.fail_code = 0; a.fold_revoke = false; a.windows_increment = false; return a; }
    a.final_ok = rd_u64(out.data(), 0) != 0;
    a.fail_code = (int) rd_u64(out.data(), 8);
    a.fold_revoke = rd_u64(out.data(), 16) != 0;
    a.windows_increment = rd_u64(out.data(), 24) != 0;
    return a;
#else
    (void) s0_ok; (void) s1_ok; (void) piped; (void) zdb0; (void) zdb1; (void) drive_failed;
    (void) drive_fail_present; (void) loan_return_active;
    a.final_ok = false; return a;
#endif
}

}  // namespace basalt::core::astra