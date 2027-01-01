// src/core/m248_blood_kv_admission.cpp - the M248 request KV admission Blood ABI bridge. Loads
// blood_m193.dll once, packs each admission decision's flat input the pure Blood m248_kv_admission
// export expects and hands the decision back. The stock serve admission sites (kv.cpp's shrink
// floor, prompt_read.cpp's cold-read preempt + shortfall, slots.cpp's growth floor now/after)
// consume it under BLOOD_M248_KV_ADMISSION=1.
//
// M297 (Root's audit): the infra-failure fallback is the EXACT stock decision, not a bare default.
// A missing DLL / a Blood error / a truncated output / a throwing dispatch used to return the bare
// stock base floor / the default deny / zero - which silently differs from stock whenever stock's
// real condition fires (peers>0 && new_cells>=read_cells upgrades the floor to max(floor,
// split_floor); the below-floor / cache-halved / narrower-chunk conditions can make preempt true;
// the add-over-room / full-mapped gap makes the shortfall non-zero). The typed M248Status lets the
// consumer (the serve/admission.hpp helpers) gate on Ok and recompute stock exactly; the bridge's
// own per-function fallback ALSO recomputes stock exactly for any direct caller. The counter is
// success-only (a failed dispatch is not counted), and m248_run carries the M284 pattern:
// expect_out truncation + try/catch.
#include "basalt/core/m248_blood_kv_admission.hpp"

#include <algorithm>
#include <atomic>
#include <array>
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

std::atomic<uint64_t> g_m248_calls{0};
// M323: per-call-site diagnostics (which admission dispatch ran + why the stock guards skipped).
std::atomic<uint64_t> g_m248_floor{0}, g_m248_preempt{0}, g_m248_shortfall{0};
std::atomic<uint64_t> g_m248_skip_not_seg{0}, g_m248_skip_floor0{0}, g_m248_skip_noroom{0};
// M323: the report astra-m248-final §2 distinction - scheduler entries (the 3 sites) vs wrapper reached
// vs enabled vs mode dispatch vs the typed status breakdown (read on the dispatch thread) vs the
// success-only count.
std::atomic<uint64_t> g_m248_kvs_ent{0}, g_m248_pre_ent{0}, g_m248_kfa_ent{0};
std::atomic<uint64_t> g_m248_w_floor{0}, g_m248_w_preempt{0}, g_m248_w_short{0}, g_m248_enabled{0};
std::atomic<uint64_t> g_m248_m0{0}, g_m248_m1{0}, g_m248_m2{0};
std::atomic<uint64_t> g_m248_st_ok{0}, g_m248_st_dll{0}, g_m248_st_berr{0}, g_m248_st_trunc{0};
std::atomic<uint64_t> g_m248_st_exc{0}, g_m248_st_unsup{0}, g_m248_st_trap{0}, g_m248_st_thread{0};
std::atomic<uint64_t> g_m248_skip_noentry{0};
thread_local basalt::core::m248::M248Status g_m248_status = basalt::core::m248::M248Status::Ok;

#ifdef _WIN32
using M248Fn = uint64_t (*)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
struct M248Api {
    M248Fn run{};
    int32_t (*enter)(){};
    void (*leave)(){};
    int32_t (*trap)(){};
};
// A separate atomic test override avoids racing/resetting a production function pointer or unloading
// a DLL in use. The actual DLL is resolved once with thread-safe local static initialization.
std::atomic<bool> g_m248_force_missing{false};
const M248Api& m248_load() noexcept {
    static const M248Api api = []() noexcept -> M248Api {
        HMODULE h = LoadLibraryExW(L"blood_m193.dll", nullptr,
                                  LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!h) return {};
        M248Api a{reinterpret_cast<M248Fn>(GetProcAddress(h, "m248_kv_admission")),
                  reinterpret_cast<int32_t(*)()>(GetProcAddress(h, "blood_thread_enter")),
                  reinterpret_cast<void(*)()>(GetProcAddress(h, "blood_thread_leave")),
                  reinterpret_cast<int32_t(*)()>(GetProcAddress(h, "blood_last_trap_code"))};
        if (!a.run || !a.enter || !a.leave || !a.trap) { FreeLibrary(h); return {}; }
        return a;
    }();
    return api;
}
bool m248_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out) {
    using basalt::core::m248::M248Status;
    if (g_m248_force_missing.load(std::memory_order_relaxed)) {
        g_m248_status = M248Status::DllFail; err = "m248: forced unavailable"; return false;
    }
    const auto& api = m248_load();
    if (!api.run) {
        g_m248_status = M248Status::DllFail; err = "m248: Blood DLL or ABI unavailable"; return false;
    }
    if (expect_out != 0 && out.size() < expect_out) {
        g_m248_status = M248Status::Truncated;
        err = "m248: output buffer truncated";
        return false;
    }
    if (api.enter() != 0) {
        g_m248_status = M248Status::ThreadFail; err = "m248: Blood thread enter failed"; return false;
    }
    struct ThreadExit {
        const M248Api& api;
        ~ThreadExit() { api.leave(); }
    } thread_exit{api};

    std::array<uint8_t, 512> errbuf{};
    const uint8_t empty{};
    uint8_t writable_empty{};
    uint64_t rc = 1;
    try {
        rc = api.run(in.empty() ? &empty : in.data(), in.size(),
                     out.empty() ? &writable_empty : out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_m248_status = M248Status::Exc; err = "Blood m248 dispatch threw"; return false;
    }
    // The Blood embedding ABI returns a zero sentinel on a refused/trapped call. Check the
    // thread-local trap record BEFORE leaving; a sentinel is never a successful decision.
    if (api.trap() != 0) {
        g_m248_status = M248Status::Trap; err = "m248: Blood runtime trap"; return false;
    }
    if (rc == 0) {
        g_m248_status = M248Status::Ok;
        g_m248_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    const auto nul = std::find(errbuf.begin(), errbuf.end(), uint8_t{0});
    err.assign(reinterpret_cast<const char*>(errbuf.data()), static_cast<size_t>(nul - errbuf.begin()));
    if (rc == 2) {
        if (err.empty()) err = "Blood m248 typed unsupported";
        g_m248_status = M248Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood m248 admission failed";
    g_m248_status = M248Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::m248 {

bool blood_kv_admission_enabled() {
    const char* e = std::getenv("BLOOD_M248_KV_ADMISSION");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m248_calls.load(std::memory_order_relaxed); }
M248Status last_status() { return g_m248_status; }

// M323: the per-call-site diagnostics. floor/preempt/shortfall count the Blood dispatches that ran
// (each Ok call); the skip_* count the stock guard that short-circuited a site before any Blood call.
M248Diag m248_diag() {
    M248Diag d;
    d.kv_fit_side_entries = g_m248_kvs_ent.load(std::memory_order_relaxed);
    d.preempt_room_entries = g_m248_pre_ent.load(std::memory_order_relaxed);
    d.kv_fits_after_entries = g_m248_kfa_ent.load(std::memory_order_relaxed);
    d.wrapper_floor = g_m248_w_floor.load(std::memory_order_relaxed);
    d.wrapper_preempt = g_m248_w_preempt.load(std::memory_order_relaxed);
    d.wrapper_shortfall = g_m248_w_short.load(std::memory_order_relaxed);
    d.enabled_true = g_m248_enabled.load(std::memory_order_relaxed);
    d.mode0_dispatch = g_m248_m0.load(std::memory_order_relaxed);
    d.mode1_dispatch = g_m248_m1.load(std::memory_order_relaxed);
    d.mode2_dispatch = g_m248_m2.load(std::memory_order_relaxed);
    d.st_ok = g_m248_st_ok.load(std::memory_order_relaxed);
    d.st_dllfail = g_m248_st_dll.load(std::memory_order_relaxed);
    d.st_blooderr = g_m248_st_berr.load(std::memory_order_relaxed);
    d.st_truncated = g_m248_st_trunc.load(std::memory_order_relaxed);
    d.st_exc = g_m248_st_exc.load(std::memory_order_relaxed);
    d.st_unsupported = g_m248_st_unsup.load(std::memory_order_relaxed);
    d.st_trap = g_m248_st_trap.load(std::memory_order_relaxed);
    d.st_threadfail = g_m248_st_thread.load(std::memory_order_relaxed);
    d.floor_calls = g_m248_floor.load(std::memory_order_relaxed);
    d.preempt_calls = g_m248_preempt.load(std::memory_order_relaxed);
    d.shortfall_calls = g_m248_shortfall.load(std::memory_order_relaxed);
    d.skip_not_segmented = g_m248_skip_not_seg.load(std::memory_order_relaxed);
    d.skip_kv_floor0 = g_m248_skip_floor0.load(std::memory_order_relaxed);
    d.skip_no_room_pressure = g_m248_skip_noroom.load(std::memory_order_relaxed);
    d.skip_no_entry = g_m248_skip_noentry.load(std::memory_order_relaxed);
    return d;
}
void m248_note_floor() { g_m248_floor.fetch_add(1, std::memory_order_relaxed); }
void m248_note_preempt() { g_m248_preempt.fetch_add(1, std::memory_order_relaxed); }
void m248_note_shortfall() { g_m248_shortfall.fetch_add(1, std::memory_order_relaxed); }
void m248_note_skip_not_segmented() { g_m248_skip_not_seg.fetch_add(1, std::memory_order_relaxed); }
void m248_note_skip_kv_floor0() { g_m248_skip_floor0.fetch_add(1, std::memory_order_relaxed); }
void m248_note_skip_no_room_pressure() { g_m248_skip_noroom.fetch_add(1, std::memory_order_relaxed); }
void m248_note_skip_no_entry() { g_m248_skip_noentry.fetch_add(1, std::memory_order_relaxed); }
void m248_note_kv_fit_side_entry() { g_m248_kvs_ent.fetch_add(1, std::memory_order_relaxed); }
void m248_note_preempt_room_entry() { g_m248_pre_ent.fetch_add(1, std::memory_order_relaxed); }
void m248_note_kv_fits_after_entry() { g_m248_kfa_ent.fetch_add(1, std::memory_order_relaxed); }
void m248_note_wrapper(int mode, bool enabled) {
    if (mode == 0) g_m248_w_floor.fetch_add(1, std::memory_order_relaxed);
    else if (mode == 1) g_m248_w_preempt.fetch_add(1, std::memory_order_relaxed);
    else g_m248_w_short.fetch_add(1, std::memory_order_relaxed);
    if (enabled) g_m248_enabled.fetch_add(1, std::memory_order_relaxed);
    if (mode == 0) g_m248_m0.fetch_add(1, std::memory_order_relaxed);
    else if (mode == 1) g_m248_m1.fetch_add(1, std::memory_order_relaxed);
    else g_m248_m2.fetch_add(1, std::memory_order_relaxed);
}
void m248_note_status(M248Status st) {
    switch (st) {
        case M248Status::Ok: g_m248_st_ok.fetch_add(1, std::memory_order_relaxed); break;
        case M248Status::DllFail: g_m248_st_dll.fetch_add(1, std::memory_order_relaxed); break;
        case M248Status::BloodErr: g_m248_st_berr.fetch_add(1, std::memory_order_relaxed); break;
        case M248Status::Truncated: g_m248_st_trunc.fetch_add(1, std::memory_order_relaxed); break;
        case M248Status::Exc: g_m248_st_exc.fetch_add(1, std::memory_order_relaxed); break;
        case M248Status::Unsupported: g_m248_st_unsup.fetch_add(1, std::memory_order_relaxed); break;
        case M248Status::Trap: g_m248_st_trap.fetch_add(1, std::memory_order_relaxed); break;
        case M248Status::ThreadFail: g_m248_st_thread.fetch_add(1, std::memory_order_relaxed); break;
    }
}

bool m248_run_raw(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out) {
#ifdef _WIN32
    return m248_run(in, out, err, expect_out);
#else
    (void) in; (void) out; (void) err; (void) expect_out;
    g_m248_status = M248Status::DllFail;
    return false;
#endif
}

void m248_test_reset_dll(bool fail) {
#ifdef _WIN32
    g_m248_force_missing.store(fail, std::memory_order_relaxed);
#endif
}

// The stock inline decisions (serve/admission.hpp), recomputed here so an infra failure hands back
// the EXACT stock value - not a bare default that silently differs when stock's condition fires.
int64_t stock_floor(int64_t floor, int64_t split_floor, int64_t new_cells, int64_t read_cells, int64_t peers) {
    return (peers > 0 && new_cells >= read_cells) ? std::max(floor, split_floor) : floor;
}
bool stock_preempt(int64_t prompt_tokens, int64_t short_read, int64_t read_cells, int64_t add_bytes,
                   int64_t room_bytes, int64_t live_slots, int64_t slots_after, int64_t slots_best,
                   int64_t floor_slots, int64_t want_chunk, int64_t chunk_after) {
    if (prompt_tokens <= 0) return false;
    if (prompt_tokens > short_read && want_chunk > 0 && chunk_after < want_chunk) return true;
    const int64_t free_room = std::max<int64_t>(0, room_bytes);
    if (add_bytes > free_room) {
        if (floor_slots > 0 && slots_after < floor_slots) return true;
        if (prompt_tokens >= read_cells && live_slots > 0 && slots_best > slots_after && slots_after * 2 < live_slots)
            return true;
    }
    return false;
}
uint64_t stock_shortfall(int64_t add_bytes, int64_t room_bytes, uint64_t full_b, uint64_t mapped) {
    const int64_t free_room = std::max<int64_t>(0, room_bytes);
    return add_bytes > free_room ? (uint64_t) (add_bytes - free_room)
                                 : (uint64_t) std::max<int64_t>(1, (int64_t) (full_b - mapped));
}

int64_t blood_admission_floor(int64_t floor, int64_t split_floor, int64_t new_cells, int64_t read_cells,
                              int64_t peers) {
#ifdef _WIN32
    m248_note_wrapper(0, blood_kv_admission_enabled());   // M323: wrapper reached + enabled + mode 0 dispatch attempt
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) floor);
    wr_u64(in.data(), 16, (uint64_t) split_floor);
    wr_u64(in.data(), 24, (uint64_t) new_cells);
    wr_u64(in.data(), 32, (uint64_t) read_cells);
    wr_u64(in.data(), 40, (uint64_t) peers);
    // M297: an infra failure hands back the EXACT stock decision (peers>0 && new>=read upgrades to
    // max(floor, split_floor)); the bare `floor` would silently drop the split upgrade.
    const bool ok = m248_run(in, out, err, 16);
    m248_note_status(g_m248_status);   // M323: the thread-local status read on the DISPATCH thread
    if (!ok) return stock_floor(floor, split_floor, new_cells, read_cells, peers);
    g_m248_floor.fetch_add(1, std::memory_order_relaxed);   // M323: the Blood admission floor dispatch ran (Ok)
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) split_floor; (void) new_cells; (void) read_cells; (void) peers;
    g_m248_status = M248Status::DllFail;
    return stock_floor(floor, split_floor, new_cells, read_cells, peers);
#endif
}

bool blood_prompt_preempt(int64_t prompt_tokens, int64_t short_read, int64_t read_cells,
                          int64_t add_bytes, int64_t room_bytes, int64_t live_slots,
                          int64_t slots_after, int64_t slots_best, int64_t floor_slots,
                          int64_t want_chunk, int64_t chunk_after) {
#ifdef _WIN32
    m248_note_wrapper(1, blood_kv_admission_enabled());   // M323: wrapper reached + enabled + mode 1 dispatch attempt
    std::vector<uint8_t> in(96, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) prompt_tokens);
    wr_u64(in.data(), 16, (uint64_t) short_read);
    wr_u64(in.data(), 24, (uint64_t) read_cells);
    wr_u64(in.data(), 32, (uint64_t) add_bytes);
    wr_u64(in.data(), 40, (uint64_t) room_bytes);
    wr_u64(in.data(), 48, (uint64_t) live_slots);
    wr_u64(in.data(), 56, (uint64_t) slots_after);
    wr_u64(in.data(), 64, (uint64_t) slots_best);
    wr_u64(in.data(), 72, (uint64_t) floor_slots);
    wr_u64(in.data(), 80, (uint64_t) want_chunk);
    wr_u64(in.data(), 88, (uint64_t) chunk_after);
    // M297: an infra failure hands back the EXACT stock decision (the narrower-chunk / below-floor /
    // cache-halved conditions); the bare `false` would silently skip a preempt stock demands.
    const bool ok = m248_run(in, out, err, 16);
    m248_note_status(g_m248_status);   // M323: the thread-local status read on the DISPATCH thread
    if (!ok)
        return stock_preempt(prompt_tokens, short_read, read_cells, add_bytes, room_bytes, live_slots,
                             slots_after, slots_best, floor_slots, want_chunk, chunk_after);
    g_m248_preempt.fetch_add(1, std::memory_order_relaxed);   // M323: the Blood prompt-preempt dispatch ran (Ok)
    return rd_u64(out.data(), 0) != 0;
#else
    (void) prompt_tokens; (void) short_read; (void) read_cells; (void) add_bytes; (void) room_bytes;
    (void) live_slots; (void) slots_after; (void) slots_best; (void) floor_slots; (void) want_chunk;
    (void) chunk_after;
    g_m248_status = M248Status::DllFail;
    return stock_preempt(prompt_tokens, short_read, read_cells, add_bytes, room_bytes, live_slots,
                         slots_after, slots_best, floor_slots, want_chunk, chunk_after);
#endif
}

uint64_t blood_preempt_shortfall(int64_t add_bytes, int64_t room_bytes, uint64_t full_b, uint64_t mapped) {
#ifdef _WIN32
    m248_note_wrapper(2, blood_kv_admission_enabled());   // M323: wrapper reached + enabled + mode 2 dispatch attempt
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) add_bytes);
    wr_u64(in.data(), 16, (uint64_t) room_bytes);
    // diff = full_b - computed in C++ (the deterministic u64 wrap); Blood's own u64 subtraction
    // proved non-deterministic across uses, so C++ hands Blood the resolved diff.
    wr_u64(in.data(), 24, full_b - mapped);
    wr_u64(in.data(), 32, 0);
    // M297: an infra failure hands back the EXACT stock decision (add over the free room, or the
    // max(1, full-mapped) gap); the bare 0 would silently report "no shortfall" where stock demands one.
    const bool ok = m248_run(in, out, err, 16);
    m248_note_status(g_m248_status);   // M323: the thread-local status read on the DISPATCH thread
    if (!ok) return stock_shortfall(add_bytes, room_bytes, full_b, mapped);
    g_m248_shortfall.fetch_add(1, std::memory_order_relaxed);   // M323: the Blood preempt-shortfall dispatch ran (Ok)
    return rd_u64(out.data(), 0);
#else
    (void) add_bytes; (void) room_bytes; (void) full_b; (void) mapped;
    g_m248_status = M248Status::DllFail;
    return stock_shortfall(add_bytes, room_bytes, full_b, mapped);
#endif
}

}  // namespace basalt::core::m248