// src/core/m282_blood_expert_dispatch.cpp - the M282 Qwen4exp decode expert-dispatch host launch planning
// Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// m282_expert_dispatch export expects and hands the decision back. The stock decode/expert_dispatch.cpp
// expert_pool_dispatch_multi consumes it under BLOOD_M282_EXPERT_DISPATCH=1; a missing DLL or a Blood error
// is fatal (fail closed).
#include "basalt/core/m282_blood_expert_dispatch.hpp"

#include <atomic>
#include <cstdio>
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

std::atomic<uint64_t> g_m282_calls{0};
thread_local basalt::core::m282::M282Status g_m282_status_tl = basalt::core::m282::M282Status::Ok;   // M284: the typed run status of the most recent dispatch on this thread
#ifdef _WIN32
typedef uint64_t (*M282Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M282Fn g_m282 = nullptr;
bool g_m282_tried = false;
bool m282_load(std::string& err) {
    if (g_m282 != nullptr) return true;
    if (g_m282_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m282_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M282_EXPERT_DISPATCH=1 but blood_m193.dll did not load"; return false; }
    g_m282 = (M282Fn) GetProcAddress(h, "m282_expert_dispatch");
    if (g_m282 == nullptr) { err = "blood_m193.dll is missing m282_expert_dispatch"; return false; }
    return true;
}
bool m282_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out = 0) {
    g_m282_status_tl = basalt::core::m282::M282Status::Ok;
    if (!m282_load(err)) { g_m282_status_tl = basalt::core::m282::M282Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc;
    try {
        rc = g_m282(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) { g_m282_status_tl = basalt::core::m282::M282Status::Exc; return false; }   // M284: a throwing dispatch is an infra failure, not a valid zero plan
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood expert dispatch failed";
        g_m282_status_tl = basalt::core::m282::M282Status::BloodErr;   // M284: rc!=0 - NOT a valid zero plan
        return false;
    }
    if (expect_out != 0 && out.size() < expect_out) { g_m282_status_tl = basalt::core::m282::M282Status::Truncated; return false; }   // M284: output buffer too short for the mode
    g_m282_calls.fetch_add(1, std::memory_order_relaxed);   // M284: count SUCCESSFUL blood plans only (not failed dispatches)
    g_m282_status_tl = basalt::core::m282::M282Status::Ok;
    return true;
}
#endif
}  // namespace

namespace basalt::core::m282 {

bool blood_expert_dispatch_enabled() {
    const char* e = std::getenv("BLOOD_M282_EXPERT_DISPATCH");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m282_calls.load(std::memory_order_relaxed); }
bool dll_ok() { std::string err; return m282_load(err) && g_m282 != nullptr; }   // M284
M282Status m282_last_status() { return g_m282_status_tl; }   // M284: the typed status of the most recent dispatch
bool run_raw(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out) {
    return m282_run(in, out, err, expect_out);   // M284 test seam
}

DistinctFirstM blood_distinct_first(const int32_t* ids, uint64_t n) {
#ifdef _WIN32
    const uint64_t nc = n < 2560 ? n : 2560;
    std::vector<uint8_t> in(24 + nc * 8, 0), out(8 + 2560 * 8 * 2, 0);
    std::string err;
    wr_u64(in.data(), 0, 2); wr_u64(in.data(), 8, n); wr_u64(in.data(), 16, 24);
    for (uint64_t i = 0; i < nc; ++i) wr_u64(in.data(), 24 + i * 8, (uint64_t) ids[i]);
    DistinctFirstM r;
    if (!m282_run(in, out, err, 8 + 2560 * 8 * 2)) return r;   // M284: distinct_first expects 40968 out bytes
    r.nd = rd_u64(out.data(), 0);
    for (uint64_t i = 0; i < nc; ++i) r.first_of[i] = rd_u64(out.data(), 8 + i * 8);
    for (uint64_t q = 0; q < r.nd && q < 2560; ++q) r.distinct[q] = rd_u64(out.data(), 8 + 20480 + q * 8);
    return r;
#else
    (void) ids; (void) n; return {};
#endif
}

BusByRowsM blood_bus_by_rows(const int64_t* rows, const uint64_t* copyable, uint64_t nm, uint64_t cpu_us,
                             uint64_t bus_us, bool all_bus, uint64_t group_rows, uint64_t groups_cap) {
#ifdef _WIN32
    const uint64_t nmc = nm < 2560 ? nm : 2560;
    std::vector<uint8_t> in(72 + nmc * 8 * 2, 0), out(8 + 2560 * 8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1); wr_u64(in.data(), 8, nm); wr_u64(in.data(), 16, 72); wr_u64(in.data(), 24, 72 + nmc * 8);
    wr_u64(in.data(), 32, cpu_us); wr_u64(in.data(), 40, bus_us); wr_u64(in.data(), 48, all_bus ? 1 : 0);
    wr_u64(in.data(), 56, group_rows); wr_u64(in.data(), 64, groups_cap);
    for (uint64_t i = 0; i < nmc; ++i) {
        wr_u64(in.data(), 72 + i * 8, (uint64_t) rows[i]);
        wr_u64(in.data(), 72 + nmc * 8 + i * 8, copyable[i]);
    }
    BusByRowsM r;
    if (!m282_run(in, out, err, 8 + 2560 * 8)) return r;   // M284: bus_by_rows expects 20488 out bytes
    r.used = rd_u64(out.data(), 0);
    for (uint64_t i = 0; i < nmc; ++i) r.to_bus[i] = rd_u64(out.data(), 8 + i * 8);
    return r;
#else
    (void) rows; (void) copyable; (void) nm; (void) cpu_us; (void) bus_us; (void) all_bus; (void) group_rows;
    (void) groups_cap; return {};
#endif
}

KindPlanM blood_kind_plan(const int32_t* ids, uint64_t n, uint64_t nd, const int64_t* host_res_slot,
                          const uint64_t* peer_has, const uint64_t* distinct, const uint64_t* first_of,
                          const uint64_t* to_bus, bool peer_ok) {
#ifdef _WIN32
    const uint64_t nc = n < 2560 ? n : 2560;
    const uint64_t ndc = nd < 2560 ? nd : 2560;
    // header 80; arrays at fixed offsets: ids@80, slot@80+512*8, peer@80+2*512*8, distinct@80+3*512*8,
    // first_of@80+4*512*8, to_bus@80+5*512*8.
    const uint64_t ids_at = 80, slot_at = ids_at + 20480, peer_at = slot_at + 20480, distinct_at = peer_at + 20480,
                   first_of_at = distinct_at + 20480, to_bus_at = first_of_at + 20480;
    std::vector<uint8_t> in(to_bus_at + 20480, 0), out(20480, 0);
    std::string err;
    wr_u64(in.data(), 0, 0); wr_u64(in.data(), 8, n); wr_u64(in.data(), 16, nd); wr_u64(in.data(), 72, peer_ok ? 1 : 0);
    for (uint64_t i = 0; i < nc; ++i) {
        wr_u64(in.data(), ids_at + i * 8, (uint64_t) ids[i]);
        wr_u64(in.data(), slot_at + i * 8, (uint64_t) host_res_slot[i]);
        wr_u64(in.data(), peer_at + i * 8, peer_has[i]);
    }
    for (uint64_t q = 0; q < ndc; ++q) {
        wr_u64(in.data(), distinct_at + q * 8, distinct[q]);
        wr_u64(in.data(), to_bus_at + q * 8, to_bus[q]);
    }
    for (uint64_t i = 0; i < nc; ++i) wr_u64(in.data(), first_of_at + i * 8, first_of[i]);
    KindPlanM r;
    if (!m282_run(in, out, err, 20480)) return r;   // M284: kind_plan expects 20480 out bytes
    for (uint64_t i = 0; i < nc; ++i) r.kind[i] = rd_u64(out.data(), i * 8);
    return r;
#else
    (void) ids; (void) n; (void) nd; (void) host_res_slot; (void) peer_has; (void) distinct; (void) first_of;
    (void) to_bus; (void) peer_ok; return {};
#endif
}

GroupPlanM blood_group_plan(const int32_t* ids, uint64_t n, uint64_t k, uint64_t nd, uint64_t group_max,
                            const uint64_t* distinct, const uint64_t* first_of, const int64_t* kind,
                            const int64_t* slot, const uint64_t* to_bus) {
#ifdef _WIN32
    GroupPlanM r;
    // M288 v2: the group plan's arrays hold M282_CAP = 2560 entries / groups / fetches. A request that
    // exceeds the cap (n > 2560, so the true group / entry / fetch count exceeds the cap) is REJECTED
    // (the zeroed plan, ok = false, is the safe fallback), not silently truncated / clamped to a valid
    // plan.
    if (n > 2560) {   // M288 v2 + M284 sync: past the cap -> REJECT, and the typed status says CapReject (not a stale Ok from the last dispatch)
        g_m282_status_tl = basalt::core::m282::M282Status::CapReject;
        return r;
    }
    const uint64_t nc = n;   // n <= 2560 now.
    const uint64_t ndc = nd < 2560 ? nd : 2560;
    // header 88; arrays at fixed offsets: ids@88, distinct@88+20480, first_of@88+2*20480, kind@88+3*20480,
    // slot@88+4*20480, to_bus@88+5*20480.
    const uint64_t ids_at = 88, distinct_at = ids_at + 20480, first_of_at = distinct_at + 20480,
                   kind_at = first_of_at + 20480, slot_at = kind_at + 20480, to_bus_at = slot_at + 20480;
    std::vector<uint8_t> in(to_bus_at + 20480, 0), out(8 + 20488 + 40960 + 40960 + 16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3); wr_u64(in.data(), 8, n); wr_u64(in.data(), 16, k); wr_u64(in.data(), 24, nd);
    wr_u64(in.data(), 32, group_max);
    for (uint64_t i = 0; i < nc; ++i) {
        wr_u64(in.data(), ids_at + i * 8, (uint64_t) ids[i]);
        wr_u64(in.data(), first_of_at + i * 8, first_of[i]);
        wr_u64(in.data(), kind_at + i * 8, (uint64_t) kind[i]);
    }
    for (uint64_t q = 0; q < ndc; ++q) {
        wr_u64(in.data(), distinct_at + q * 8, distinct[q]);
        wr_u64(in.data(), slot_at + q * 8, (uint64_t) slot[q]);
        wr_u64(in.data(), to_bus_at + q * 8, to_bus[q]);
    }
    if (!m282_run(in, out, err, 8 + 20488 + 40960 + 40960 + 16)) return r;   // M284+M288: group_plan expects 102432 out bytes (the M288 layout: group_start widened to 2561 slots, entry_at 20496)
    // read the counts FIRST (the entry / fetch loops bound by them). A blood count past the cap (2560 =
    // M282_CAP) is a contract violation - REJECT (the zeroed plan, ok = false), not clamp to a valid plan.
    r.groups = rd_u64(out.data(), 0);
    r.entries = rd_u64(out.data(), 8 + 20488 + 40960 + 40960);
    r.fetches = rd_u64(out.data(), 8 + 20488 + 40960 + 40960 + 8);
    if (r.groups > 2560 || r.entries > 2560 || r.fetches > 2560) {
        // M288 v2 + M284 sync: a blood count past the cap is a contract violation - REJECT (the zeroed plan),
        // not clamp. m282_run already counted this dispatch a blood success; the plan is rejected, so undo the
        // count (success-only: a rejected plan is NOT a successful blood plan) and set the typed status.
        g_m282_calls.fetch_sub(1, std::memory_order_relaxed);
        g_m282_status_tl = basalt::core::m282::M282Status::CapReject;
        return GroupPlanM{};   // the zeroed plan is the safe fallback (the over-cap counts must not leak into it)
    }
    r.ok = true;
    for (uint64_t g = 0; g < r.groups; ++g) r.group_start[g] = rd_u64(out.data(), 8 + g * 8);
    for (uint64_t e = 0; e < r.entries; ++e) {
        r.entry_dst[e] = rd_u64(out.data(), 8 + 20488 + e * 16);
        r.entry_tok[e] = rd_u64(out.data(), 8 + 20488 + e * 16 + 8);
    }
    for (uint64_t f = 0; f < r.fetches; ++f) {
        r.fetch_i0[f] = rd_u64(out.data(), 8 + 20488 + 40960 + f * 16);
        r.fetch_part[f] = rd_u64(out.data(), 8 + 20488 + 40960 + f * 16 + 8);
    }
    return r;
#else
    (void) ids; (void) n; (void) k; (void) nd; (void) group_max; (void) distinct; (void) first_of; (void) kind;
    (void) slot; (void) to_bus; return {};
#endif
}

}  // namespace basalt::core::m282