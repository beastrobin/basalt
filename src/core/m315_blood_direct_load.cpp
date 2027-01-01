// src/core/m315_blood_direct_load.cpp - the M315 direct VRAM/SSD load / copy scheduling Blood ABI bridge.
// Loads blood_m193.dll once (std::call_once, thread-safe, typed), packs the ExpertTier direct-SSD load state
// (the lookup, the per-(layer,expert) looks_/stamp_/blob_bytes_at/blob_off_at, the per-slot owner_/busy_/
// slot_cap, and the staging-ring / admission / align parameters) into the flat in buffer the pure Blood
// m315_direct_load_schedule export expects, and hands back the schedule (n_ord / started / stage_head_next /
// n_disp and the per-fetch-order expert/vslot/no_slot/ss/skip/padded/fits/admission/dup/overflow). The stock
// src/core/expert_tier_direct.cpp direct_dispatch + fetch_direct_ssd consume it under BLOOD_M315_DIRECT_LOAD=1;
// C keeps the device halves (the vmm host allocation, cudaHostAlloc, cudaEventSynchronize /
// cudaEventCreateWithFlags, reads_.start/.wait, blob_off_at / slot_ptr device pointers, the cudaMemsetAsync /
// cudaMemcpyAsync copies, owner_/busy_/stamp_/logical_owner_/logical_res_/dispatch_changes_/direct_pending_/
// blobs_/mapped_reads_ mutation and the tick_ clock). A missing DLL, a Blood error or a native trap inside the
// DLL fails closed to the stock arithmetic. Success-only.
#include "basalt/core/m315_blood_direct_load.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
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

std::atomic<uint64_t> g_m315_calls{0};
#ifdef _WIN32
typedef uint64_t (*M315Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M315Fn g_m315 = nullptr;
std::once_flag g_m315_once;

void m315_load_once() {
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) return;
    g_m315 = (M315Fn) GetProcAddress(h, "m315_direct_load_schedule");
}

uint64_t m315_call_raw(M315Fn fn, const uint8_t* in, size_t in_n, uint8_t* out, size_t out_n,
                       uint8_t* err, size_t err_n) {
    __try {
        return fn(in, in_n, out, out_n, err, err_n);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return 0xFFFFFFFFFFFFFFFFull;
    }
}

bool m315_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
    std::call_once(g_m315_once, m315_load_once);
    if (g_m315 == nullptr) return false;
    std::vector<uint8_t> errbuf(512, 0);
    const uint64_t rc = m315_call_raw(g_m315, in.data(), in.size(), out.data(), out.size(),
                                      errbuf.data(), errbuf.size());
    if (rc != 0) return false;
    g_m315_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}
#endif
}  // namespace

namespace basalt::core::m315 {

std::uint64_t m315_calls() { return g_m315_calls.load(std::memory_order_relaxed); }

bool blood_enabled() {
    const char* e = std::getenv("BLOOD_M315_DIRECT_LOAD");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

bool direct_load_schedule(const Inputs& in, Result& r) {
#ifdef _WIN32
    const size_t k = in.k;
    const size_t n_expert = in.n_expert;
    const size_t n_slot = in.live_n + in.ext_live_n;
    // in[] layout: header (200 bytes) + per-lookup (k*56) + per-model-expert (n_expert*32) + slot (n_slot*24).
    const size_t in_total = 200 + k * 56 + n_expert * 32 + n_slot * 24;
    std::vector<uint8_t> inbuf(in_total, 0);
    wr_u64(inbuf.data(), 0, in.k);
    wr_u64(inbuf.data(), 8, in.k_stage_slots);
    wr_u64(inbuf.data(), 16, in.admit_margin);
    wr_u64(inbuf.data(), 24, in.prompt_admit_margin);
    wr_u64(inbuf.data(), 32, in.retained);
    wr_u64(inbuf.data(), 40, in.admit_uses);
    wr_u64(inbuf.data(), 48, in.vram_by_use);
    wr_u64(inbuf.data(), 56, in.tick);
    wr_u64(inbuf.data(), 64, in.stage_head);
    wr_u64(inbuf.data(), 72, in.base_slots);
    wr_u64(inbuf.data(), 80, in.align);
    wr_u64(inbuf.data(), 88, in.range_offset);
    wr_u64(inbuf.data(), 96, in.range_bytes);
    wr_u64(inbuf.data(), 104, in.base_lo);
    wr_u64(inbuf.data(), 112, in.live_n);
    wr_u64(inbuf.data(), 120, in.ext_lo);
    wr_u64(inbuf.data(), 128, in.ext_live_n);
    wr_u64(inbuf.data(), 136, in.n_expert);
    wr_u64(inbuf.data(), 144, in.disposable_ties);
    wr_u64(inbuf.data(), 152, in.ram_cls);
    wr_u64(inbuf.data(), 160, in.max_out_cap);
    wr_u64(inbuf.data(), 168, in.same_size_base);
    wr_u64(inbuf.data(), 176, in.ext_per_layer);
    wr_u64(inbuf.data(), 184, in.homes_main);
    wr_u64(inbuf.data(), 192, in.prompt_hits_present);
    const size_t lk_base = 200;
    const size_t me_base = lk_base + k * 56;
    const size_t slot_base = me_base + n_expert * 32;
    for (size_t i = 0; i < k; ++i) {
        const size_t b = lk_base + i * 56;
        wr_u64(inbuf.data(), b, in.lookup[i].expert);
        wr_u64(inbuf.data(), b + 8, in.lookup[i].dropped);
        wr_u64(inbuf.data(), b + 16, in.lookup[i].dev);
        wr_u64(inbuf.data(), b + 24, in.lookup[i].peer);
        wr_u64(inbuf.data(), b + 32, in.lookup[i].again);
        wr_u64(inbuf.data(), b + 40, in.lookup[i].gpu_hit);
        wr_u64(inbuf.data(), b + 48, in.lookup[i].rows);
    }
    for (size_t e = 0; e < n_expert; ++e) {
        const size_t b = me_base + e * 32;
        wr_u64(inbuf.data(), b, in.model[e].looks);
        wr_u64(inbuf.data(), b + 8, in.model[e].stamp);
        wr_u64(inbuf.data(), b + 16, in.model[e].blob_bytes);
        wr_u64(inbuf.data(), b + 24, in.model[e].blob_off);
    }
    for (size_t s = 0; s < n_slot; ++s) {
        const size_t b = slot_base + s * 24;
        wr_u64(inbuf.data(), b, in.slots[s].owner);
        wr_u64(inbuf.data(), b + 8, in.slots[s].busy);
        wr_u64(inbuf.data(), b + 16, in.slots[s].slot_cap);
    }

    // out[] layout: header (48 bytes) + per-fetch-order (n_ord*80).
    std::vector<uint8_t> outbuf(48 + 64 * 80, 0);
    if (!m315_run(inbuf, outbuf)) return false;
    r.ok = true;
    r.code = rd_u64(outbuf.data(), 0);
    r.n_ord = rd_u64(outbuf.data(), 8);
    r.started = rd_u64(outbuf.data(), 16);
    r.stage_head_next = rd_u64(outbuf.data(), 24);
    r.n_disp = rd_u64(outbuf.data(), 32);
    r.orders.clear();
    const size_t n_ord = r.n_ord < 64 ? r.n_ord : 64;
    for (size_t j = 0; j < n_ord; ++j) {
        const size_t b = 48 + j * 80;
        FetchOrder f;
        f.expert = rd_u64(outbuf.data(), b);
        f.vslot = rd_u64(outbuf.data(), b + 8);
        f.no_slot = rd_u64(outbuf.data(), b + 16);
        f.ss = rd_u64(outbuf.data(), b + 24);
        f.skip = rd_u64(outbuf.data(), b + 32);
        f.padded = rd_u64(outbuf.data(), b + 40);
        f.fits = rd_u64(outbuf.data(), b + 48);
        f.admission = rd_u64(outbuf.data(), b + 56);
        f.dup = rd_u64(outbuf.data(), b + 64);
        f.overflow = rd_u64(outbuf.data(), b + 72);
        r.orders.push_back(f);
    }
    return true;
#else
    (void) in;
    (void) r;
    return false;
#endif
}

}  // namespace basalt::core::m315