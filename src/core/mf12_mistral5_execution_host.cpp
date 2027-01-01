// src/core/mf12_mistral5_execution_host.cpp - the MF12 Mistral 5 per-model execution host (the pass plan + the
// session state / continuation / cache lifecycle) Blood ABI bridge. Loads blood_m193.dll once, packs each
// decision's flat input the pure Blood mf12_mistral5_execution_host export expects and hands the decision back.
// The stock mistral5 pass_plan.hpp (pass_chunks, prompt_chunk_from, room_chunks, prompt_peer_resident, prompt_need,
// prompt_room_shortfall) consumes it under BLOOD_MF12_MISTRAL5_EXECUTION_HOST=1; a missing DLL or a Blood error
// falls back to stock (safe).
#include "basalt/core/mf12_mistral5_execution_host.hpp"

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

std::atomic<uint64_t> g_mf12_calls{0};
thread_local basalt::core::mf12::Mf12Status g_mf12_status = basalt::core::mf12::Mf12Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf12Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf12Fn g_mf12 = nullptr;
bool g_mf12_tried = false;
bool mf12_load(std::string& err) {
    if (g_mf12 != nullptr) return true;
    if (g_mf12_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf12_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF12_MISTRAL5_EXECUTION_HOST=1 but blood_m193.dll did not load"; return false; }
    g_mf12 = (Mf12Fn) GetProcAddress(h, "mf12_mistral5_execution_host");
    if (g_mf12 == nullptr) { err = "blood_m193.dll is missing mf12_mistral5_execution_host"; return false; }
    return true;
}
bool mf12_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf12::Mf12Status;
    if (!mf12_load(err)) { g_mf12_status = Mf12Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf12(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf12_status = Mf12Status::Exc; err = "Blood mf12 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf12_status = Mf12Status::Ok;
        g_mf12_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf12 typed unsupported";
        g_mf12_status = Mf12Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf12 plan failed";
    g_mf12_status = Mf12Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf12 {

bool blood_mf12_enabled() {
    const char* e = std::getenv("BLOOD_MF12_MISTRAL5_EXECUTION_HOST");
    return e != nullptr && std::string(e) == "1";
}
Mf12Status last_status() { return g_mf12_status; }
uint64_t call_count() { return g_mf12_calls.load(std::memory_order_relaxed); }

int blood_pass_chunks(int rows, int chunk, int cap, int tail_rows, int window_rows) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) rows);
    wr_u64(in.data(), 16, (uint64_t) chunk);
    wr_u64(in.data(), 24, (uint64_t) cap);
    wr_u64(in.data(), 32, (uint64_t) tail_rows);
    wr_u64(in.data(), 40, (uint64_t) window_rows);
    if (!mf12_run(in, out, err)) return 0;
    return (int) (int64_t) rd_u64(out.data(), 0);
#else
    (void) rows; (void) chunk; (void) cap; (void) tail_rows; (void) window_rows; return 0;
#endif
}

int blood_prompt_chunk_from(bool tensor_resident, bool peer_windows, int window_rows) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, tensor_resident ? 1 : 0);
    wr_u64(in.data(), 16, peer_windows ? 1 : 0);
    wr_u64(in.data(), 24, (uint64_t) window_rows);
    if (!mf12_run(in, out, err)) return 0;
    return (int) (int64_t) rd_u64(out.data(), 0);
#else
    (void) tensor_resident; (void) peer_windows; (void) window_rows; return 0;
#endif
}

int blood_room_chunks(uint64_t free, uint64_t held, uint64_t stream, int chunks, int most) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, free);
    wr_u64(in.data(), 16, held);
    wr_u64(in.data(), 24, stream);
    wr_u64(in.data(), 32, (uint64_t) chunks);
    wr_u64(in.data(), 40, (uint64_t) most);
    if (!mf12_run(in, out, err)) return 0;
    return (int) (int64_t) rd_u64(out.data(), 0);
#else
    (void) free; (void) held; (void) stream; (void) chunks; (void) most; return 0;
#endif
}

bool blood_prompt_peer_resident(int64_t gpu_slots, int64_t experts, int peer_homes, int layer_experts) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) gpu_slots);
    wr_u64(in.data(), 16, (uint64_t) experts);
    wr_u64(in.data(), 24, (uint64_t) peer_homes);
    wr_u64(in.data(), 32, (uint64_t) layer_experts);
    if (!mf12_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) gpu_slots; (void) experts; (void) peer_homes; (void) layer_experts; return false;
#endif
}

uint64_t blood_prompt_need(uint64_t own, uint64_t savings, uint64_t extra, uint64_t staging, uint64_t stage_room,
                           uint64_t avail, uint64_t loan, uint64_t floor, bool direct_staging) {
#ifdef _WIN32
    std::vector<uint8_t> in(80, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, own);
    wr_u64(in.data(), 16, savings);
    wr_u64(in.data(), 24, extra);
    wr_u64(in.data(), 32, staging);
    wr_u64(in.data(), 40, stage_room);
    wr_u64(in.data(), 48, avail);
    wr_u64(in.data(), 56, loan);
    wr_u64(in.data(), 64, floor);
    wr_u64(in.data(), 72, direct_staging ? 1 : 0);
    if (!mf12_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) own; (void) savings; (void) extra; (void) staging; (void) stage_room; (void) avail; (void) loan; (void) floor; (void) direct_staging; return 0;
#endif
}

uint64_t blood_prompt_room_shortfall(uint64_t own_bytes, uint64_t staging_bytes, uint64_t stage_room,
                                     uint64_t free_above, uint64_t floor, uint64_t ext_bytes, uint64_t arena_bytes,
                                     uint64_t kv_grow_bytes, bool direct_staging, uint64_t savings) {
#ifdef _WIN32
    std::vector<uint8_t> in(88, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, own_bytes);
    wr_u64(in.data(), 16, staging_bytes);
    wr_u64(in.data(), 24, stage_room);
    wr_u64(in.data(), 32, free_above);
    wr_u64(in.data(), 40, floor);
    wr_u64(in.data(), 48, ext_bytes);
    wr_u64(in.data(), 56, arena_bytes);
    wr_u64(in.data(), 64, kv_grow_bytes);
    wr_u64(in.data(), 72, direct_staging ? 1 : 0);
    wr_u64(in.data(), 80, savings);
    if (!mf12_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) own_bytes; (void) staging_bytes; (void) stage_room; (void) free_above; (void) floor; (void) ext_bytes; (void) arena_bytes; (void) kv_grow_bytes; (void) direct_staging; (void) savings; return 0;
#endif
}

}  // namespace basalt::core::mf12
