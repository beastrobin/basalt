// src/core/mf31_mistral5_prompt_planning.cpp - the MF31 Mistral5 prompt host planning Blood ABI bridge. Loads
// blood_m193.dll once, packs each mode's flat input the pure Blood mf31_mistral5_prompt_planning export expects and
// hands the decision back. The stock mistral5 prompt.cpp begin's chunk_rows / tail_rows / reserve_bytes / pass_rows +
// prompt_file_ring.cpp banks_in / open validate consume it under BLOOD_MF31_MISTRAL5_PROMPT_PLANNING=1; a missing DLL or
// a Blood error falls back to stock (safe).
#include "basalt/core/mf31_mistral5_prompt_planning.hpp"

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

std::atomic<uint64_t> g_mf31_calls{0};
thread_local basalt::core::mf31::Mf31Status g_mf31_status = basalt::core::mf31::Mf31Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf31Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf31Fn g_mf31 = nullptr;
bool g_mf31_tried = false;
bool mf31_load(std::string& err) {
    if (g_mf31 != nullptr) return true;
    if (g_mf31_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf31_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF31_MISTRAL5_PROMPT_PLANNING=1 but blood_m193.dll did not load"; return false; }
    g_mf31 = (Mf31Fn) GetProcAddress(h, "mf31_mistral5_prompt_planning");
    if (g_mf31 == nullptr) { err = "blood_m193.dll is missing mf31_mistral5_prompt_planning"; return false; }
    return true;
}
bool mf31_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf31::Mf31Status;
    if (!mf31_load(err)) { g_mf31_status = Mf31Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf31(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf31_status = Mf31Status::Exc; err = "Blood mf31 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf31_status = Mf31Status::Ok;
        g_mf31_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf31 typed unsupported";
        g_mf31_status = Mf31Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf31 plan failed";
    g_mf31_status = Mf31Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf31 {

bool blood_mf31_enabled() {
    const char* e = std::getenv("BLOOD_MF31_MISTRAL5_PROMPT_PLANNING");
    return e != nullptr && std::string(e) == "1";
}
Mf31Status last_status() { return g_mf31_status; }
uint64_t call_count() { return g_mf31_calls.load(std::memory_order_relaxed); }

uint64_t blood_prompt_chunk_rows(int64_t rows, uint64_t k_min_chunk, uint64_t k_max_chunk) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) rows);
    wr_u64(in.data(), 16, k_min_chunk);
    wr_u64(in.data(), 24, k_max_chunk);
    if (!mf31_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) rows; (void) k_min_chunk; (void) k_max_chunk; return 0;
#endif
}

uint64_t blood_prompt_tail_rows(int64_t ride, uint64_t k_min_chunk, bool shared, bool routed) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) ride);
    wr_u64(in.data(), 16, k_min_chunk);
    wr_u64(in.data(), 24, shared ? 1 : 0);
    wr_u64(in.data(), 32, routed ? 1 : 0);
    if (!mf31_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) ride; (void) k_min_chunk; (void) shared; (void) routed; return 0;
#endif
}

uint64_t blood_prompt_reserve_bytes(uint64_t buffer_bytes_home, uint64_t k_margin) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, buffer_bytes_home);
    wr_u64(in.data(), 16, k_margin);
    if (!mf31_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) buffer_bytes_home; (void) k_margin; return 0;
#endif
}

uint64_t blood_prompt_file_ring_banks_in(uint64_t room, uint64_t largest_bytes, uint64_t k_banks) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, room);
    wr_u64(in.data(), 16, largest_bytes);
    wr_u64(in.data(), 24, k_banks);
    if (!mf31_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) room; (void) largest_bytes; (void) k_banks; return 0;
#endif
}

PromptFileRingOpenValidateCheck blood_prompt_file_ring_open_validate(bool host_null, int64_t banks, uint64_t host_align_mod) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, host_null ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) banks);
    wr_u64(in.data(), 24, host_align_mod);
    PromptFileRingOpenValidateCheck r{false, 0};
    if (!mf31_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) host_null; (void) banks; (void) host_align_mod; return {false, 0};
#endif
}

uint64_t blood_prompt_pass_rows(bool all_on_card, int64_t room_rows, uint64_t k_max_chunk) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, all_on_card ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) room_rows);
    wr_u64(in.data(), 24, k_max_chunk);
    if (!mf31_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) all_on_card; (void) room_rows; (void) k_max_chunk; return 0;
#endif
}

}  // namespace basalt::core::mf31
