// src/core/mf5_deepseek41_pack.cpp - the MF5 DeepSeek-V4.1 loader pack geometry Blood ABI bridge. Loads
// blood_m193.dll once, packs each decision's flat input the pure Blood mf5_deepseek41_pack export expects and
// hands the decision back. The stock deepseek41 pack.hpp (ExpertLayer total_bytes / blob_offset / blob_size /
// gu_type_of / d_type_of, the Engram table bytes, is_router_weight) consumes it under
// BLOOD_MF5_DEEPSEEK41_PACK=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf5_deepseek41_pack.hpp"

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

std::atomic<uint64_t> g_mf5_calls{0};
thread_local basalt::core::mf5::Mf5Status g_mf5_status = basalt::core::mf5::Mf5Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf5Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf5Fn g_mf5 = nullptr;
bool g_mf5_tried = false;
bool mf5_load(std::string& err) {
    if (g_mf5 != nullptr) return true;
    if (g_mf5_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf5_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF5_DEEPSEEK41_PACK=1 but blood_m193.dll did not load"; return false; }
    g_mf5 = (Mf5Fn) GetProcAddress(h, "mf5_deepseek41_pack");
    if (g_mf5 == nullptr) { err = "blood_m193.dll is missing mf5_deepseek41_pack"; return false; }
    return true;
}
bool mf5_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out = 0) {
    using basalt::core::mf5::Mf5Status;
    if (!mf5_load(err)) { g_mf5_status = Mf5Status::DllFail; return false; }
    if (expect_out != 0 && out.size() < expect_out) { g_mf5_status = Mf5Status::Truncated; return false; }   // M284 sync: truncated output -> stock fallback
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf5(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf5_status = Mf5Status::Exc; err = "Blood mf5 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf5_status = Mf5Status::Ok;
        g_mf5_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf5 typed unsupported";
        g_mf5_status = Mf5Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf5 plan failed";
    g_mf5_status = Mf5Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf5 {

bool blood_mf5_enabled() {
    const char* e = std::getenv("BLOOD_MF5_DEEPSEEK41_PACK");
    return e != nullptr && std::string(e) == "1";
}
Mf5Status last_status() { return g_mf5_status; }
uint64_t call_count() { return g_mf5_calls.load(std::memory_order_relaxed); }

uint64_t blood_expert_total_bytes(uint64_t blob_bytes, bool has_per_expert, uint64_t expert_bytes_sum, int64_t n_expert) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, blob_bytes);
    wr_u64(in.data(), 16, has_per_expert ? 1 : 0);
    wr_u64(in.data(), 24, expert_bytes_sum);
    wr_u64(in.data(), 32, (uint64_t) n_expert);
    if (!mf5_run(in, out, err, 8)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) blob_bytes; (void) has_per_expert; (void) expert_bytes_sum; (void) n_expert; return 0;
#endif
}

uint64_t blood_expert_blob_offset(uint64_t offset, bool has_per_expert, uint64_t expert_off_e, int64_t e, uint64_t blob_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, offset);
    wr_u64(in.data(), 16, has_per_expert ? 1 : 0);
    wr_u64(in.data(), 24, expert_off_e);
    wr_u64(in.data(), 32, (uint64_t) e);
    wr_u64(in.data(), 40, blob_bytes);
    if (!mf5_run(in, out, err, 8)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) offset; (void) has_per_expert; (void) expert_off_e; (void) e; (void) blob_bytes; return 0;
#endif
}

uint64_t blood_expert_blob_size(bool has_per_expert, uint64_t expert_bytes_e, uint64_t blob_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, has_per_expert ? 1 : 0);
    wr_u64(in.data(), 16, expert_bytes_e);
    wr_u64(in.data(), 24, blob_bytes);
    if (!mf5_run(in, out, err, 8)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) has_per_expert; (void) expert_bytes_e; (void) blob_bytes; return 0;
#endif
}

int blood_expert_gu_type(bool has_per_expert, int64_t expert_gu_type_e, int64_t gu_type) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, has_per_expert ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) expert_gu_type_e);
    wr_u64(in.data(), 24, (uint64_t) gu_type);
    if (!mf5_run(in, out, err, 8)) return -1;
    return (int) rd_u64(out.data(), 0);
#else
    (void) has_per_expert; (void) expert_gu_type_e; (void) gu_type; return -1;
#endif
}

int blood_expert_d_type(bool has_per_expert, int64_t expert_d_type_e, int64_t d_type) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, has_per_expert ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) expert_d_type_e);
    wr_u64(in.data(), 24, (uint64_t) d_type);
    if (!mf5_run(in, out, err, 8)) return -1;
    return (int) rd_u64(out.data(), 0);
#else
    (void) has_per_expert; (void) expert_d_type_e; (void) d_type; return -1;
#endif
}

uint64_t blood_engram_table_bytes(uint64_t row_bytes, uint64_t rows) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, row_bytes);
    wr_u64(in.data(), 16, rows);
    if (!mf5_run(in, out, err, 8)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) row_bytes; (void) rows; return 0;
#endif
}

bool blood_is_router_weight(const std::string& name) {
#ifdef _WIN32
    std::vector<uint8_t> in(16 + name.size(), 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, name.size());
    memcpy(in.data() + 16, name.data(), name.size());
    if (!mf5_run(in, out, err, 8)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) name; return false;
#endif
}

}  // namespace basalt::core::mf5
