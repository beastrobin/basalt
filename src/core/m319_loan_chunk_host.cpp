// src/core/m319_loan_chunk_host.cpp - the M319 qwen4exp prompt path loan chunk sizing Blood ABI bridge. Loads
// blood_m193.dll once, packs the flat input the pure Blood m319_loan_chunk_host export expects and hands the decision
// back. The stock loans.cpp request_chunk consumes it under BLOOD_M319_LOAN_CHUNK_HOST=1 (the real caller is
// load/prefill.cpp:42/:50); a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/m319_loan_chunk_host.hpp"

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

std::atomic<uint64_t> g_m319_calls{0};
thread_local basalt::core::m319::M319Status g_m319_status = basalt::core::m319::M319Status::Ok;

#ifdef _WIN32
typedef uint64_t (*M319Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M319Fn g_m319 = nullptr;
bool g_m319_tried = false;
bool m319_load(std::string& err) {
    if (g_m319 != nullptr) return true;
    if (g_m319_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m319_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M319_LOAN_CHUNK_HOST=1 but blood_m193.dll did not load"; return false; }
    g_m319 = (M319Fn) GetProcAddress(h, "m319_loan_chunk_host");
    if (g_m319 == nullptr) { err = "blood_m193.dll is missing m319_loan_chunk_host"; return false; }
    return true;
}
bool m319_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::m319::M319Status;
    if (!m319_load(err)) { g_m319_status = M319Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_m319(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_m319_status = M319Status::Exc; err = "Blood m319 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_m319_status = M319Status::Ok;
        g_m319_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood m319 typed unsupported";
        g_m319_status = M319Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood m319 plan failed";
    g_m319_status = M319Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::m319 {

bool blood_m319_enabled() {
    const char* e = std::getenv("BLOOD_M319_LOAN_CHUNK_HOST");
    return e != nullptr && std::string(e) == "1";
}
M319Status last_status() { return g_m319_status; }
uint64_t call_count() { return g_m319_calls.load(std::memory_order_relaxed); }

int64_t blood_request_chunk(int64_t tokens, int64_t max_chunk) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);                    // mode 0 = request_chunk
    wr_u64(in.data(), 8, (uint64_t) tokens);
    wr_u64(in.data(), 16, (uint64_t) max_chunk);
    if (!m319_run(in, out, err)) return 0;      // failure -> sentinel 0; the consumer checks last_status() == Ok
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) tokens; (void) max_chunk; return 0;
#endif
}

}  // namespace basalt::core::m319