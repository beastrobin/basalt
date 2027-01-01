// src/core/m258_blood_qwen4_peer_balance.cpp - the M258 Qwen4exp prefill peer-balance Blood ABI bridge.
// Loads blood_m193.dll once, packs each decision's flat input the pure Blood m258_qwen4_peer_balance
// export expects and hands the decision back. The stock prefill::detail (peer_balance.hpp) consumes it
// under BLOOD_M258_QWEN4_PEER_BALANCE=1; a missing DLL or a Blood error is fatal (fail closed).
#include "basalt/core/m258_blood_qwen4_peer_balance.hpp"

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
void wr_f64(uint8_t* b, size_t off, double v) { uint64_t u; memcpy(&u, &v, 8); wr_u64(b, off, u); }
double rd_f64(const uint8_t* b, size_t off) { uint64_t u = rd_u64(b, off); double v; memcpy(&v, &u, 8); return v; }

std::atomic<uint64_t> g_m258_calls{0};
#ifdef _WIN32
typedef uint64_t (*M258Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M258Fn g_m258 = nullptr;
bool g_m258_tried = false;
bool m258_load(std::string& err) {
    if (g_m258 != nullptr) return true;
    if (g_m258_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m258_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M258_QWEN4_PEER_BALANCE=1 but blood_m193.dll did not load"; return false; }
    g_m258 = (M258Fn) GetProcAddress(h, "m258_qwen4_peer_balance");
    if (g_m258 == nullptr) { err = "blood_m193.dll is missing m258_qwen4_peer_balance"; return false; }
    return true;
}
bool m258_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m258_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m258_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m258(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood Qwen4 peer-balance failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m258 {

bool blood_qwen4_peer_balance_enabled() {
    const char* e = std::getenv("BLOOD_M258_QWEN4_PEER_BALANCE");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m258_calls.load(std::memory_order_relaxed); }

PeerDecisionM blood_balance_peer_layer(const PeerRatesM& r, bool main_is_fp4, bool peer_exclusive,
                                       int64_t cap_rows, int64_t n_main_exp, int64_t main_comp_rows,
                                       uint64_t ram_bytes, uint64_t out_row_bytes, uint64_t act_bytes,
                                       const std::vector<PeerCandM>& cands, double cpu_share,
                                       int64_t out_cap_rows) {
#ifdef _WIN32
    const uint64_t n = cands.size();
    std::vector<uint8_t> in(168 + n * 24, 0), out(40, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_f64(in.data(), 8, r.link0);
    wr_f64(in.data(), 16, r.link1);
    wr_f64(in.data(), 24, r.main_mmq_a);
    wr_f64(in.data(), 32, r.main_mmq_b);
    wr_f64(in.data(), 40, r.main_fp4_a);
    wr_f64(in.data(), 48, r.main_fp4_b);
    wr_f64(in.data(), 56, r.peer_mmq_a);
    wr_f64(in.data(), 64, r.peer_mmq_b);
    wr_f64(in.data(), 72, r.peer_fixed);
    wr_u64(in.data(), 80, main_is_fp4 ? 1 : 0);
    wr_u64(in.data(), 88, peer_exclusive ? 1 : 0);
    wr_u64(in.data(), 96, (uint64_t) cap_rows);
    wr_u64(in.data(), 104, (uint64_t) n_main_exp);
    wr_u64(in.data(), 112, (uint64_t) main_comp_rows);
    wr_u64(in.data(), 120, ram_bytes);
    wr_u64(in.data(), 128, out_row_bytes);
    wr_u64(in.data(), 136, act_bytes);
    wr_u64(in.data(), 144, n);
    for (uint64_t i = 0; i < n; ++i) {
        wr_u64(in.data(), 152 + i * 24, (uint64_t) cands[i].expert);
        wr_u64(in.data(), 152 + i * 24 + 8, (uint64_t) cands[i].rows);
        wr_u64(in.data(), 152 + i * 24 + 16, cands[i].blob_bytes);
    }
    wr_f64(in.data(), 152 + n * 24, cpu_share);
    wr_u64(in.data(), 160 + n * 24, (uint64_t) out_cap_rows);
    PeerDecisionM d;
    if (!m258_run(in, out, err)) return d;
    d.take = (int64_t) rd_u64(out.data(), 0);
    d.best_s = rd_f64(out.data(), 8);
    d.none_s = rd_f64(out.data(), 16);
    d.all_s = rd_f64(out.data(), 24);
    d.reduce = rd_u64(out.data(), 32) != 0;
    return d;
#else
    (void) r; (void) main_is_fp4; (void) peer_exclusive; (void) cap_rows; (void) n_main_exp;
    (void) main_comp_rows; (void) ram_bytes; (void) out_row_bytes; (void) act_bytes; (void) cands;
    (void) cpu_share; (void) out_cap_rows; return {};
#endif
}

PeerRatesM blood_analytical_peer_rates(double link0, double sm_hz0, double mem_bw0, double link1, double sm_hz1,
                                       double mem_bw1, bool fp4_pack, bool peer_no_fp4, int64_t n_embd,
                                       int64_t n_ff, uint64_t blob_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(96, 0), out(72, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_f64(in.data(), 8, link0);
    wr_f64(in.data(), 16, sm_hz0);
    wr_f64(in.data(), 24, mem_bw0);
    wr_f64(in.data(), 32, link1);
    wr_f64(in.data(), 40, sm_hz1);
    wr_f64(in.data(), 48, mem_bw1);
    wr_u64(in.data(), 56, fp4_pack ? 1 : 0);
    wr_u64(in.data(), 64, peer_no_fp4 ? 1 : 0);
    wr_u64(in.data(), 72, (uint64_t) n_embd);
    wr_u64(in.data(), 80, (uint64_t) n_ff);
    wr_u64(in.data(), 88, blob_bytes);
    PeerRatesM r;
    if (!m258_run(in, out, err)) return r;
    r.link0 = rd_f64(out.data(), 0);
    r.link1 = rd_f64(out.data(), 8);
    r.main_mmq_a = rd_f64(out.data(), 16);
    r.main_mmq_b = rd_f64(out.data(), 24);
    r.main_fp4_a = rd_f64(out.data(), 32);
    r.main_fp4_b = rd_f64(out.data(), 40);
    r.peer_mmq_a = rd_f64(out.data(), 48);
    r.peer_mmq_b = rd_f64(out.data(), 56);
    r.peer_fixed = rd_f64(out.data(), 64);
    return r;
#else
    (void) link0; (void) sm_hz0; (void) mem_bw0; (void) link1; (void) sm_hz1; (void) mem_bw1;
    (void) fp4_pack; (void) peer_no_fp4; (void) n_embd; (void) n_ff; (void) blob_bytes; return {};
#endif
}

int64_t blood_peer_pad_fp4_rows(int64_t rows) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) rows);
    if (!m258_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) rows; return 0;
#endif
}

}  // namespace basalt::core::m258