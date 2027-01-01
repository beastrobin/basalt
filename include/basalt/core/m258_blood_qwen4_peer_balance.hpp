#pragma once
// M258: the Qwen4exp (production Qwen4) prefill peer-balance planning in pure Blood
// (blood_m193.dll m258_qwen4_peer_balance), consumed by the stock prefill::detail (peer_balance.hpp, a
// host-only planning header) under BLOOD_M258_QWEN4_PEER_BALANCE=1. Blood is the decision-maker for
// the deterministic prefix of a layer's peer-resident experts that runs on the peer card (minimising
// max(t_main, t_peer)), the hardware-derived throughput rates and the NVFP4 row padding; C keeps the
// actual CUDA handles, the device memory and the PeerShare state.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m258 {

/// True when BLOOD_M258_QWEN4_PEER_BALANCE=1. Default off keeps the stock peer-balance policy.
bool blood_qwen4_peer_balance_enabled();

/// The flat mirror of prefill::detail::PeerRates.
struct PeerRatesM {
    double link0 = 0.0, link1 = 0.0;
    double main_mmq_a = 0.0, main_mmq_b = 0.0;
    double main_fp4_a = 0.0, main_fp4_b = 0.0;
    double peer_mmq_a = 0.0, peer_mmq_b = 0.0;
    double peer_fixed = 0.0;
};
/// The flat mirror of prefill::detail::PeerCand.
struct PeerCandM {
    int32_t expert = 0;
    int32_t rows = 0;
    uint64_t blob_bytes = 0;
};
/// The flat mirror of prefill::detail::PeerDecision.
struct PeerDecisionM {
    int64_t take = 0;
    double best_s = 0.0, none_s = 0.0, all_s = 0.0;
    bool reduce = false;
};

/// balance_peer_layer: the deterministic prefix of `cands` (sorted fewest-rows-first) that runs on the
/// peer card, minimising max(t_main, t_peer), with the optional peer-side reduction.
PeerDecisionM blood_balance_peer_layer(const PeerRatesM& r, bool main_is_fp4, bool peer_exclusive,
                                       int64_t cap_rows, int64_t n_main_exp, int64_t main_comp_rows,
                                       uint64_t ram_bytes, uint64_t out_row_bytes, uint64_t act_bytes,
                                       const std::vector<PeerCandM>& cands, double cpu_share = 0.0,
                                       int64_t out_cap_rows = 0);
/// analytical_peer_rates: the hardware-derived PeerRates.
PeerRatesM blood_analytical_peer_rates(double link0, double sm_hz0, double mem_bw0, double link1, double sm_hz1,
                                       double mem_bw1, bool fp4_pack, bool peer_no_fp4, int64_t n_embd,
                                       int64_t n_ff, uint64_t blob_bytes);
/// peer_pad_fp4_rows: the NVFP4 grouped-GEMM 64-row tile padding.
int64_t blood_peer_pad_fp4_rows(int64_t rows);

/// How many times the Blood Qwen4 peer-balance policy ran.
uint64_t call_count();

}  // namespace basalt::core::m258