#pragma once
// M264: the Qwen4exp (production Qwen4) prefill staging / MMQ / STQ / scratch-sizing host planning in
// pure Blood (blood_m193.dll m264_qwen4_stage_plan), consumed by the stock prefill::detail
// (src/models/qwen4exp/prefill/layout.cpp + staging.hpp) under BLOOD_M264_QWEN4_STAGE_PLAN=1. Blood is
// the decision-maker for the MMQ plan, the STQ bounds, the staging pool sizes, the GDN / hyper-connection /
// QSA / MoE scratch take sequences, the MoE buffer sizes, the FP4 sizing and the output bytes; C keeps
// the actual CUDA handles, the device memory and the kernel sizing functions' internals.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m264 {

/// True when BLOOD_M264_QWEN4_STAGE_PLAN=1. Default off keeps the stock staging / scratch policy.
bool blood_qwen4_stage_plan_enabled();
bool dll_ok();   // M278: the blood_m193.dll health (the consumer gates on enabled() && dll_ok())
// M281: the typed run status - a blood_ call that returns the zero default is NOT necessarily a valid
// plan: the dll may have failed to load (DllFail), the blood plan may have returned rc!=0 (BloodErr),
// the output buffer may be too short for the mode (Truncated), or the dispatch may have thrown (Exc).
// Only Ok means the blood plan is real (and a fits==0 / refused result under Ok is a REAL business
// decision - an overcommit / uneven interleave - NOT an infra failure to swallow into stock).
enum class M264Status { Ok = 0, DllFail = 1, BloodErr = 2, Truncated = 3, Exc = 4 };
M264Status m264_last_status();   // the status of the most recent m264 dispatch on this thread
// M281 test seam: a direct run with caller-controlled in/out/expect_out, exposing the typed status.
bool run_raw(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out = 0);

/// The flat mirror of prefill::detail::MoeBufs.
struct MoeBufsM { uint64_t gu = 0, h = 0, xq = 0, hq = 0; };
/// The flat mirror of the FP4 sizing (fp4_x_bytes / fp4_h_bytes / group_rows_cap / dm_floats).
struct Fp4SizingM { uint64_t fp4_x = 0, fp4_h = 0, gr = 0, dm = 0; };
/// The flat mirror of the take_stage staging pool sizes.
struct StageM { uint64_t k_bytes = 0, v_bytes = 0, k_scale = 0, v_scale = 0; };
/// Stager host planning (ring_bytes / claim encode+decode / buf index).
struct StagerPlanM {
    uint64_t ring_bytes = 0;
    uint64_t claim = 0;
    uint64_t buf_index = 0;
    uint64_t dec_gen = 0;
    uint64_t dec_n = 0;
    uint64_t dec_j = 0;
};

uint64_t blood_gdn_set_bytes(uint64_t T, uint64_t C, uint64_t ZV, uint64_t HV, bool norm_rows, uint64_t gdn_work);
uint64_t blood_hc_set_bytes(uint64_t T, uint64_t LR, uint64_t D, uint64_t N, bool hc_bf16, uint64_t moe_bytes);
uint64_t blood_qsa_set_bytes(uint64_t T, uint64_t cap, uint64_t max_blocks, uint64_t sel_batch, uint64_t attn_batch,
                             uint64_t ZV, uint64_t IDXD, uint64_t IDXQ, bool bf, uint64_t qsa_attn, uint64_t qsa_decode);
uint64_t blood_moe_set_bytes(uint64_t T, uint64_t n_expert, uint64_t K, uint64_t N, uint64_t FF, uint64_t SFF,
                             bool mp_fallback, bool mp_any, bool mp_mx8_any, uint64_t mb_gu, uint64_t mb_h,
                             uint64_t mb_xq, uint64_t mb_hq, uint64_t dm_floats);
MoeBufsM blood_moe_bufs(uint64_t T, uint64_t n_expert, uint64_t K, uint64_t N, uint64_t FF, bool fused,
                        bool fp4_fused, bool fp4_every, bool fp4_pack, uint64_t mmq_q8_N, uint64_t mmq_q8_FF,
                        uint64_t fp4_x, uint64_t fp4_h, uint64_t fused_group, uint64_t fused_act,
                        int64_t stream_all_min, uint64_t gr, uint64_t fp4_a4_TK_ne, uint64_t fp4_scale_TK_ne,
                        uint64_t act_bytes_T_N);
Fp4SizingM blood_fp4_sizing(uint64_t T, uint64_t N, uint64_t FF, uint64_t K, bool fp4_every, bool fp4_fused,
                            bool tma_fits, int64_t stream_all_min, uint64_t fp4_token, uint64_t fp4_a4_gr,
                            uint64_t fp4_scale_gr, uint64_t fp4_a4_TK);
StageM blood_take_stage(uint64_t rows, uint64_t head_dim, uint64_t kv_mode, uint64_t flags, uint64_t k8v5_key,
                        uint64_t k8v5_val, uint64_t q4_bph);
/// Stager host planning: blob_bytes / kRing / gen / n / next / j / cur -> ring_bytes / claim / buf_index / decode.
StagerPlanM blood_stager_plan(uint64_t blob_bytes, uint64_t k_ring, uint64_t gen, uint64_t n, uint64_t next,
                              uint64_t j, uint64_t cur);
uint64_t blood_output_bytes(uint64_t T, uint64_t N, bool tp, bool mp_any, bool mp_mx8_any, uint64_t gu_max,
                            uint64_t d_max);
/// Raw mode 0 (mmq_plan) / mode 1 (stq_scan) execution over flat buffers.
void blood_mmq_plan_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out);
void blood_stq_scan_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out);
/// align_up(v, 256).
uint64_t m264_al256_ref(uint64_t v);

/// How many times the Blood Qwen4 stage-plan policy ran.
uint64_t call_count();

}  // namespace basalt::core::m264