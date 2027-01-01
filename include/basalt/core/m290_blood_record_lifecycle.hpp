#pragma once
// M290: the Qwen4 verify record lifecycle's host planning in pure Blood (blood_m193.dll
// m290_record_lifecycle), consumed by the stock decode/verify/record*.cpp under
// BLOOD_M290_RECORD_LIFECYCLE=1. Blood plans the host lifecycle decisions from the explicit current
// state; C keeps the CUDA kernels / launches / events / streams / device buffers and the record buffers.
#include <cstdint>

namespace basalt::core::m290 {

/// True when BLOOD_M290_RECORD_LIFECYCLE=1. Default off keeps the stock C++ lifecycle.
bool blood_record_lifecycle_enabled();

/// mode 0: the run() lifecycle - the fuse_head_gr decision, the per-layer post / pre order + counts, the
/// lz_open join, the layer split's earlier-stage hand-off (the residual / bias / injection copies + the
/// next stage's signal flag), the df_taps_event decision + the terminal (head vs hand-off).
struct RunLifecyclePlanM {
    bool ok = false;
    uint64_t fuse_head_gr = 0, post_count = 0, pre_count = 0, lz_join = 0, handoff = 0, copy_R = 0, copy_bo = 0,
            copy_inj2 = 0, signal_flag = 0, df_taps = 0, terminal = 0;
};
RunLifecyclePlanM blood_run_lifecycle_plan(uint64_t T, uint64_t n_layers, uint64_t lb, uint64_t le,
                                           bool head_loaded, bool tp_head_w, bool steered_last, bool lz_open,
                                           bool batch_rec, bool has_next, bool next_m_flag, bool df_taps_event,
                                           bool df_layers_empty, bool df_layers_has_last, bool cs_is_main,
                                           uint64_t HC, uint64_t N);

/// mode 1: the per-layer state index mapping (a QSA layer -> qsa_idx, else gdn_idx, each numbered
/// separately) + gdn_first (the stage's first GDN index) + the lazy GDN decision.
struct LayerMappingPlanM {
    bool ok = false;
    int64_t gdn_first = -1;
    uint64_t lazy = 0;
    int64_t gdn_idx[128] = {0};
    int64_t qsa_idx[128] = {0};
};
LayerMappingPlanM blood_layer_mapping_plan(uint64_t n_layers, uint64_t lb, uint64_t le, bool lazy_on,
                                           bool batch_rec, bool cs_is_main, bool dm, const uint64_t* is_qsa);

/// mode 2: the window's dispatch selection - the fused hc read (dec_hc), the programmatic dependent
/// launch (pdl / pdl2), the adapted window + the device-planned tail (dm).
struct DispatchPlanM {
    bool ok = false;
    uint64_t dec_hc = 0, pdl = 0, pdl2 = 0, adapted = 0, dm = 0;
};
DispatchPlanM blood_dispatch_plan(bool hc_fused_supported, bool dense, bool shape_flash, bool shape_a3b,
                                  bool pdl_rec, bool prof_on, bool pdl2_requested, bool batch_rec,
                                  uint64_t adapted_flag, uint64_t adapter_ge0, bool tail_on, uint64_t T,
                                  uint64_t dm_rows, bool batch_tail);

/// How many times the Blood record lifecycle planning ran successfully (success-only count).
uint64_t call_count();

}  // namespace basalt::core::m290