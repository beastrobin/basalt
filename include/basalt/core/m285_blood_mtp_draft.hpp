#pragma once
// M285: the Qwen4 MTP draft subsystem's host planning in pure Blood (blood_m193.dll m285_mtp_draft),
// consumed by the stock prefill/draft_kv.cpp + decode/mtp/slots.cpp under BLOOD_M285_MTP_DRAFT=1. Blood
// plans the host decisions from the explicit current state; C keeps the CUDA memcpy / memset / graph
// launches / stream syncs, enter_view / flush / note_cells / ctx_note, the threshold rules, capture_cond /
// capture_step, slot_pass / chain_on_steps / draft_seq and the pass buffers.
#include <cstdint>

namespace basalt::core::m285 {

/// True when BLOOD_M285_MTP_DRAFT=1. Default off keeps the stock C++ planning.
bool blood_mtp_draft_enabled();

/// mode 0: the draft KV store's host planning (guards / window / Q8_0 / per-row / batch B / boundaries /
/// wrote range). state: 0 go, 1 nothing to write (the window is past the cells), -1 refuse.
struct DraftKvPlanM {
    bool ok = false;
    int64_t state = 0;
    uint64_t r0 = 0, q8 = 0, per_row = 0, B = 0, batches = 0, wrote_lo = 0, wrote_hi = 0;
    uint64_t batch_b0[64] = {0}, batch_nb[64] = {0};
};
DraftKvPlanM blood_draft_kv_plan(uint64_t n, bool g_null, bool region_null, uint64_t kv_mode, bool kv_hybrid,
                                 bool device_mismatch, uint64_t first_needed, uint64_t cell0, uint64_t Nn,
                                 uint64_t HCN, uint64_t LR, uint64_t HC, uint64_t KV, uint64_t hc,
                                 bool mmq_built, bool fits_Nn, bool fits_KV, uint64_t region_bytes,
                                 uint64_t n_slots, uint64_t page_size, uint64_t q8_bytes_hcNn);

/// mode 1: the slot pass's validity (window low bound / per-slot checks / duplicate ids / chain rule /
/// slot count / pass arena). bucket: the stock pass_count_ failure bucket (0 none, 2 layer/arena, 3
/// per-slot, 4 chains, 5 slot count).
struct SlotsOkM {
    bool ok = false;
    uint64_t ok_flag = 0, bucket = 0;
    uint64_t lo[64] = {0};
};
SlotsOkM blood_slots_ok(uint64_t n, bool dead, bool layer_path, uint64_t max_t, uint64_t seg_max_t,
                        uint64_t max_drafts, uint64_t chain_max, uint64_t pass_slots, bool pass_arena_null,
                        bool rule_on_half, const int32_t* ids, const int64_t* T, const int64_t* a,
                        const int64_t* p, const int64_t* cap, const uint64_t* in_place,
                        const uint64_t* work_holds, const uint64_t* view_ok, const int64_t* kept_end,
                        const int64_t* pend_cell0);

/// mode 2: the chain threshold rule + each slot's step cap.
struct ChainsPlanM { bool ok = false; uint64_t chains_ok = 0, max_steps = 0; uint64_t cap_of[64] = {0}; };
ChainsPlanM blood_chains_plan(uint64_t n, uint64_t max_t, uint64_t max_drafts, uint64_t chain_max,
                              bool rule_on_half, const int64_t* cap);

/// mode 3: the round state's put-back (same-state compare / context refill / page table view switch).
struct RoundStateM {
    bool ok = false;
    uint64_t same = 0, memset_needed = 0, page_table_view = 0, new_view = 0, new_cur = 0, new_n_xused = 0,
            new_tier = 0;
};
RoundStateM blood_round_state(uint64_t view, uint64_t cur, uint64_t dirty_lo, uint64_t dirty_hi,
                              uint64_t store_hi, uint64_t store_lo, uint64_t pend_tok, uint64_t pend_cell0,
                              uint64_t n_xused, uint64_t tier, uint64_t tier2_recent, uint64_t rounds,
                              uint64_t r_view, uint64_t r_cur, uint64_t r_dirty_lo, uint64_t r_dirty_hi,
                              uint64_t r_store_hi, uint64_t r_store_lo, uint64_t r_pend_tok,
                              uint64_t r_pend_cell0, uint64_t r_n_xused, uint64_t r_tier,
                              uint64_t r_tier2_recent, uint64_t r_rounds);

/// How many times the Blood MTP draft planning ran successfully (success-only count).
uint64_t call_count();

}  // namespace basalt::core::m285