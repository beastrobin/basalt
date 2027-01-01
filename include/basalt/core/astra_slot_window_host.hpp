#pragma once
// Astra P1 (M320): the qwen4exp batch.cpp window assembly + result adjudication in pure Blood (blood_m193.dll
// astra_slot_window_host), consumed by Engine::slot_windows / slot_windows_s0 / slot_windows_s1 under
// BLOOD_ASTRA_SLOT_WINDOW=1. Blood is the decision-maker for the host-only window assembly + result adjudication: the
// segment / cumulative-row validation against kVerifyMaxT (256), the slots / lens / pos / tok assembly + the per-slot
// r0 / rows / pos0 / own / reading_win, the draft reuse decision (the sampling conditions, the bank, the position,
// the anchor, the length, the per-token match), the penalty-history matrix (left-padded -1 at the widest history
// width), the per-row adapter expansion (non-piped), and the S0 / S1 different revoke / failed order adjudication. C++
// keeps the actual data / device copies (the penalty-history cudaMemcpyHostToDevice) and the executor
// (run_slot_segs_one / fold_revoke_window / zero_doorbell / measure_link / commit_settle / finish_loan_return /
// df_rings / set_slot_sampling / set_batch_history / the dflash2 device pointers / clear_drawn). Coordinate with TK
// (the expert cache slot layout / the dflash2 device pointers stay C++); M292 untouched (OFF both arms). Typed
// fallback: a missing DLL / a Blood error / a typed unsupported falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::astra {

/// True when BLOOD_ASTRA_SLOT_WINDOW=1. Default off keeps the stock batch.cpp window assembly + adjudication.
bool blood_m320_enabled();

/// The typed run status of the last astra_slot_window_host call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class M320Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
M320Status last_status();
uint64_t call_count();

/// One DecodeRequest's host-only window inputs (the C++ consumer packs these from the stock DecodeRequest + the
/// session's sampling params).
struct ReqInput {
    int64_t n_tokens = 0;
    int64_t pos = 0;
    bool drawn_drafts = false;
    int64_t history_len = 0;
    bool has_history = false;
    bool sp_draw_drafts = false;   // SamplerParams.draw_drafts (the session's sampling for this request)
    bool sp_greedy = false;        // SamplerParams.greedy
    bool sp_temperature_positive = false;   // SamplerParams.temperature > 0
    std::vector<int32_t> tokens;          // n_tokens
    std::vector<int32_t> history;         // n_tokens * history_len (if has_history)
};

/// One slot's host-only window inputs (the stock Session's drawn state + b_ + n_dr_ + dr_ + adapter_of).
struct SlotInput {
    int64_t b = 0;
    bool drawn_valid = false;
    int64_t drawn_pos = 0;
    int64_t drawn_anchor = 0;
    int64_t drawn_n = 0;
    int64_t drawn_bank = 0;
    int64_t n_dr = 0;
    std::vector<int32_t> dr;     // n_dr
    int64_t adapter_of = -1;     // adapter_of(slot) (-1 if none)
};

/// The Blood window assembly result (mode 0).
struct WindowAssembly {
    int code = 0;            // 0 ok / 1 n segments error / 2 rows error
    int64_t R = 0;
    int64_t pen_h = 0;
    int64_t draft_top_k = 0;
    int64_t reuse_count = 0;
    bool row_adapter_active = false;
    std::vector<int32_t> slots, lens, n_drawn;   // n each
    std::vector<int64_t> pos;                     // n
    std::vector<int32_t> tok;                     // R
    std::vector<int32_t> penalty;                 // R * pen_h (if pen_h > 0), left-padded -1
    std::vector<int32_t> row_adapter;             // R (if row_adapter_active)
};

/// The Blood S0 / S1 result adjudication (mode 1).
struct Adjudication {
    bool final_ok = false;
    int fail_code = 0;       // 0 none / 1 drive.d.fail
    bool fold_revoke = false;
    bool windows_increment = false;
};

WindowAssembly blood_window_assemble(int n, int mr, bool df_on, bool pipe_batch_on, bool draw_scale_positive,
                                     bool piped, bool experts, int64_t chain, int64_t top_k,
                                     const std::vector<ReqInput>& reqs, const std::vector<SlotInput>& slots);
Adjudication blood_adjudicate(bool s0_ok, bool s1_ok, bool piped, bool zdb0, bool zdb1, bool drive_failed,
                              bool drive_fail_present, bool loan_return_active);

}  // namespace basalt::core::astra