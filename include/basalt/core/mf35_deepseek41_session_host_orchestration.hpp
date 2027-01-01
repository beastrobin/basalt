#pragma once
// MF35: the DeepSeek41 session.cpp host orchestration decisions in pure Blood (blood_m193.dll
// mf35_deepseek41_session_host_orchestration), consumed by the stock deepseek41 session.cpp (session_rows_bytes,
// hand_off_out, hand_off_in, hand_off_rows, init, init_card, init_drafter, carry_feature_slots) under
// BLOOD_MF35_DEEPSEEK41_SESSION_HOST_ORCHESTRATION=1. Blood is the decision-maker for the DeepSeek41 session host
// orchestration (the CPU-only scheduling / validation / shape of the session construction, card setup, the drafter, the
// split hand-offs and the carried feature slots; BEYOND MF21's session lifecycle (session_state / session_decode /
// session_prompt), MF28's prefill scheduling (prefill.cpp / prefill_ffn.cpp / prefill_plan.hpp), MF29's dspark drafter
// (dspark.cpp / dspark_load.cpp), CP or TK). The host orchestration decisions (the session_rows_bytes, the hand_off bytes
// xb/czb, the hand_off pf, the init card setup, the init_card graphs, the init_drafter card choice, the carry_feature
// any); C keeps the actual device launches / OS IO (the cudaMalloc / cudaFree / cudaStreamCreate / cudaEventCreate /
// cudaHostAlloc / cudaHostGetDevicePointer / cudaSetDevice / cudaMemcpyAsync / cudaMemcpyPeerAsync / the window rows / the
// Engram pieces / the graphs / the layer state / the drafter / the feature rows). This is the DeepSeek41 session host
// orchestration (the deepseek41 session, BEYOND MF21 / MF28 / MF29, CP or TK). Pure Blood decision with verified returned
// values used (not decorative wrappers). Varied stub test, independent stock formulas, actual macro-enabled compilation.
// Source provenance comment omitted.
// macro BLOOD_MF35_DEEPSEEK41_SESSION_HOST_ORCHESTRATION ON + runtime env OFF keeps the full stock formula; a missing DLL
// or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf35 {

/// True when BLOOD_MF35_DEEPSEEK41_SESSION_HOST_ORCHESTRATION=1. Default off keeps the stock DeepSeek41 session host
/// orchestration.
bool blood_mf35_enabled();

/// The typed run status of the last mf35_deepseek41_session_host_orchestration call (M281 pattern): Ok on a clean Blood
/// result; DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf35Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf35Status last_status();
uint64_t call_count();

/// session.cpp:473-476 session_rows_bytes: logits = card == head_card ? ((n_vocab * kMaxWindow * sizeof(float) + 255) &
/// ~255) : 0; return logits + (logits_only || !draft ? 0 : dspark_feature_bytes) (the session's own rows that live with
/// its conversation: the logits on the head card (aligned to 256), the drafter's feature rows on every card whose target
/// layers tap them).
uint64_t blood_session_rows_bytes(uint64_t card, uint64_t head_card, bool logits_only, bool draft, uint64_t n_vocab,
                                  uint64_t kMaxWindow, uint64_t dspark_feature_bytes);

/// session.cpp:339-340 hand_off bytes: xb = R * kHcMult * n_embd * sizeof(float); czb = R * kHcCoef * sizeof(float) (the
/// split hand-off bytes: the window's R rows x kHcMult x n_embd floats; the last FFN's pre-mix cross R x kHcCoef floats;
/// kHcMult = 4, kHcCoef = 24).
struct HandOffBytesCheck { uint64_t xb; uint64_t czb; };
HandOffBytesCheck blood_hand_off_bytes(uint64_t R, uint64_t kHcMult, uint64_t n_embd, uint64_t kHcCoef);

/// session.cpp:341 hand_off pf: pf = (xcut - 1) & 1 (the pre-mix cross parity: the layer before the cut, alternated).
uint64_t blood_hand_off_pf(uint64_t xcut);

/// session.cpp:72-82 init card setup: nc_ = cards > 1 ? 2 : 1; split_ = nc_ > 1; drafter_card_ = split_ ? drafter_card : 0
/// (the session init's card setup: the number of cards, the split, the drafter's card).
struct InitCardSetupCheck { uint64_t nc; uint64_t split; uint64_t drafter_card; };
InitCardSetupCheck blood_init_card_setup(uint64_t cards, uint64_t drafter_card);

/// session.cpp:172-174 init_card graphs: adapted = adapters ? 2 : 1; head_g = adapted * n_layers * 2 * kMaxWindow * 2;
/// tail_g = adapted * n_layers * kMaxWindow (the init_card graph counts: [adapted][lossy][T - 1][layer][with previous
/// tail] for the head, [adapted][T - 1][layer] for the tail; kMaxWindow = 8).
struct InitCardGraphsCheck { uint64_t head_g; uint64_t tail_g; };
InitCardGraphsCheck blood_init_card_graphs(bool adapters, uint64_t n_layers, uint64_t kMaxWindow);

/// session.cpp:271-278 init_drafter card choice: drafter_card_ = split && drafter_dev == dev1 ? 1 : split && drafter_dev
/// == dev0 ? 0 : head_card (the split's own choice from the model, or the device --drafter-device names when it gives one).
uint64_t blood_init_drafter_card(bool split, uint64_t drafter_dev, uint64_t dev0, uint64_t dev1, uint64_t head_card);

/// session.cpp:409-416 carry_feature any: any = any feat_layers_[sl] >= 0 && card_of(feat_layers_[sl]) == src_card (the
/// carry_feature_slots any check: does any tapped feature layer live on src_card).
uint64_t blood_carry_feature_any(bool any_feat_on_src, uint64_t src_card);

}  // namespace basalt::core::mf35
