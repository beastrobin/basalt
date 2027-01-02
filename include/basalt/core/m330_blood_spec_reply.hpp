// include/basalt/core/m330_blood_spec_reply.hpp - the M330 / B27-SpecReplyOwner spec-window reply
// decision Blood bridge. The pure Blood m330_spec_reply export (blood_m193.dll) decides one Qwen4
// serial speculative-decode window's reply arithmetic (M99: the accepted-draft count, emit/keep,
// EOS, the remaining-token cap) exactly as bb88_spec_window_reply does; the C++ mailbox loop
// consumes it under BLOOD_M330_SPEC_REPLY=1 only when it is exactly the native decision.
//
// Opt-in: BLOOD_M330_SPEC_REPLY=1. Default off keeps the native bb88_spec_window_reply computation.
// A missing DLL, a Blood error or a mismatched decision leaves ok = false so the consumer keeps the
// native decision (safe fallback). Success-only count.
#pragma once

#include <cstdint>

namespace basalt::core::m330 {

// one window's decision: emit = the picks the window sends (outv[0..emit-1]); eos = the last emitted
// token is an end token; ends = the reply ends in this window; keep = the rows the session keeps;
// accepted = the accepted drafts (tree_acc, or the leading-match count).
struct SpecReplyM {
    bool ok = false;
    int64_t emit = 0;
    bool eos = false;
    bool ends = false;
    int64_t keep = 0;
    int64_t accepted = 0;
};

bool blood_spec_reply_enabled();
uint64_t call_count();

SpecReplyM blood_spec_reply(const int32_t* window, const int32_t* outv, int Tw, int tree_acc,
                            int64_t produced, int64_t max_new, const int64_t* eos_ids, int eos_n);

}  // namespace basalt::core::m330