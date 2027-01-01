// src/core/mf60_ernie55_session_host.cpp - the MF60 ERNIE55 session.cpp host lifecycle/ownership/scheduling Blood ABI
// bridge (guarded versioned ABI). Loads blood_m193.dll once, packs each mode's flat input the pure Blood
// mf60_ernie55_session_host export expects and hands the decision back. The stock ernie55 session.cpp (the ErnieSession
// class: init, init_card, set_card, hand_off, tier_reserve, prepare, max_window, window_limit, release, device_bias,
// device_mask, ensure_hist, flush_features) consumes it under BLOOD_MF60_ERNIE55_SESSION_HOST=1; a missing DLL / an ABI
// mismatch / a Blood error falls back to stock (safe). Guarded versioned ABI (MfCheckedAbi from mf39_40_checked_abi.hpp
// -- same header MF48/MF53/MF54/MF57/MF58/MF59 use): thread_local Mf60Status + atomic call_count (each thread's
// last_status is its own; a foreign-thread Blood failure doesn't mask the main thread's status; call_count is a single
// atomic, advanced only on Ok); thread registration (blood_thread_enter/leave) + both native/Blood traps
// (blood_last_trap_code / blood_cdylib_last_trap); the bridge computes the expected stock output per mode and the
// guarded ABI validates the Blood output against it (memcmp -> InvalidOutput on a forged/malformed/partial output).
// Per-mode output 8 bytes + bounded error 512 bytes.
#include "basalt/core/mf60_ernie55_session_host.hpp"
#include "basalt/core/mf60_61_host_checks.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include "mf57_59_checked_abi.hpp"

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

std::atomic<uint64_t> g_mf60_calls{0};
thread_local basalt::core::mf60::Mf60Status g_mf60_status = basalt::core::mf60::Mf60Status::Disabled;

#ifdef _WIN32
using Status=basalt::core::mf60::Mf60Status;
basalt::core::detail::Mf57To59CheckedAbi<Status> g_abi("mf60_ernie55_session_host", "mf60_ernie55_session_host_abi");
bool mf60_run(std::vector<uint8_t>& in,std::vector<uint8_t>& out,std::string&) {
    auto fail=[](Status s){g_mf60_status=s;return false;};
    if(!basalt::core::mf60::blood_mf60_enabled())return fail(Status::Disabled);
    if(in.size()<16||out.size()!=8)return fail(Status::Truncated);
    const auto mode=rd_u64(in.data(),0);
    constexpr size_t sizes[]={16,16,24,40,24,48,32};
    if(mode>=7)return fail(Status::Unsupported);
    if(in.size()!=sizes[mode])return fail(Status::Truncated);
    const uint64_t a=rd_u64(in.data(),8),b=in.size()>=24?rd_u64(in.data(),16):0,
                   c=in.size()>=32?rd_u64(in.data(),24):0,d=in.size()>=40?rd_u64(in.data(),32):0,
                   e=in.size()>=48?rd_u64(in.data(),40):0;
    uint64_t expected[4]{};
    switch(mode){
    case 0: expected[0]=a>1?2:1;break; // init_card_count: cards > 1 -> 2; else 1.
    case 1: expected[0]=a>1?1:0;break; // init_split: nc > 1 -> 1; else 0.
    case 2: if(a>INT_MAX||b==0||b>INT_MAX)return fail(Status::BloodErr); expected[0]=a<2?1:(a<1?1:(a>b?b:a));break; // max_window: spec < 2 -> 1; else clamp(spec,1,kMaxDecodeWindow).
    case 3: if(a>1||b>INT_MAX||c>INT64_MAX||d==0||d>INT_MAX)return fail(Status::BloodErr); expected[0]=a?0:(b==0?0:((b-c%b)<d?(b-c%b):0));break; // window_limit: max_window<=1 -> 0; rem=ratio-pos%ratio; return rem<kMaxDecodeWindow?rem:0.
    case 4: if(!basalt::core::mf6061::history_cap(a,b,expected[0]))return fail(Status::BloodErr); break;
    case 5: {if(a>1||b>1||c>INT64_MAX||d>INT64_MAX||e>INT_MAX)return fail(Status::BloodErr);auto diff=(c>d)?(c-d):0; expected[0]=(!a||b)?0:(diff>e?e:diff);}break; // flush_features: !drafter||feat_n<=0 -> 0; q=clamp(upto-feat_pos0,0,feat_n); if q<=0 -> 0; return q.
    case 6: if(!basalt::core::mf6061::handoff_bytes(a,b,c,expected[0]))return fail(Status::BloodErr); break;
    }
    g_mf60_status=g_abi.run(in.data(),in.size(),out.data(),out.size(),expected);
    if(g_mf60_status!=Status::Ok)return false;
    g_mf60_calls.fetch_add(1,std::memory_order_relaxed);return true;
}
#endif
}  // namespace

namespace basalt::core::mf60 {

bool blood_mf60_enabled() {
#if defined(BLOOD_MF60_ERNIE55_SESSION_HOST) && BLOOD_MF60_ERNIE55_SESSION_HOST
    const char* e=std::getenv("BLOOD_MF60_ERNIE55_SESSION_HOST");return e && std::strcmp(e,"1")==0;
#else
    return false;
#endif
}
Mf60Status last_status() { return g_mf60_status; }
uint64_t call_count() { return g_mf60_calls.load(std::memory_order_relaxed); }

int64_t blood_init_card_count_validate(uint64_t cards) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, cards);
    if (!mf60_run(in, out, err)) return 1;   // stock fallback: 1 (single -- the stock nc_ = cards > 1 ? 2 : 1).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) cards; return 1;
#endif
}

int64_t blood_init_split_validate(uint64_t nc) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, nc);
    if (!mf60_run(in, out, err)) return 0;   // stock fallback: 0 (no split -- the stock split_ = nc > 1).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) nc; return 0;
#endif
}

int64_t blood_max_window_validate(uint64_t spec, uint64_t kMaxDecodeWindow) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, spec);
    wr_u64(in.data(), 16, kMaxDecodeWindow);
    if (!mf60_run(in, out, err)) return 1;   // stock fallback: 1 (the stock max_window: spec < 2 -> 1).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) spec; (void) kMaxDecodeWindow; return 1;
#endif
}

int64_t blood_window_limit_validate(uint64_t max_window_le_1, uint64_t ratio, uint64_t pos, uint64_t kMaxDecodeWindow) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, max_window_le_1);
    wr_u64(in.data(), 16, ratio);
    wr_u64(in.data(), 24, pos);
    wr_u64(in.data(), 32, kMaxDecodeWindow);
    if (!mf60_run(in, out, err)) return 0;   // stock fallback: 0 (the stock window_limit: max_window <= 1 -> 0).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) max_window_le_1; (void) ratio; (void) pos; (void) kMaxDecodeWindow; return 0;
#endif
}

int64_t blood_ensure_hist_validate(uint64_t elems, uint64_t d_hist_cap) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, elems);
    wr_u64(in.data(), 16, d_hist_cap);
    if (!mf60_run(in, out, err)) return 0;   // stock fallback: 0 (the stock ensure_hist: elems <= d_hist_cap -> 0 (no realloc)).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) elems; (void) d_hist_cap; return 0;
#endif
}

int64_t blood_flush_features_validate(uint64_t drafter, uint64_t feat_n_le_0, uint64_t upto, uint64_t feat_pos0,
                                       uint64_t feat_n) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, drafter);
    wr_u64(in.data(), 16, feat_n_le_0);
    wr_u64(in.data(), 24, upto);
    wr_u64(in.data(), 32, feat_pos0);
    wr_u64(in.data(), 40, feat_n);
    if (!mf60_run(in, out, err)) return 0;   // stock fallback: 0 (the stock flush_features: !drafter || feat_n <= 0 -> 0 (true)).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) drafter; (void) feat_n_le_0; (void) upto; (void) feat_pos0; (void) feat_n; return 0;
#endif
}

uint64_t blood_hand_off_bytes_validate(uint64_t T, uint64_t kHcMult, uint64_t n_embd) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, T);
    wr_u64(in.data(), 16, kHcMult);
    wr_u64(in.data(), 24, n_embd);
    if (!mf60_run(in, out, err)) return 0;   // stock fallback: 0 (the caller computes stock T*kHcMult*n_embd*4).
    return rd_u64(out.data(), 0);
#else
    (void) T; (void) kHcMult; (void) n_embd; return 0;
#endif
}

}  // namespace basalt::core::mf60