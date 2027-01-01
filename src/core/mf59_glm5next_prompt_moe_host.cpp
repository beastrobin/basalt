// src/core/mf59_glm5next_prompt_moe_host.cpp - the MF59 GLM5Next prompt_moe.cpp host lifecycle/scheduling/dispatch Blood
// ABI bridge (guarded versioned ABI). Loads blood_m193.dll once, packs each mode's flat input the pure Blood
// mf59_glm5next_prompt_moe_host export expects and hands the decision back. The stock glm5next prompt_moe.cpp (the
// PromptMoe class: prompt_stage_stride, prompt_moe_usable, prompt_moe_fixed_bytes, rows_for, group_pairs, routed
// dispatch, ring slot) consumes it under BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST=1; a missing DLL / an ABI mismatch / a Blood
// error falls back to stock (safe). Guarded versioned ABI (Mf57To59CheckedAbi from mf57_59_checked_abi.hpp -- same header
// MF48/MF53/MF54/MF57/MF58 use): thread_local Mf59Status + atomic call_count (each thread's last_status is its own; a
// foreign-thread Blood failure doesn't mask the main thread's status; call_count is a single atomic, advanced only on
// Ok); thread registration (blood_thread_enter/leave) + both native/Blood traps (blood_last_trap_code /
// blood_cdylib_last_trap); the bridge computes the expected stock output per mode and the guarded ABI validates the Blood
// output against it (memcmp -> InvalidOutput on a forged/malformed/partial output). Per-mode output 8 bytes + bounded
// error 512 bytes.
#include "basalt/core/mf59_glm5next_prompt_moe_host.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include "mf57_59_checked_abi.hpp"
#include "basalt/core/mf59_checked_math.hpp"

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

std::atomic<uint64_t> g_mf59_calls{0};
thread_local basalt::core::mf59::Mf59Status g_mf59_status = basalt::core::mf59::Mf59Status::Disabled;

#ifdef _WIN32
using Status=basalt::core::mf59::Mf59Status;
basalt::core::detail::Mf57To59CheckedAbi<Status> g_abi("mf59_glm5next_prompt_moe_host","mf59_glm5next_prompt_moe_host_abi");
bool mf59_run(std::vector<uint8_t>& in,std::vector<uint8_t>& out,std::string&) {
    auto fail=[](Status s){g_mf59_status=s;return false;};
    if(!basalt::core::mf59::blood_mf59_enabled())return fail(Status::Disabled);
    if(in.size()<16||out.size()!=8)return fail(Status::Truncated);
    const auto mode=rd_u64(in.data(),0);
    constexpr size_t sizes[]={24,56,48,32,24,24,16};
    if(mode>=7)return fail(Status::Unsupported);
    if(in.size()!=sizes[mode])return fail(Status::Truncated);
    const uint64_t a=rd_u64(in.data(),8),b=in.size()>=16?rd_u64(in.data(),16):0,
                   c=in.size()>=24?rd_u64(in.data(),24):0,d=in.size()>=32?rd_u64(in.data(),32):0,
                   e=in.size()>=40?rd_u64(in.data(),40):0,f=in.size()>=48?rd_u64(in.data(),48):0;
    uint64_t expected[4]{};
    namespace math=basalt::core::mf59::checked;
    switch(mode){
    case 0: if(!math::stride(a,b,expected[0]))return fail(Status::InvalidOutput);break; // prompt_stage_stride: blob ? (blob+unit-1)/unit*unit : 0.
    case 1: expected[0]=(a&&b&&c&&d&&e&&f)?1:0;break; // prompt_moe_usable: built&&any&&fits&&up_type_match&&up_off_match&&n_used_le_max -> 1; else 0.
    case 2: if(a && !math::fixed(b,c,d,e,expected[0]))return fail(Status::InvalidOutput);break; // prompt_moe_fixed_bytes: usable -> kPromptStages*(stage+256+(kPromptStageExperts+1)*4+256+ptrs); else 0.
    case 3: if(!math::rows(a,b,c,expected[0]))return fail(Status::InvalidOutput);break; // prompt_moe_rows: P*n_embd, P=T*n_used.
    case 4: expected[0]=(b>a)?a:b;break; // group_pairs: valid_count capped at P.
    case 5: expected[0]=(a&&b)?1:0;break; // routed_dispatch: T<=cap_ && ids[p]<NE -> 1; else 0.
    case 6: expected[0]=a&1;break; // ring_slot: il & 1.
    }
    g_mf59_status=g_abi.run(in.data(),in.size(),out.data(),out.size(),expected);
#ifdef MF59_DEBUG
    if(mode>=2)printf("MF59_DEBUG mode=%llu blood_out=%llu expected=%llu status=%d\n",(unsigned long long)mode,(unsigned long long)rd_u64(out.data(),0),(unsigned long long)expected[0],(int)g_mf59_status);
#endif
    if(g_mf59_status!=Status::Ok)return false;
    g_mf59_calls.fetch_add(1,std::memory_order_relaxed);return true;
}
#endif
}  // namespace

namespace basalt::core::mf59 {

bool blood_mf59_enabled() {
#if defined(BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST) && BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST
    const char* e=std::getenv("BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST");return e && std::strcmp(e,"1")==0;
#else
    return false;
#endif
}
Mf59Status last_status() { return g_mf59_status; }
uint64_t call_count() { return g_mf59_calls.load(std::memory_order_relaxed); }

uint64_t blood_prompt_stage_stride_validate(uint64_t unit, uint64_t blob) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, unit);
    wr_u64(in.data(), 16, blob);
    if (!mf59_run(in, out, err)) return 0;   // stock fallback: 0 (the stock prompt_stage_stride returns 0 if blob == 0).
    return rd_u64(out.data(), 0);
#else
    (void) unit; (void) blob; return 0;
#endif
}

int64_t blood_prompt_moe_usable_validate(uint64_t built, uint64_t any, uint64_t fits, uint64_t up_type_match,
                                          uint64_t up_off_match, uint64_t n_used_le_max) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, built);
    wr_u64(in.data(), 16, any);
    wr_u64(in.data(), 24, fits);
    wr_u64(in.data(), 32, up_type_match);
    wr_u64(in.data(), 40, up_off_match);
    wr_u64(in.data(), 48, n_used_le_max);
    if (!mf59_run(in, out, err)) return 0;   // stock fallback: 0 (not usable -- the stock prompt_moe_usable returns false if !built).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) built; (void) any; (void) fits; (void) up_type_match; (void) up_off_match; (void) n_used_le_max; return 0;
#endif
}

uint64_t blood_prompt_moe_fixed_bytes_validate(uint64_t usable, uint64_t stage, uint64_t ptrs, uint64_t kPromptStages,
                                                uint64_t kPromptStageExperts) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, usable);
    wr_u64(in.data(), 16, stage);
    wr_u64(in.data(), 24, ptrs);
    wr_u64(in.data(), 32, kPromptStages);
    wr_u64(in.data(), 40, kPromptStageExperts);
    if (!mf59_run(in, out, err)) return 0;   // stock fallback: 0 (the stock prompt_moe_fixed_bytes returns 0 if !usable).
    return rd_u64(out.data(), 0);
#else
    (void) usable; (void) stage; (void) ptrs; (void) kPromptStages; (void) kPromptStageExperts; return 0;
#endif
}

uint64_t blood_prompt_moe_rows_validate(uint64_t T, uint64_t n_used, uint64_t n_embd) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, T);
    wr_u64(in.data(), 16, n_used);
    wr_u64(in.data(), 24, n_embd);
    if (!mf59_run(in, out, err)) return 0;   // stock fallback: 0 (the caller computes stock P*n_embd).
    return rd_u64(out.data(), 0);
#else
    (void) T; (void) n_used; (void) n_embd; return 0;
#endif
}

uint64_t blood_group_pairs_validate(uint64_t P, uint64_t valid_count) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, P);
    wr_u64(in.data(), 16, valid_count);
    if (!mf59_run(in, out, err)) return 0;   // stock fallback: 0 (the stock group_pairs: valid_count capped at P).
    return rd_u64(out.data(), 0);
#else
    (void) P; (void) valid_count; return 0;
#endif
}

int64_t blood_routed_dispatch_validate(uint64_t T_le_cap, uint64_t ids_max_lt_NE) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, T_le_cap);
    wr_u64(in.data(), 16, ids_max_lt_NE);
    if (!mf59_run(in, out, err)) return 1;   // stock fallback: 1 (ok -- the stock routed dispatch: T <= cap_ && ids[p] < NE -> ok).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) T_le_cap; (void) ids_max_lt_NE; return 1;
#endif
}

uint64_t blood_ring_slot_validate(uint64_t il) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, il);
    if (!mf59_run(in, out, err)) return 0;   // stock fallback: 0 (the stock ring_slot: il & 1).
    return rd_u64(out.data(), 0);
#else
    (void) il; return 0;
#endif
}

}  // namespace basalt::core::mf59