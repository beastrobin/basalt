// src/core/mf39_mistral5_work_layout_batch_scratch_prompt_routing.cpp - the MF39 Mistral5 host session work_layout / batch
// scratch / prompt routing lifecycle Blood ABI bridge. Loads blood_m193.dll once, packs each mode's flat input the pure Blood
// mf39_mistral5_work_layout_batch_scratch_prompt_routing export expects and hands the decision back. The stock mistral5
// session.cpp (lay_draft_own, fixed_bytes, batch_bytes) + prompt_routed.cpp (routed_pays, stage_of, take_open) consume it
// under BLOOD_MF39_MISTRAL5_WORK_LAYOUT_BATCH_SCRATCH_PROMPT_ROUTING=1; a missing DLL or a Blood error falls back to stock
// (safe).
#include "basalt/core/mf39_mistral5_work_layout_batch_scratch_prompt_routing.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include "mf39_40_checked_abi.hpp"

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

std::atomic<uint64_t> g_mf39_calls{0};
thread_local basalt::core::mf39::Mf39Status g_mf39_status = basalt::core::mf39::Mf39Status::Disabled;

#ifdef _WIN32
using Status = basalt::core::mf39::Mf39Status;
basalt::core::detail::MfCheckedAbi<Status> g_abi("mf39_mistral5_work_layout_batch_scratch_prompt_routing");
bool mf39_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string&) {
    using namespace basalt::core::detail;
    auto fail=[](Status status) { g_mf39_status=status; return false; };
    if (!basalt::core::mf39::blood_mf39_enabled()) return fail(Status::Disabled);
    if (in.size()<8) return fail(Status::Truncated);
    uint64_t expected[4]{}, a=0,b=0,c=0,d=0,t=0,u=0;
    const auto mode=rd_u64(in.data(),0);
    constexpr size_t inputs[]={24,32,24,16,40,32,56};
    constexpr size_t outputs[]={16,8,8,8,8,8,8};
    if (mode>=7) return fail(Status::Unsupported);
    if (in.size()!=inputs[mode] || out.size()!=outputs[mode]) return fail(Status::Truncated);
    a=rd_u64(in.data(),8);
    if(in.size()>=24)b=rd_u64(in.data(),16);
    if(in.size()>=32)c=rd_u64(in.data(),24);
    if(in.size()>=40)d=rd_u64(in.data(),32);
    switch(mode) {
    case 0:
        if(!mul(a,b,t)||!mul(t,4,expected[0])||!mul(a,2,t)||!add(t,1,u)||!mul(u,4,expected[1])) return fail(Status::Unsupported);
        break;
    case 1:
        if(!add(a,b?c:0,expected[0])) return fail(Status::Unsupported);
        break;
    case 2:
        if(!mul(a,b,t)||!mul(t,4,expected[0])) return fail(Status::Unsupported);
        break;
    case 3: expected[0]=a?(256ull<<20):0; break;
    case 4: expected[0]=a>=1 && a<=b && c && d; break;
    case 5: expected[0]=c?(uint64_t)std::min((int64_t)a,(int64_t)b):a; break;
    case 6: {
        const auto chunk=rd_u64(in.data(),40), pays=rd_u64(in.data(),48);
        expected[0]=!a || (!b && ((int64_t)c>=0 || d)) || (a && chunk && pays);
        break;
    }
    }
    g_mf39_status=g_abi.run(in.data(),in.size(),out.data(),out.size(),expected);
    if(g_mf39_status!=Status::Ok) return false;
    g_mf39_calls.fetch_add(1,std::memory_order_relaxed);
    return true;
}
#endif
}  // namespace

namespace basalt::core::mf39 {

bool blood_mf39_enabled() {
#if defined(BLOOD_MF39_MISTRAL5_WORK_LAYOUT_BATCH_SCRATCH_PROMPT_ROUTING) && BLOOD_MF39_MISTRAL5_WORK_LAYOUT_BATCH_SCRATCH_PROMPT_ROUTING
    const char* e = std::getenv("BLOOD_MF39_MISTRAL5_WORK_LAYOUT_BATCH_SCRATCH_PROMPT_ROUTING");
    return e && std::strcmp(e,"1")==0;
#else
    return false;
#endif
}
Mf39Status last_status() { return g_mf39_status; }
uint64_t call_count() { return g_mf39_calls.load(std::memory_order_relaxed); }

uint64_t blood_lay_draft_own_lp_bytes(uint64_t kMaxDrafts, uint64_t kLogprobStride) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, kMaxDrafts);
    wr_u64(in.data(), 16, kLogprobStride);
    if (!mf39_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) kMaxDrafts; (void) kLogprobStride; g_mf39_status=basalt::core::mf39::Mf39Status::DllFail; return 0;
#endif
}

uint64_t blood_lay_draft_own_io_bytes(uint64_t kMaxDrafts, uint64_t kLogprobStride) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, kMaxDrafts);
    wr_u64(in.data(), 16, kLogprobStride);
    if (!mf39_run(in, out, err)) return 0;
    return rd_u64(out.data(), 8);
#else
    (void) kMaxDrafts; (void) kLogprobStride; g_mf39_status=basalt::core::mf39::Mf39Status::DllFail; return 0;
#endif
}

uint64_t blood_fixed_bytes_total(uint64_t lay_own_bytes, uint64_t mtp, uint64_t lay_draft_own_bytes_val) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, lay_own_bytes);
    wr_u64(in.data(), 16, mtp);
    wr_u64(in.data(), 24, lay_draft_own_bytes_val);
    if (!mf39_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) lay_own_bytes; (void) mtp; (void) lay_draft_own_bytes_val; g_mf39_status=basalt::core::mf39::Mf39Status::DllFail; return 0;
#endif
}

uint64_t blood_batch_logits_bytes(uint64_t rows, uint64_t n_vocab) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, rows);
    wr_u64(in.data(), 16, n_vocab);
    if (!mf39_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) rows; (void) n_vocab; g_mf39_status=basalt::core::mf39::Mf39Status::DllFail; return 0;
#endif
}

uint64_t blood_batch_graphs_margin(uint64_t rows_positive) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, rows_positive);
    if (!mf39_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) rows_positive; g_mf39_status=basalt::core::mf39::Mf39Status::DllFail; return 0;
#endif
}

uint64_t blood_routed_pays_validate(uint64_t rows, uint64_t kMaxChunk, uint64_t acts_, uint64_t routed_fits) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, rows);
    wr_u64(in.data(), 16, kMaxChunk);
    wr_u64(in.data(), 24, acts_);
    wr_u64(in.data(), 32, routed_fits);
    if (!mf39_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) rows; (void) kMaxChunk; (void) acts_; (void) routed_fits; g_mf39_status=basalt::core::mf39::Mf39Status::DllFail; return 0;
#endif
}

uint64_t blood_stage_of_routed(uint64_t off, uint64_t kRoutedStage, uint64_t routed_) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, off);
    wr_u64(in.data(), 16, kRoutedStage);
    wr_u64(in.data(), 24, routed_);
    if (!mf39_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) off; (void) kRoutedStage; (void) routed_; g_mf39_status=basalt::core::mf39::Mf39Status::DllFail; return 0;
#endif
}

uint64_t blood_take_open_pass_routed(uint64_t staging_, uint64_t small_, int64_t boundary_, uint64_t pass_serves_val,
                                     uint64_t chunk_by_chunk_val, uint64_t routed_pays_val) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, staging_);
    wr_u64(in.data(), 16, small_);
    wr_u64(in.data(), 24, (uint64_t) boundary_);
    wr_u64(in.data(), 32, pass_serves_val);
    wr_u64(in.data(), 40, chunk_by_chunk_val);
    wr_u64(in.data(), 48, routed_pays_val);
    if (!mf39_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) staging_; (void) small_; (void) boundary_; (void) pass_serves_val; (void) chunk_by_chunk_val; (void) routed_pays_val;
    g_mf39_status=basalt::core::mf39::Mf39Status::DllFail; return 0;
#endif
}

}  // namespace basalt::core::mf39
