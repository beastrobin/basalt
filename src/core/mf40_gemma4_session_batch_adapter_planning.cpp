// src/core/mf40_gemma4_session_batch_adapter_planning.cpp - the MF40 Gemma4 CPU host session/batch/adapter planning Blood ABI
// bridge. Loads blood_m193.dll once, packs each mode's flat input the pure Blood mf40_gemma4_session_batch_adapter_planning
// export expects and hands the decision back. The stock gemma4 session.cpp (lay_shared, lay_own, Session::init) +
// session_internal.hpp (max_window, prefill_window_rows) + adapter.cpp (shipped_profiles) consume it under
// BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf40_gemma4_session_batch_adapter_planning.hpp"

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

std::atomic<uint64_t> g_mf40_calls{0};
thread_local basalt::core::mf40::Mf40Status g_mf40_status = basalt::core::mf40::Mf40Status::Disabled;

#ifdef _WIN32
using Status = basalt::core::mf40::Mf40Status;
basalt::core::detail::MfCheckedAbi<Status> g_abi("mf40_gemma4_session_batch_adapter_planning");
bool mf40_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string&) {
    using namespace basalt::core::detail;
    auto fail=[](Status status) { g_mf40_status=status; return false; };
    if (!basalt::core::mf40::blood_mf40_enabled()) return fail(Status::Disabled);
    if (in.size()<8) return fail(Status::Truncated);
    uint64_t expected[4]{}, a=0,b=0,c=0,d=0,t=0,u=0;
    const auto mode=rd_u64(in.data(),0);
    constexpr size_t inputs[]={32,24,40,40,32,24,16};
    constexpr size_t outputs[]={16,16,16,32,8,8,8};
    if (mode>=7) return fail(Status::Unsupported);
    if (in.size()!=inputs[mode] || out.size()!=outputs[mode]) return fail(Status::Truncated);
    a=rd_u64(in.data(),8);
    if(in.size()>=24)b=rd_u64(in.data(),16);
    if(in.size()>=32)c=rd_u64(in.data(),24);
    if(in.size()>=40)d=rd_u64(in.data(),32);
    switch(mode) {
    case 0:
        if(!mul(a,b,expected[0])||!mul(c,b,expected[1])) return fail(Status::Unsupported);
        break;
    case 1:
        if(!mul(a,b,expected[0])||!add(a,3,t)||!mul(t,4,expected[1])) return fail(Status::Unsupported);
        break;
    case 2:
        expected[0]=128;
        if(!mul(a,d,t)||!add(c,t,u)||!mul(u,4,expected[1])) return fail(Status::Unsupported);
        break;
    case 3:
        expected[1]=128;
        if(!mul(a,2,t)||!mul(t,b,u)||!mul(u,4,expected[0])||!add(c,3,t)||!mul(t,4,expected[2])||!mul(c,d,t)||!mul(t,4,expected[3])) return fail(Status::Unsupported);
        break;
    case 4:
        if(c<1 || c>(uint64_t)INT32_MAX) return fail(Status::Unsupported);
        expected[0]=a?(uint64_t)std::clamp((int64_t)b,int64_t(1),(int64_t)c):1;
        break;
    case 5:
        if(b>(uint64_t)INT32_MAX) return fail(Status::Unsupported);
        expected[0]=a?0:b; break;
    case 6: expected[0]=a!=0; break;
    }
    g_mf40_status=g_abi.run(in.data(),in.size(),out.data(),out.size(),expected);
    if(g_mf40_status!=Status::Ok) return false;
    g_mf40_calls.fetch_add(1,std::memory_order_relaxed);
    return true;
}
#endif
}  // namespace

namespace basalt::core::mf40 {

bool blood_mf40_enabled() {
#if defined(BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING) && BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING
    const char* e = std::getenv("BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING");
    return e && std::strcmp(e,"1")==0;
#else
    return false;
#endif
}
Mf40Status last_status() { return g_mf40_status; }
uint64_t call_count() { return g_mf40_calls.load(std::memory_order_relaxed); }

uint64_t blood_lay_shared_qkmax(uint64_t n_head, uint64_t hd, uint64_t n_kv) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, n_head);
    wr_u64(in.data(), 16, hd);
    wr_u64(in.data(), 24, n_kv);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_head; (void) hd; (void) n_kv; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

uint64_t blood_lay_shared_kmax(uint64_t n_head, uint64_t hd, uint64_t n_kv) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, n_head);
    wr_u64(in.data(), 16, hd);
    wr_u64(in.data(), 24, n_kv);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 8);
#else
    (void) n_head; (void) hd; (void) n_kv; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

uint64_t blood_lay_own_lp_bytes(uint64_t kRows, uint64_t kLogprobStride) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, kRows);
    wr_u64(in.data(), 16, kLogprobStride);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) kRows; (void) kLogprobStride; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

uint64_t blood_lay_own_io_bytes(uint64_t kRows, uint64_t kLogprobStride) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, kRows);
    wr_u64(in.data(), 16, kLogprobStride);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 8);
#else
    (void) kRows; (void) kLogprobStride; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

uint64_t blood_lay_own_pick_bytes(uint64_t kRows, uint64_t n_vocab, uint64_t row_logprobs_scratch_floats_val, uint64_t kLogprobStride) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, kRows);
    wr_u64(in.data(), 16, n_vocab);
    wr_u64(in.data(), 24, row_logprobs_scratch_floats_val);
    wr_u64(in.data(), 32, kLogprobStride);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) kRows; (void) n_vocab; (void) row_logprobs_scratch_floats_val; (void) kLogprobStride; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

uint64_t blood_lay_own_lp_scratch_bytes(uint64_t kRows, uint64_t n_vocab, uint64_t row_logprobs_scratch_floats_val, uint64_t kLogprobStride) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, kRows);
    wr_u64(in.data(), 16, n_vocab);
    wr_u64(in.data(), 24, row_logprobs_scratch_floats_val);
    wr_u64(in.data(), 32, kLogprobStride);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 8);
#else
    (void) kRows; (void) n_vocab; (void) row_logprobs_scratch_floats_val; (void) kLogprobStride; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

uint64_t blood_session_init_io_h(uint64_t kStage, uint64_t kBatchRows, uint64_t kRows, uint64_t kLogprobStride) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, kStage);
    wr_u64(in.data(), 16, kBatchRows);
    wr_u64(in.data(), 24, kRows);
    wr_u64(in.data(), 32, kLogprobStride);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) kStage; (void) kBatchRows; (void) kRows; (void) kLogprobStride; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

uint64_t blood_session_init_pick_h(uint64_t kStage, uint64_t kBatchRows, uint64_t kRows, uint64_t kLogprobStride) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, kStage);
    wr_u64(in.data(), 16, kBatchRows);
    wr_u64(in.data(), 24, kRows);
    wr_u64(in.data(), 32, kLogprobStride);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 8);
#else
    (void) kStage; (void) kBatchRows; (void) kRows; (void) kLogprobStride; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

uint64_t blood_session_init_ds_io_h(uint64_t kStage, uint64_t kBatchRows, uint64_t kRows, uint64_t kLogprobStride) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, kStage);
    wr_u64(in.data(), 16, kBatchRows);
    wr_u64(in.data(), 24, kRows);
    wr_u64(in.data(), 32, kLogprobStride);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 16);
#else
    (void) kStage; (void) kBatchRows; (void) kRows; (void) kLogprobStride; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

uint64_t blood_session_init_ds_lp_h(uint64_t kStage, uint64_t kBatchRows, uint64_t kRows, uint64_t kLogprobStride) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, kStage);
    wr_u64(in.data(), 16, kBatchRows);
    wr_u64(in.data(), 24, kRows);
    wr_u64(in.data(), 32, kLogprobStride);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 24);
#else
    (void) kStage; (void) kBatchRows; (void) kRows; (void) kLogprobStride; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

uint64_t blood_max_window_validate(uint64_t drafter, int64_t spec, uint64_t kRows) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, drafter);
    wr_u64(in.data(), 16, (uint64_t) spec);
    wr_u64(in.data(), 24, kRows);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) drafter; (void) spec; (void) kRows; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

uint64_t blood_prefill_window_rows_validate(uint64_t pooled_empty, uint64_t kChunk) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, pooled_empty);
    wr_u64(in.data(), 16, kChunk);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) pooled_empty; (void) kChunk; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

uint64_t blood_shipped_profiles_validate(uint64_t key_is_30x128) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, key_is_30x128);
    if (!mf40_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) key_is_30x128; g_mf40_status=basalt::core::mf40::Mf40Status::DllFail; return 0;
#endif
}

}  // namespace basalt::core::mf40
