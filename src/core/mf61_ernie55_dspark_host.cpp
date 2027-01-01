// src/core/mf61_ernie55_dspark_host.cpp - the MF61 ERNIE55 dspark.cpp host lifecycle/ownership/scheduling Blood ABI
// bridge (guarded versioned ABI). Loads blood_m193.dll once, packs each mode's flat input the pure Blood
// mf61_ernie55_dspark_host export expects and hands the decision back. The stock ernie55 dspark.cpp (the
// ErnieDsparkDrafter class: device_weight_bytes, feature_floats, host_bytes, open_window, feature_slot, forget_from,
// inject_device) consumes it under BLOOD_MF61_ERNIE55_DSPARK_HOST=1; a missing DLL / an ABI mismatch / a Blood error
// falls back to stock (safe). Guarded versioned ABI (Mf57To59CheckedAbi from mf57_59_checked_abi.hpp -- same header
// MF57/58/59/60 use): thread_local Mf61Status + atomic call_count (each thread's last_status is its own; a
// foreign-thread Blood failure doesn't mask the main thread's status; call_count is a single atomic, advanced only on
// Ok); thread registration (blood_thread_enter/leave) + both native/Blood traps (blood_last_trap_code /
// blood_cdylib_last_trap); the bridge computes the expected stock output per mode and the guarded ABI validates the
// Blood output against it (memcmp -> InvalidOutput on a forged/malformed/partial output). Per-mode output 8 bytes +
// bounded error 512 bytes.
#include "basalt/core/mf61_ernie55_dspark_host.hpp"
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

std::atomic<uint64_t> g_mf61_calls{0};
thread_local basalt::core::mf61::Mf61Status g_mf61_status = basalt::core::mf61::Mf61Status::Disabled;

#ifdef _WIN32
using Status=basalt::core::mf61::Mf61Status;
basalt::core::detail::Mf57To59CheckedAbi<Status> g_abi("mf61_ernie55_dspark_host", "mf61_ernie55_dspark_host_abi",2);
bool mf61_run(std::vector<uint8_t>& in,std::vector<uint8_t>& out,std::string&) {
    auto fail=[](Status s){g_mf61_status=s;return false;};
    if(!basalt::core::mf61::blood_mf61_enabled())return fail(Status::Disabled);
    if(in.size()<16||out.size()!=8)return fail(Status::Truncated);
    const auto mode=rd_u64(in.data(),0);
    constexpr size_t sizes[]={48,24,24,24,24,32,32};
    if(mode>=7)return fail(Status::Unsupported);
    if(mode==4) {
        if(in.size()<24)return fail(Status::Truncated);
        const uint64_t count=rd_u64(in.data(),16);
        if(count>4096||in.size()!=24+count*8)return fail(Status::Truncated);
    }else if(in.size()!=sizes[mode])return fail(Status::Truncated);
    const uint64_t a=rd_u64(in.data(),8),b=in.size()>=24?rd_u64(in.data(),16):0,
                   c=in.size()>=32?rd_u64(in.data(),24):0,d=in.size()>=40?rd_u64(in.data(),32):0,
                   e=in.size()>=48?rd_u64(in.data(),40):0;
    uint64_t expected[4]{};
    switch(mode){
    case 0: if(!basalt::core::mf6061::weight_bytes(a,b,c,d,e,expected[0]))return fail(Status::BloodErr); break;
    case 1: if(!basalt::core::mf6061::feature_floats(a,b,expected[0]))return fail(Status::BloodErr); break;
    case 2: if(!basalt::core::mf6061::host_bytes(a,b,expected[0]))return fail(Status::BloodErr); break;
    case 3: if(a>INT_MAX||b>INT_MAX)return fail(Status::BloodErr); expected[0]=a>=b?UINT64_MAX:a; break;
    case 4: {
        if(a>INT_MAX)return fail(Status::BloodErr);
        expected[0]=UINT64_MAX;
        for(uint64_t i=0;i<b;++i){
            const uint64_t layer=rd_u64(in.data(),24+i*8);
            if(layer>INT_MAX)return fail(Status::BloodErr);
            if(layer==a&&expected[0]==UINT64_MAX)expected[0]=i;
        }
    } break;
    case 5: if(a>INT64_MAX||b>INT64_MAX||c>INT64_MAX||b>c)return fail(Status::BloodErr);
            expected[0]=a<=b?a:std::min(a,c); break;
    case 6: if(a>INT64_MAX||b>INT64_MAX||b>a||c==0||c>INT_MAX)return fail(Status::BloodErr);
            expected[0]=a-b>c?a-c:b; break;
    }
    g_mf61_status=g_abi.run(in.data(),in.size(),out.data(),out.size(),expected);
    if(g_mf61_status!=Status::Ok)return false;
    g_mf61_calls.fetch_add(1,std::memory_order_relaxed);return true;
}
#endif
}  // namespace

namespace basalt::core::mf61 {

bool blood_mf61_enabled() {
#if defined(BLOOD_MF61_ERNIE55_DSPARK_HOST) && BLOOD_MF61_ERNIE55_DSPARK_HOST
    const char* e=std::getenv("BLOOD_MF61_ERNIE55_DSPARK_HOST");return e && std::strcmp(e,"1")==0;
#else
    return false;
#endif
}
Mf61Status last_status() { return g_mf61_status; }
uint64_t call_count() { return g_mf61_calls.load(std::memory_order_relaxed); }

uint64_t blood_device_weight_bytes_validate(uint64_t tensors_bytes_sum, uint64_t n_stages, uint64_t cap,
                                             uint64_t blob_bytes, uint64_t kDsparkScratchBytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, tensors_bytes_sum);
    wr_u64(in.data(), 16, n_stages);
    wr_u64(in.data(), 24, cap);
    wr_u64(in.data(), 32, blob_bytes);
    wr_u64(in.data(), 40, kDsparkScratchBytes);
    if (!mf61_run(in, out, err)) return 0;   // stock fallback: 0 (the caller computes stock tensors_bytes_sum + n_stages*cap*blob_bytes + kDsparkScratchBytes).
    return rd_u64(out.data(), 0);
#else
    (void) tensors_bytes_sum; (void) n_stages; (void) cap; (void) blob_bytes; (void) kDsparkScratchBytes; return 0;
#endif
}

uint64_t blood_feature_floats_validate(uint64_t target_layers, uint64_t n_embd) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, target_layers);
    wr_u64(in.data(), 16, n_embd);
    if (!mf61_run(in, out, err)) return 0;   // stock fallback: 0 (the stock feature_floats: target_layers * n_embd).
    return rd_u64(out.data(), 0);
#else
    (void) target_layers; (void) n_embd; return 0;
#endif
}

uint64_t blood_host_bytes_validate(uint64_t markov_w1_size, uint64_t experts_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, markov_w1_size);
    wr_u64(in.data(), 16, experts_bytes);
    if (!mf61_run(in, out, err)) return 0;   // stock fallback: 0 (the stock host_bytes: markov_w1_size * 2 + experts_bytes).
    return rd_u64(out.data(), 0);
#else
    (void) markov_w1_size; (void) experts_bytes; return 0;
#endif
}

int64_t blood_open_window_validate(uint64_t next_win, uint64_t windows_size) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, next_win);
    wr_u64(in.data(), 16, windows_size);
    if (!mf61_run(in, out, err)) return -1;   // stock fallback: -1 (the stock open_window: next_win >= windows_size -> -1).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) next_win; (void) windows_size; return -1;
#endif
}

int64_t blood_feature_slot_validate(int layer, const std::vector<int>& target_layers) {
#ifdef _WIN32
    if(!blood_mf61_enabled()){g_mf61_status=Mf61Status::Disabled;return -1;}
    if(layer<0||target_layers.size()>4096){g_mf61_status=Mf61Status::BloodErr;return -1;}
    std::vector<uint8_t> in(24+target_layers.size()*8,0), out(8,0);
    std::string err;
    wr_u64(in.data(),0,4);wr_u64(in.data(),8,uint64_t(layer));wr_u64(in.data(),16,target_layers.size());
    for(size_t i=0;i<target_layers.size();++i)wr_u64(in.data(),24+8*i,uint64_t(target_layers[i]));
    if(!mf61_run(in,out,err))return -1;
    const uint64_t slot=rd_u64(out.data(),0);return slot==UINT64_MAX?-1:int64_t(slot);
#else
    (void)layer;(void)target_layers;return -1;
#endif
}

int64_t blood_forget_from_validate(uint64_t pos, uint64_t ctx_start, uint64_t ctx_end) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, pos);
    wr_u64(in.data(), 16, ctx_start);
    wr_u64(in.data(), 24, ctx_end);
    if (!mf61_run(in, out, err)) return 0;   // stock fallback: 0 (the caller computes stock forget_from).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) pos; (void) ctx_start; (void) ctx_end; return 0;
#endif
}

int64_t blood_inject_device_validate(uint64_t ctx_end, uint64_t ctx_start, uint64_t kDsparkWinCap) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, ctx_end);
    wr_u64(in.data(), 16, ctx_start);
    wr_u64(in.data(), 24, kDsparkWinCap);
    if (!mf61_run(in, out, err)) return 0;   // stock fallback: 0 (the caller computes stock inject_device).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) ctx_end; (void) ctx_start; (void) kDsparkWinCap; return 0;
#endif
}

}  // namespace basalt::core::mf61