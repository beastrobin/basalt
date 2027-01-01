// src/core/mf58_glm5next_adapter_host.cpp - the MF58 GLM5Next adapter.cpp host state Blood ABI bridge (guarded versioned
// ABI). Loads blood_m193.dll once, packs each mode's flat input the pure Blood mf58_glm5next_adapter_host export expects
// and hands the decision back. The stock glm5next adapter.cpp (the Adapter class: max_slots, gpu_modes, finish_flags,
// arch, tokenizer_spec, pretokenizer, tool_form) consumes it under BLOOD_MF58_GLM5NEXT_ADAPTER_HOST=1; a missing DLL / an
// ABI mismatch / a Blood error falls back to stock (safe). Guarded versioned ABI (Mf57To59CheckedAbi from mf57_59_checked_abi.hpp
// -- same header MF48/MF53/MF54/MF57 use): thread_local Mf58Status + atomic call_count (each thread's last_status is its
// own; a foreign-thread Blood failure doesn't mask the main thread's status; call_count is a single atomic, advanced only
// on Ok); thread registration (blood_thread_enter/leave) + both native/Blood traps (blood_last_trap_code /
// blood_cdylib_last_trap); the bridge computes the expected stock output per mode and the guarded ABI validates the Blood
// output against it (memcmp -> InvalidOutput on a forged/malformed/partial output). Per-mode output 8 bytes + bounded
// error 512 bytes.
#include "basalt/core/mf58_glm5next_adapter_host.hpp"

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

std::atomic<uint64_t> g_mf58_calls{0};
thread_local basalt::core::mf58::Mf58Status g_mf58_status = basalt::core::mf58::Mf58Status::Disabled;

#ifdef _WIN32
using Status=basalt::core::mf58::Mf58Status;
basalt::core::detail::Mf57To59CheckedAbi<Status> g_abi("mf58_glm5next_adapter_host","mf58_glm5next_adapter_host_abi");
bool mf58_run(std::vector<uint8_t>& in,std::vector<uint8_t>& out,std::string&) {
    auto fail=[](Status s){g_mf58_status=s;return false;};
    if(!basalt::core::mf58::blood_mf58_enabled())return fail(Status::Disabled);
    if(in.size()<16||out.size()!=8)return fail(Status::Truncated);
    const auto mode=rd_u64(in.data(),0);
    constexpr size_t sizes[]={16,40,16,16,24,24,32};
    if(mode>=7)return fail(Status::Unsupported);
    if(in.size()!=sizes[mode])return fail(Status::Truncated);
    const uint64_t a=rd_u64(in.data(),8),b=in.size()>=16?rd_u64(in.data(),16):0,
                   c=in.size()>=24?rd_u64(in.data(),24):0,d=in.size()>=32?rd_u64(in.data(),32):0;
    uint64_t expected[4]{};
    switch(mode){
    case 0: expected[0]=a?2:1;break; // max_slots: !has_batch_window -> 1; else 2.
    case 1: expected[0]=(a==2&&b==0&&c==0&&d!=0)?1:0;break; // gpu_modes: card_count==2 && prompt_stages==0 && layer_splits==0 && peer -> 1; else 0.
    case 2: expected[0]=a?1:0;break; // finish_flags: kv_floor != 0 -> 1 (log); else 0 (no log).
    case 3: expected[0]=a?1:0;break; // arch: arch_is_glm5next -> 1; else 0.
    case 4: expected[0]=(a&&b)?1:0;break; // tokenizer_spec: key_is_tokens && arch_is_glm5next -> 1; else 0.
    case 5: expected[0]=(a&&b)?1:0;break; // pretokenizer: name_is_glm4 && case_true -> 1; else 0.
    case 6: expected[0]=(a&&b&&c)?1:0;break; // tool_form: call_open_ok && param_open_ok && param_close_ok -> 1; else 0.
    }
    g_mf58_status=g_abi.run(in.data(),in.size(),out.data(),out.size(),expected);
    if(g_mf58_status!=Status::Ok)return false;
    g_mf58_calls.fetch_add(1,std::memory_order_relaxed);return true;
}
#endif
}  // namespace

namespace basalt::core::mf58 {

bool blood_mf58_enabled() {
#if defined(BLOOD_MF58_GLM5NEXT_ADAPTER_HOST) && BLOOD_MF58_GLM5NEXT_ADAPTER_HOST
    const char* e=std::getenv("BLOOD_MF58_GLM5NEXT_ADAPTER_HOST");return e && std::strcmp(e,"1")==0;
#else
    return false;
#endif
}
Mf58Status last_status() { return g_mf58_status; }
uint64_t call_count() { return g_mf58_calls.load(std::memory_order_relaxed); }

int64_t blood_max_slots_validate(uint64_t has_batch_window) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, has_batch_window);
    if (!mf58_run(in, out, err)) return 1;   // stock fallback: 1 (no batch window -> 1 slot).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) has_batch_window; return 1;
#endif
}

int64_t blood_gpu_modes_validate(uint64_t card_count, uint64_t prompt_stages, uint64_t layer_splits, uint64_t peer) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, card_count);
    wr_u64(in.data(), 16, prompt_stages);
    wr_u64(in.data(), 24, layer_splits);
    wr_u64(in.data(), 32, peer);
    if (!mf58_run(in, out, err)) return 1;   // stock fallback: 1 (ok -- the stock gpu_modes returns {2,0,0,true}).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) card_count; (void) prompt_stages; (void) layer_splits; (void) peer; return 1;
#endif
}

int64_t blood_finish_flags_validate(uint64_t kv_floor_nonzero) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, kv_floor_nonzero);
    if (!mf58_run(in, out, err)) return 0;   // stock fallback: 0 (no log -- the stock finish_flags: kv_floor != 0 -> log; else no log).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) kv_floor_nonzero; return 0;
#endif
}

int64_t blood_arch_validate(uint64_t arch_is_glm5next) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, arch_is_glm5next);
    if (!mf58_run(in, out, err)) return 1;   // stock fallback: 1 (ok -- the stock arch returns kArch).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) arch_is_glm5next; return 1;
#endif
}

int64_t blood_tokenizer_spec_validate(uint64_t key_is_tokens, uint64_t arch_is_glm5next) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, key_is_tokens);
    wr_u64(in.data(), 16, arch_is_glm5next);
    if (!mf58_run(in, out, err)) return 1;   // stock fallback: 1 (ok).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) key_is_tokens; (void) arch_is_glm5next; return 1;
#endif
}

int64_t blood_pretokenizer_validate(uint64_t name_is_glm4, uint64_t case_true) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, name_is_glm4);
    wr_u64(in.data(), 16, case_true);
    if (!mf58_run(in, out, err)) return 1;   // stock fallback: 1 (ok).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) name_is_glm4; (void) case_true; return 1;
#endif
}

int64_t blood_tool_form_validate(uint64_t call_open_ok, uint64_t param_open_ok, uint64_t param_close_ok) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, call_open_ok);
    wr_u64(in.data(), 16, param_open_ok);
    wr_u64(in.data(), 24, param_close_ok);
    if (!mf58_run(in, out, err)) return 1;   // stock fallback: 1 (ok).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) call_open_ok; (void) param_open_ok; (void) param_close_ok; return 1;
#endif
}

}  // namespace basalt::core::mf58