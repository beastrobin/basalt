// src/core/m330_blood_spec_reply.cpp - the M330 / B27-SpecReplyOwner spec-window reply decision Blood
// ABI bridge. Loads blood_m193.dll once, packs the flat input the pure Blood m330_spec_reply export
// expects (the M99 window: anchor + drafts, the picks, tree_acc, produced/max_new, the stop ids) and
// hands the decision back. The bb88 mailbox loop consumes it under BLOOD_M330_SPEC_REPLY=1; a missing
// DLL, a Blood error or a trap leaves ok = false so the consumer keeps the native decision (safe
// fallback). Success-only count.
#include "basalt/core/m330_blood_spec_reply.hpp"

#include <atomic>
#include <array>
#include <bit>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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
// a signed value as the flat u64 ABI carries it (two's complement).
uint64_t sx(int64_t v) { return (uint64_t) v; }

std::atomic<uint64_t> g_m330_calls{0};
#ifdef _WIN32
using M330Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api {
    M330Fn run{};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};
};
const Api& resolve() noexcept {
    static const Api api=[]() noexcept -> Api {
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return {};
        Api a{std::bit_cast<M330Fn>(GetProcAddress(h,"m330_spec_reply")),
              std::bit_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
              std::bit_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
              std::bit_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code"))};
        if(!a.run||!a.enter||!a.leave||!a.trap){FreeLibrary(h);return {};}
        return a;
    }();
    return api;
}
bool m330_run(std::vector<uint8_t>& in,std::vector<uint8_t>& out) {
    const auto&a=resolve();if(!a.run||a.enter()!=0)return false;
    struct Exit{const Api&a;~Exit(){a.leave();}} exit{a};
    std::array<uint8_t,512> err{};const uint8_t empty{};uint8_t writable_empty{};
    try{
        const auto rc=a.run(in.empty()?&empty:in.data(),in.size(),out.empty()?&writable_empty:out.data(),out.size(),err.data(),err.size());
        return a.trap()==0&&rc==0;
    }catch(...){return false;}
}
#endif
}  // namespace

namespace basalt::core::m330 {

bool blood_spec_reply_enabled() {
#ifdef _WIN32
    // the bridge's own env idiom (bb88_env_value): Win32 GetEnvironmentVariableA reads the process
    // environment block, so the serial lane's runtime opt-in toggle (and the verify harness's
    // OFF-then-ON within one process) is seen; the CRT std::getenv caches a stale per-module copy.
    char buf[16] = {};
    const DWORD n = GetEnvironmentVariableA("BLOOD_M330_SPEC_REPLY", buf, (DWORD) sizeof buf);
    return n == 1 && buf[0] == '1';
#else
    const char* e = std::getenv("BLOOD_M330_SPEC_REPLY");
    return e != nullptr && std::string(e) == "1";
#endif
}
uint64_t call_count() { return g_m330_calls.load(std::memory_order_relaxed); }

SpecReplyM blood_spec_reply(const int32_t* window, const int32_t* outv, int Tw, int tree_acc,
                            int64_t produced, int64_t max_new, const int64_t* eos_ids, int eos_n) {
#ifdef _WIN32
    SpecReplyM r;
    if (window == nullptr || outv == nullptr) return r;
    if (Tw < 1 || Tw > 257) return r;
    if (tree_acc < -1 || tree_acc > Tw - 1) return r;
    if (produced < 0 || max_new < 0) return r;
    if (eos_n < 0 || eos_n > 16) return r;
    if (eos_n > 0 && eos_ids == nullptr) return r;
    // in: [0]Tw [8]tree_acc [16]produced [24]max_new [32]eos_n [40..]window[257] [2096..]outv[257]
    //     [4152..]eos_ids[16]  (4280 bytes; the tail past Tw/eos_n is the fixed cap, unread).
    std::vector<uint8_t> in(4280, 0), out(40, 0);
    wr_u64(in.data(), 0, sx(Tw)); wr_u64(in.data(), 8, sx(tree_acc));
    wr_u64(in.data(), 16, sx(produced)); wr_u64(in.data(), 24, sx(max_new)); wr_u64(in.data(), 32, sx(eos_n));
    for (int i = 0; i < Tw; ++i) {
        wr_u64(in.data(), 40 + (size_t) i * 8, sx((int64_t) window[i]));
        wr_u64(in.data(), 2096 + (size_t) i * 8, sx((int64_t) outv[i]));
    }
    for (int i = 0; i < eos_n; ++i) wr_u64(in.data(), 4152 + (size_t) i * 8, sx(eos_ids[i]));
    if (!m330_run(in, out)) return r;
    r.emit = (int64_t) rd_u64(out.data(), 0);
    r.eos = rd_u64(out.data(), 8) == 1;
    r.ends = rd_u64(out.data(), 16) == 1;
    r.keep = (int64_t) rd_u64(out.data(), 24);
    r.accepted = (int64_t) rd_u64(out.data(), 32);
    // the output's own bounds (the consumer re-checks the decision against the native arithmetic).
    if (rd_u64(out.data(), 8) > 1 || rd_u64(out.data(), 16) > 1) return r;
    if (r.emit < 0 || r.emit > Tw) return r;
    if (r.keep < 1 || r.keep > Tw) return r;
    if (r.accepted < 0 || r.accepted > Tw - 1) return r;
    if (r.eos && r.emit < 1) return r;
    if (r.ends && r.emit < 1) return r;
    if (!r.ends && r.emit > 0 && produced + r.emit >= max_new) return r;   // ends must fire at the cap
    r.ok = true;
    g_m330_calls.fetch_add(1, std::memory_order_relaxed);
    return r;
#else
    (void) window; (void) outv; (void) Tw; (void) tree_acc; (void) produced; (void) max_new;
    (void) eos_ids; (void) eos_n;
    return {};
#endif
}

}  // namespace basalt::core::m330