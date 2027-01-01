// src/core/m304_blood_split_cut.cpp - the M304 gpu-mode split placement Blood ABI bridge. Loads
// blood_m193.dll once, packs the split_cut flat input the pure Blood m304_split_cut export expects (the
// per-layer bytes, the per-card fixed / room, the shares) and hands the cut back. The stock
// src/model/multi_gpu.cpp split_cut consumes it under BLOOD_M304_SPLIT_CUT=1; a missing DLL or a Blood
// error leaves ok = false so the consumer keeps the stock cut (precise fallback). Success-only count.
#include "basalt/core/m304_blood_split_cut.hpp"

#include <atomic>
#include <array>
#include <bit>
#include <cmath>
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
uint64_t fbits(double d) { uint64_t v; memcpy(&v, &d, 8); return v; }
uint64_t sx(int64_t v) { return (uint64_t) v; }

std::atomic<uint64_t> g_m304_calls{0};
#ifdef _WIN32
using M304Fn = uint64_t (*)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
struct Api {
    M304Fn run{};
    int32_t (*enter)(){};
    void (*leave)(){};
    int32_t (*trap)(){};
};
const Api& resolve() noexcept {
    static const Api api = []() noexcept -> Api {
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,
                                LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h) return {};
        Api a{std::bit_cast<M304Fn>(GetProcAddress(h,"m304_split_cut")),
              std::bit_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
              std::bit_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
              std::bit_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code"))};
        if(!a.run||!a.enter||!a.leave||!a.trap){FreeLibrary(h);return {};}
        return a;
    }();
    return api;
}
bool m304_run(std::vector<uint8_t>& in,std::vector<uint8_t>& out) {
    const auto& a=resolve();
    if(!a.run||a.enter()!=0)return false;
    struct Exit {const Api& a;~Exit(){a.leave();}} exit{a};
    std::array<uint8_t,512> err{};const uint8_t empty{};uint8_t writable_empty{};
    try {
        const auto rc=a.run(in.empty()?&empty:in.data(),in.size(),out.empty()?&writable_empty:out.data(),out.size(),err.data(),err.size());
        return a.trap()==0&&rc==0; // refused/trapped Blood call returns a zero sentinel
    } catch(...) {return false;}
}
#endif
}  // namespace

namespace basalt::core::m304 {

bool blood_split_cut_enabled() {
    const char* e = std::getenv("BLOOD_M304_SPLIT_CUT");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m304_calls.load(std::memory_order_relaxed); }
bool m304_run_raw(std::vector<uint8_t>& in,std::vector<uint8_t>& out) {
#ifdef _WIN32
    return m304_run(in,out);
#else
    (void) in;(void) out;return false;
#endif
}

SplitCutM blood_split_cut(size_t n, int L, const std::vector<uint64_t>& layer,
                          const std::vector<uint64_t>& fixed, const std::vector<uint64_t>& room,
                          int64_t diag_cut, bool main_first, bool sh_gpu_share,
                          const std::vector<double>& sh_of) {
#ifdef _WIN32
    SplitCutM r;
    if(L<0 || L>255 || n>16 || layer.size()!=(size_t)L || fixed.size()<n || room.size()<n || sh_of.size()!=n) return r;
    for(double v:sh_of) if(!std::isfinite(v)||v<0.0) return r;
    // A pathological wrapped stock input is unsupported by the checked Blood planner.
    uint64_t sum=0;
    for(uint64_t v:layer) {if(v>UINT64_MAX-sum)return r;sum+=v;}
    for(size_t i=0;i<n;++i) {if(fixed[i]>UINT64_MAX-sum)return r;sum+=fixed[i];}
    const size_t ln = (size_t) L;
    // in: mode n L diag_cut main_first sh_gpu_share layer_at fixed_at room_at sh_at.
    const size_t layer_at = 80, fixed_at = layer_at + ln * 8, room_at = fixed_at + n * 8,
                 sh_at = room_at + n * 8;
    std::vector<uint8_t> in(sh_at + n * 8, 0);
    wr_u64(in.data(), 0, 0); wr_u64(in.data(), 8, sx((int64_t) n)); wr_u64(in.data(), 16, sx(L));
    wr_u64(in.data(), 24, sx(diag_cut)); wr_u64(in.data(), 32, main_first ? 1 : 0);
    wr_u64(in.data(), 40, sh_gpu_share ? 1 : 0);
    wr_u64(in.data(), 48, sx(layer_at)); wr_u64(in.data(), 56, sx(fixed_at));
    wr_u64(in.data(), 64, sx(room_at)); wr_u64(in.data(), 72, sx(sh_at));
    for (size_t i = 0; i < ln; ++i) wr_u64(in.data(), layer_at + i * 8, sx((int64_t) layer[i]));
    for (size_t i = 0; i < n; ++i) {
        wr_u64(in.data(), fixed_at + i * 8, sx((int64_t) fixed[i]));
        wr_u64(in.data(), room_at + i * 8, sx((int64_t) room[i]));
        wr_u64(in.data(), sh_at + i * 8, fbits(i < sh_of.size() ? sh_of[i] : 0.0));
    }
    // out: error error_card first[n] need[n].
    const size_t first_at = 16, need_at = first_at + n * 8;
    std::vector<uint8_t> out(need_at + n * 8, 0);
    if (!m304_run(in, out)) return r;
    if(rd_u64(out.data(),0)>4 || (rd_u64(out.data(),0)>=3 && rd_u64(out.data(),8)>=n)) return r;
    r.error = (int) rd_u64(out.data(), 0);
    r.error_card = (size_t) rd_u64(out.data(), 8);
    if(r.error!=1) {
        r.first.assign(n,0);
        for(size_t i=0;i<n;++i){auto v=rd_u64(out.data(),first_at+i*8);if(v>(uint64_t)L)return {};r.first[i]=(int)v;}
    }
    // stock's cut.need is assigned only when the cut reaches the need computation (error 0 / 4); the
    // early refusals (1 layers over cards, 2 --diag-gpu-cut, 3 a card would hold nothing) leave it empty.
    if (r.error == 0 || r.error == 4) {
        r.need.assign(n, 0);
        if(n<2 || L<(int)n || r.first[0]!=0)return {};
        size_t first_bad=n;
        for(size_t i=0;i<n;++i){
            const int e=i+1<n?r.first[i+1]:L;
            if(e<=r.first[i])return {};
            uint64_t need=fixed[i];for(int l=r.first[i];l<e;++l)need+=layer[(size_t)l];
            r.need[i]=rd_u64(out.data(),need_at+i*8);if(r.need[i]!=need)return {};
            if(need>room[i]&&first_bad==n) first_bad=i;
        }
        if((r.error==0&&first_bad!=n)||(r.error==4&&first_bad!=r.error_card))return {};
    }
    r.ok=true;g_m304_calls.fetch_add(1,std::memory_order_relaxed);
    return r;
#else
    (void) n; (void) L; (void) layer; (void) fixed; (void) room; (void) diag_cut; (void) main_first;
    (void) sh_gpu_share; (void) sh_of;
    return {};
#endif
}

}  // namespace basalt::core::m304