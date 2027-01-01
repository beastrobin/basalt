// src/core/mf57_glm5next_pack_host.cpp - the MF57 GLM5Next pack.cpp host planning Blood ABI bridge (guarded versioned ABI).
// Loads blood_m193.dll once, packs each mode's flat input the pure Blood mf57_glm5next_pack_host export expects and hands the
// decision back. The stock glm5next pack.cpp (clamp_array, read_expert_layout, read_pool_index, open_pack
// geometry/expert_gating/mtp_pair) consumes it under BLOOD_MF57_GLM5NEXT_PACK_HOST=1; a missing DLL / an ABI mismatch / a
// Blood error falls back to stock (safe). Guarded versioned ABI (Mf57To59CheckedAbi from mf57_59_checked_abi.hpp -- same header
// MF48/MF53/MF54 use): thread_local Mf57Status + atomic call_count (each thread's last_status is its own; a foreign-thread
// Blood failure doesn't mask the main thread's status; call_count is a single atomic, advanced only on Ok); thread
// registration (blood_thread_enter/leave) + both native/Blood traps (blood_last_trap_code / blood_cdylib_last_trap); the
// bridge computes the expected stock output per mode and the guarded ABI validates the Blood output against it (memcmp ->
// InvalidOutput on a forged/malformed/partial output). Per-mode output 8 bytes + bounded error 512 bytes.
#include "basalt/core/mf57_glm5next_pack_host.hpp"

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

std::atomic<uint64_t> g_mf57_calls{0};
thread_local basalt::core::mf57::Mf57Status g_mf57_status = basalt::core::mf57::Mf57Status::Disabled;

#ifdef _WIN32
using Status=basalt::core::mf57::Mf57Status;
basalt::core::detail::Mf57To59CheckedAbi<Status> g_abi("mf57_glm5next_pack_host","mf57_glm5next_pack_host_abi");
bool mf57_run(std::vector<uint8_t>& in,std::vector<uint8_t>& out,std::string&) {
    auto fail=[](Status s){g_mf57_status=s;return false;};
    if(!basalt::core::mf57::blood_mf57_enabled())return fail(Status::Disabled);
    if(in.size()<16||out.size()!=8)return fail(Status::Truncated);
    const auto mode=rd_u64(in.data(),0);
    constexpr size_t sizes[]={48,64,48,48,32,32,24};
    if(mode>=7)return fail(Status::Unsupported);
    if(in.size()!=sizes[mode])return fail(Status::Truncated);
    const uint64_t a=rd_u64(in.data(),8),b=in.size()>=16?rd_u64(in.data(),16):0,
                   c=in.size()>=24?rd_u64(in.data(),24):0,d=in.size()>=32?rd_u64(in.data(),32):0,
                   e=in.size()>=40?rd_u64(in.data(),40):0,f=in.size()>=48?rd_u64(in.data(),48):0,
                   g=in.size()>=56?rd_u64(in.data(),56):0;
    uint64_t expected[4]{};
    switch(mode){
    case 0: // clamp_array(j_present, j_null, j_is_array, j_count, n): a=j_present, b=j_null, c=j_is_array, d=j_count, e=n
        expected[0]=(!a||b)?1:((!c||d!=e)?0:1);
        break;
    case 1: { // read_expert_layout_line(l, n_layers, version, gu, d, up, n_expert): a=l, b=n_layers, c=version, d=gu, e=d, f=up, g=n_expert
        int64_t l=(int64_t)a, n_layers=(int64_t)b, version=(int64_t)c, n_expert=(int64_t)g;
        uint64_t gu=d, dd=e, up=f;
        expected[0]=(l<0||l>=n_layers)?0:
                 (version>=7&&up==0xFFFFFFFFFFFFFFFFull)?0:
                 (version>=7&&up!=gu)?0:
                 (gu==0||dd==0)?0:
                 (n_expert<1)?0:1;
        break;
    }
    case 2: { // read_pool_index_row(kind, ne0, off, bytes, section_bytes): a=kind, b=ne0, c=off, d=bytes, e=section_bytes
        int64_t ne0=(int64_t)b; uint64_t kind=a, off=c, bytes=d, section_bytes=e;
        expected[0]=(kind==0)?0:((kind!=2||ne0<=0||off>section_bytes||bytes>section_bytes-off)?2:1);
        break;
    }
    case 3: { // read_pool_index_header(version, declared, rows, pool_bytes, section_bytes): a=version, b=declared, c=rows, d=pool_bytes, e=section_bytes
        int64_t version=(int64_t)a, declared=(int64_t)b, rows=(int64_t)c;
        expected[0]=(version!=3||declared!=rows||d!=e)?0:1;
        break;
    }
    case 4: { // geometry(n_layers, n_embd, kinds_size): a=n_layers, b=n_embd, c=kinds_size
        int64_t n_layers=(int64_t)a, n_embd=(int64_t)b, kinds_size=(int64_t)c;
        expected[0]=(n_layers<=0||n_embd<=0||kinds_size!=n_layers)?0:1;
        break;
    }
    case 5: { // expert_gating(present, is_number, num): a=present, b=is_number, c=num
        int64_t num=(int64_t)c;
        expected[0]=(!a||!b)?1:(num!=2?0:1);
        break;
    }
    case 6: // mtp_pair(experts_empty, dense_empty): a=experts_empty, b=dense_empty
        expected[0]=(a!=b)?0:1;
        break;
    }
    g_mf57_status=g_abi.run(in.data(),in.size(),out.data(),out.size(),expected);
    if(g_mf57_status!=Status::Ok)return false;
    g_mf57_calls.fetch_add(1,std::memory_order_relaxed);return true;
}
#endif
}  // namespace

namespace basalt::core::mf57 {

bool blood_mf57_enabled() {
#if defined(BLOOD_MF57_GLM5NEXT_PACK_HOST) && BLOOD_MF57_GLM5NEXT_PACK_HOST
    const char* e=std::getenv("BLOOD_MF57_GLM5NEXT_PACK_HOST");return e && std::strcmp(e,"1")==0;
#else
    return false;
#endif
}
Mf57Status last_status() { return g_mf57_status; }
uint64_t call_count() { return g_mf57_calls.load(std::memory_order_relaxed); }

int64_t blood_clamp_array_validate(uint64_t j_present, uint64_t j_null, uint64_t j_is_array, uint64_t j_count, uint64_t n) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, j_present);
    wr_u64(in.data(), 16, j_null);
    wr_u64(in.data(), 24, j_is_array);
    wr_u64(in.data(), 32, j_count);
    wr_u64(in.data(), 40, n);
    if (!mf57_run(in, out, err)) return 1;   // stock fallback: 1 (ok, no clamp -- the stock clamp_array returns true for absent/null).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) j_present; (void) j_null; (void) j_is_array; (void) j_count; (void) n; return 1;
#endif
}

int64_t blood_read_expert_layout_line_validate(int64_t l, int64_t n_layers, int64_t version, uint64_t gu, uint64_t d,
                                                uint64_t up, int64_t n_expert) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) l);
    wr_u64(in.data(), 16, (uint64_t) n_layers);
    wr_u64(in.data(), 24, (uint64_t) version);
    wr_u64(in.data(), 32, gu);
    wr_u64(in.data(), 40, d);
    wr_u64(in.data(), 48, up);
    wr_u64(in.data(), 56, (uint64_t) n_expert);
    if (!mf57_run(in, out, err)) return 1;   // stock fallback: 1 (ok -- the stock read_expert_layout_line returns true for a valid line).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) l; (void) n_layers; (void) version; (void) gu; (void) d; (void) up; (void) n_expert; return 1;
#endif
}

int64_t blood_read_pool_index_row_validate(uint64_t kind, int64_t ne0, uint64_t off, uint64_t bytes, uint64_t section_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, kind);
    wr_u64(in.data(), 16, (uint64_t) ne0);
    wr_u64(in.data(), 24, off);
    wr_u64(in.data(), 32, bytes);
    wr_u64(in.data(), 40, section_bytes);
    if (!mf57_run(in, out, err)) return 1;   // stock fallback: 1 (ok -- the stock read_pool_index_row returns true for a valid row; kind==0 -> skip, kind!=2 -> fail handled by the consumer).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) kind; (void) ne0; (void) off; (void) bytes; (void) section_bytes; return 1;
#endif
}

int64_t blood_read_pool_index_header_validate(int64_t version, int64_t declared, int64_t rows, uint64_t pool_bytes,
                                               uint64_t section_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) version);
    wr_u64(in.data(), 16, (uint64_t) declared);
    wr_u64(in.data(), 24, (uint64_t) rows);
    wr_u64(in.data(), 32, pool_bytes);
    wr_u64(in.data(), 40, section_bytes);
    if (!mf57_run(in, out, err)) return 1;   // stock fallback: 1 (ok).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) version; (void) declared; (void) rows; (void) pool_bytes; (void) section_bytes; return 1;
#endif
}

int64_t blood_geometry_validate(int64_t n_layers, int64_t n_embd, int64_t kinds_size) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) n_layers);
    wr_u64(in.data(), 16, (uint64_t) n_embd);
    wr_u64(in.data(), 24, (uint64_t) kinds_size);
    if (!mf57_run(in, out, err)) return 1;   // stock fallback: 1 (ok).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) n_layers; (void) n_embd; (void) kinds_size; return 1;
#endif
}

int64_t blood_expert_gating_validate(uint64_t present, uint64_t is_number, int64_t num) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, present);
    wr_u64(in.data(), 16, is_number);
    wr_u64(in.data(), 24, (uint64_t) num);
    if (!mf57_run(in, out, err)) return 1;   // stock fallback: 1 (ok, absent).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) present; (void) is_number; (void) num; return 1;
#endif
}

int64_t blood_mtp_pair_validate(uint64_t experts_empty, uint64_t dense_empty) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, experts_empty);
    wr_u64(in.data(), 16, dense_empty);
    if (!mf57_run(in, out, err)) return 1;   // stock fallback: 1 (ok).
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) experts_empty; (void) dense_empty; return 1;
#endif
}

}  // namespace basalt::core::mf57