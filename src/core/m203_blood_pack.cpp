// src/core/m203_blood_pack.cpp - the M203 .basalt header Blood ABI bridge. Loads blood_m193.dll
// once, passes part 1's 65536-byte header + the concatenated part heads (parts 2..n_parts, read by
// C's file handles / pread) to the pure Blood m203_basalt_header export (reusing the M175/M180
// BASALTMF gate + section walk), and hands the validated section plan back. The stock
// ModelFile::open consumes it under BLOOD_M203_BLOOD_PACK=1; a missing DLL or a Blood error is
// fatal (fail closed), never a silent fallback to the C++ parse.
#include "basalt/core/m203_blood_pack.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace {
typedef uint64_t (*M203Fn)(const uint8_t*, size_t, uint64_t, const uint8_t*, size_t, int64_t, uint8_t*,
                           size_t, uint8_t*, size_t);
M203Fn g_m203 = nullptr;
std::atomic<uint64_t> g_m203_calls{0};
bool g_m203_tried = false;

bool m203_load(std::string& err) {
    if (g_m203 != nullptr) return true;
    if (g_m203_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m203_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M203_BLOOD_PACK=1 but blood_m193.dll did not load"; return false; }
    g_m203 = (M203Fn)GetProcAddress(h, "m203_basalt_header");
    if (g_m203 == nullptr) { err = "blood_m193.dll is missing m203_basalt_header"; return false; }
    return true;
}

uint64_t m203_rd(const uint8_t* b, size_t off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }
}  // namespace

namespace basalt::core::m203 {

bool blood_pack_enabled() {
    const char* e = std::getenv("BLOOD_M203_BLOOD_PACK");
    return e != nullptr && std::string(e) == "1";
}

bool blood_pack_plan(const std::vector<uint8_t>& head, uint64_t actual,
                     const std::vector<uint8_t>& part_heads, int64_t n_parts, PackPlan& out,
                     std::string& err) {
    if (!m203_load(err)) return false;
    if (head.size() < 65536) { err = "head too short"; return false; }
    const uint32_t n_sections = *(const uint32_t*)(head.data() + 12);
    // flat out: [0..64) scalars+pack_id, [64..64+8*n_parts) part_bytes, then n_sections x 88.
    const size_t out_sz = 64 + (size_t) n_parts * 8 + (size_t) n_sections * 88 + 64;
    std::vector<uint8_t> outbuf(out_sz, 0);
    std::vector<uint8_t> errbuf(512, 0);
    g_m203_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m203(head.data(), head.size(), actual, part_heads.data(), part_heads.size(),
                               n_parts, outbuf.data(), outbuf.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood .basalt header plan failed";
        return false;
    }
    out.file_bytes = m203_rd(outbuf.data(), 0);
    out.n_parts = m203_rd(outbuf.data(), 8);
    out.extra_parts = m203_rd(outbuf.data(), 16);
    const uint64_t ns = m203_rd(outbuf.data(), 24);
    out.pack_id.assign((const char*) outbuf.data() + 32, 32);
    out.part_bytes.resize((size_t) out.n_parts);
    for (uint64_t i = 0; i < out.n_parts; ++i) out.part_bytes[(size_t) i] = m203_rd(outbuf.data(), 64 + (size_t) i * 8);
    const uint8_t* sec = outbuf.data() + 64 + (size_t) out.n_parts * 8;
    out.sections.resize((size_t) ns);
    for (uint64_t i = 0; i < ns; ++i) {
        const uint8_t* r = sec + (size_t) i * 88;
        SectionPlan& s = out.sections[(size_t) i];
        char name[65];
        memcpy(name, r, 64);
        name[64] = 0;
        s.name = name;
        s.offset = m203_rd(r, 64);
        s.bytes = m203_rd(r, 72);
        s.part = m203_rd(r, 80);
    }
    return true;
}

uint64_t call_count() { return g_m203_calls.load(std::memory_order_relaxed); }

}  // namespace basalt::core::m203

#else
namespace basalt::core::m203 {
bool blood_pack_enabled() { return false; }
bool blood_pack_plan(const std::vector<uint8_t>&, uint64_t, const std::vector<uint8_t>&, int64_t,
                     PackPlan&, std::string& err) {
    err = "BLOOD_M203_BLOOD_PACK=1 but this build has no blood_m193.dll";
    return false;
}
uint64_t call_count() { return 0; }
}  // namespace basalt::core::m203
#endif