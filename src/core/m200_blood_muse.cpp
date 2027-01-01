// src/core/m200_blood_muse.cpp - the M200 Muse meta Blood ABI bridge. Loads blood_m193.dll once,
// passes the meta section text + the pack's section table (fixed 48-byte records: name[32], offset,
// bytes) to the pure Blood m200_parse_muse_meta export, and hands the flat schedule back. The stock
// museglimmer::open_pack consumes it under BLOOD_M200_BLOOD_MUSE_META=1; a missing DLL or a Blood
// error is fatal (fail closed), never a silent fallback to the C++ parse.
#include "basalt/core/m200_blood_muse.hpp"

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
typedef uint64_t (*M200Fn)(const uint8_t*, size_t, const uint8_t*, size_t, uint8_t*, size_t, uint8_t*,
                           size_t);
M200Fn g_m200 = nullptr;
std::atomic<uint64_t> g_m200_calls{0};
bool g_m200_tried = false;

bool m200_load(std::string& err) {
    if (g_m200 != nullptr) return true;
    if (g_m200_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m200_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M200_BLOOD_MUSE_META=1 but blood_m193.dll did not load"; return false; }
    g_m200 = (M200Fn)GetProcAddress(h, "m200_parse_muse_meta");
    if (g_m200 == nullptr) { err = "blood_m193.dll is missing m200_parse_muse_meta"; return false; }
    return true;
}

uint64_t m200_rd(const uint8_t* b, size_t off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }
int64_t m200_rdi(const uint8_t* b, size_t off) { int64_t v = 0; memcpy(&v, b + off, 8); return v; }
double m200_rdf(const uint8_t* b, size_t off) { uint64_t v = m200_rd(b, off); double d = 0; memcpy(&d, &v, 8); return d; }

// generous flat-output capacity: geometry + swa + drafter + up to 16384 tensor records
const size_t M200_OUT_CAP = 176 + 8192 + 152 + (size_t) 16384 * 264;
}  // namespace

namespace basalt::core::m200 {

bool blood_meta_enabled() {
    const char* e = std::getenv("BLOOD_M200_BLOOD_MUSE_META");
    return e != nullptr && std::string(e) == "1";
}

bool blood_meta_plan(const std::string& meta_text, const std::vector<Section>& sections, Meta& out,
                     std::string& err) {
    if (!m200_load(err)) return false;
    // flat section table: [n u64] then n x {name[32] NUL-padded, offset u64, bytes u64}
    std::vector<uint8_t> secbuf(8 + sections.size() * 48, 0);
    uint64_t n = (uint64_t) sections.size();
    memcpy(secbuf.data(), &n, 8);
    for (size_t i = 0; i < sections.size(); ++i) {
        uint8_t* rec = secbuf.data() + 8 + i * 48;
        const std::string& nm = sections[i].name;
        size_t cn = nm.size() < 32 ? nm.size() : 32;
        memcpy(rec, nm.data(), cn);  // NUL padding: the buffer is zero-filled
        uint64_t off = sections[i].offset, bytes = sections[i].bytes;
        memcpy(rec + 32, &off, 8);
        memcpy(rec + 40, &bytes, 8);
    }
    std::vector<uint8_t> outbuf(M200_OUT_CAP, 0);
    std::vector<uint8_t> errbuf(512, 0);
    g_m200_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m200((const uint8_t*) meta_text.data(), meta_text.size(), secbuf.data(),
                               secbuf.size(), outbuf.data(), outbuf.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood Muse meta plan failed";
        return false;
    }
    // geometry header [0..176)
    Geometry& g = out.geo;
    g.n_layers = m200_rdi(outbuf.data(), 0);
    g.n_embd = m200_rdi(outbuf.data(), 8);
    g.n_ff = m200_rdi(outbuf.data(), 16);
    g.n_head = m200_rdi(outbuf.data(), 24);
    g.n_kv = m200_rdi(outbuf.data(), 32);
    g.hd = m200_rdi(outbuf.data(), 40);
    g.window = m200_rdi(outbuf.data(), 48);
    g.n_vocab = m200_rdi(outbuf.data(), 56);
    g.context_length = m200_rdi(outbuf.data(), 64);
    g.image_token = m200_rdi(outbuf.data(), 72);
    g.rms_eps = m200_rdf(outbuf.data(), 80);
    g.post_eps = m200_rdf(outbuf.data(), 88);
    g.q_scale = m200_rdf(outbuf.data(), 96);
    g.rope_base = m200_rdf(outbuf.data(), 104);
    g.out_mult = m200_rdf(outbuf.data(), 112);
    g.softcap = m200_rdf(outbuf.data(), 120);
    g.has_dflash = m200_rd(outbuf.data(), 128) != 0;
    const uint64_t swa_len = m200_rd(outbuf.data(), 136);
    out.has_stq = m200_rd(outbuf.data(), 144) != 0;
    out.stq_w16 = m200_rd(outbuf.data(), 152) != 0;
    out.stq_w18 = m200_rd(outbuf.data(), 160) != 0;
    const uint64_t n_tensors = m200_rd(outbuf.data(), 168);
    // swa bytes at [176..)
    g.swa.assign((size_t) swa_len, false);
    for (uint64_t i = 0; i < swa_len; ++i) g.swa[(size_t) i] = outbuf[176 + (size_t) i] != 0;
    size_t cur = 176 + (size_t) swa_len;
    // drafter block (if any), 152 bytes
    if (g.has_dflash) {
        g.d_layers = m200_rdi(outbuf.data(), cur);
        g.d_block = m200_rdi(outbuf.data(), cur + 8);
        g.d_mask_id = m200_rdi(outbuf.data(), cur + 16);
        g.d_conv_kernel = m200_rdi(outbuf.data(), cur + 24);
        g.d_conv_group = m200_rdi(outbuf.data(), cur + 32);
        g.d_rank = m200_rdi(outbuf.data(), cur + 40);
        g.d_top_k = m200_rdi(outbuf.data(), cur + 48);
        g.d_window = m200_rdi(outbuf.data(), cur + 56);
        g.d_n_head = m200_rdi(outbuf.data(), cur + 64);
        g.d_n_kv = m200_rdi(outbuf.data(), cur + 72);
        g.d_hd = m200_rdi(outbuf.data(), cur + 80);
        g.d_n_ff = m200_rdi(outbuf.data(), cur + 88);
        g.d_rope = m200_rdf(outbuf.data(), cur + 96);
        g.d_eps = m200_rdf(outbuf.data(), cur + 104);
        g.d_targets.assign(5, 0);
        for (int i = 0; i < 5; ++i) g.d_targets[(size_t) i] = m200_rdi(outbuf.data(), cur + 112 + (size_t) i * 8);
        cur += 152;
    }
    // tensor records (264 bytes each)
    out.tensors.resize((size_t) n_tensors);
    for (uint64_t t = 0; t < n_tensors; ++t) {
        const uint8_t* r = outbuf.data() + cur + (size_t) t * 264;
        Tensor& tt = out.tensors[(size_t) t];
        char name[129];
        memcpy(name, r, 128);
        name[128] = 0;
        tt.name = name;
        tt.type = m200_rdi(r, 128);
        const uint64_t shape_count = m200_rd(r, 136);
        tt.shape.resize((size_t) shape_count);
        for (uint64_t s = 0; s < shape_count && s < 8; ++s) tt.shape[(size_t) s] = m200_rd(r, 144 + (size_t) s * 8);
        tt.bytes = m200_rd(r, 208);
        char sec[33];
        memcpy(sec, r + 216, 32);
        sec[32] = 0;
        tt.section = sec;
        tt.offset = m200_rd(r, 248);
        tt.rate_n = m200_rdi(r, 256);
    }
    return true;
}

uint64_t call_count() { return g_m200_calls.load(std::memory_order_relaxed); }

}  // namespace basalt::core::m200

#else
namespace basalt::core::m200 {
bool blood_meta_enabled() { return false; }
bool blood_meta_plan(const std::string&, const std::vector<Section>&, Meta&, std::string& err) {
    err = "BLOOD_M200_BLOOD_MUSE_META=1 but this build has no blood_m193.dll";
    return false;
}
uint64_t call_count() { return 0; }
}  // namespace basalt::core::m200
#endif