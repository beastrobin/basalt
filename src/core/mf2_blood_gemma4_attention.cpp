// src/core/mf2_blood_gemma4_attention.cpp - the MF2 Gemma 4 attention-window + layer-shape + VRAM-room +
// attention-plane Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure
// Blood mf2_gemma4_attention export expects and hands the decision back. The stock gemma4 pack.hpp
// Geometry::shape / vram_room.hpp compute_vram_room / kernels.hpp key_plane_bytes (free of CUDA) consume it
// under BLOOD_MF2_GEMMA4_ATTENTION=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf2_blood_gemma4_attention.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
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
void wr_f64(uint8_t* b, size_t off, double v) { uint64_t u; memcpy(&u, &v, 8); wr_u64(b, off, u); }

std::atomic<uint64_t> g_mf2_calls{0};
thread_local basalt::core::mf2::Mf2Status g_mf2_status = basalt::core::mf2::Mf2Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf2Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf2Fn g_mf2 = nullptr;
bool g_mf2_tried = false;
bool mf2_load(std::string& err) {
    if (g_mf2 != nullptr) return true;
    if (g_mf2_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf2_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF2_GEMMA4_ATTENTION=1 but blood_m193.dll did not load"; return false; }
    g_mf2 = (Mf2Fn) GetProcAddress(h, "mf2_gemma4_attention");
    if (g_mf2 == nullptr) { err = "blood_m193.dll is missing mf2_gemma4_attention"; return false; }
    return true;
}
bool mf2_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out = 0) {
    using basalt::core::mf2::Mf2Status;
    if (!mf2_load(err)) { g_mf2_status = Mf2Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf2(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf2_status = Mf2Status::Exc; err = "Blood mf2 dispatch threw"; return false;
    }
    if (rc == 0) {
        // M289: a too-short output buffer is a Truncated infra failure (Mf2Status carried Truncated but it
        // was never set) - the consumer falls back to stock, the partial plan is not read as Ok.
        if (expect_out != 0 && out.size() < expect_out) { g_mf2_status = Mf2Status::Truncated; return false; }
        g_mf2_status = Mf2Status::Ok;
        g_mf2_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: the Blood cannot make this decision exactly -> stock fallback, NOT success.
        if (err.empty()) err = "Blood mf2 typed unsupported";
        g_mf2_status = Mf2Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf2 plan failed";
    g_mf2_status = Mf2Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf2 {

bool blood_mf2_enabled() {
    const char* e = std::getenv("BLOOD_MF2_GEMMA4_ATTENTION");
    return e != nullptr && std::string(e) == "1";
}
Mf2Status last_status() { return g_mf2_status; }
uint64_t call_count() { return g_mf2_calls.load(std::memory_order_relaxed); }

LayerShapeM blood_layer_shape(bool is_swa, int n_head, int n_kv_swa, int n_kv_full, int hd_swa, int hd_full,
                              int window, bool k_eq_v, float partial_rotary) {
#ifdef _WIN32
    std::vector<uint8_t> in(80, 0), out(40, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, is_swa ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) n_head);
    wr_u64(in.data(), 24, (uint64_t) n_kv_swa);
    wr_u64(in.data(), 32, (uint64_t) n_kv_full);
    wr_u64(in.data(), 40, (uint64_t) hd_swa);
    wr_u64(in.data(), 48, (uint64_t) hd_full);
    wr_u64(in.data(), 56, (uint64_t) window);
    wr_u64(in.data(), 64, k_eq_v ? 1 : 0);
    wr_f64(in.data(), 72, (double) partial_rotary);   // the C++ float promoted exactly to f64.
    LayerShapeM s;
    if (!mf2_run(in, out, err, 40)) return s;   // M289: layer_shape expects 40 out bytes
    s.n_kv = (int) rd_u64(out.data(), 0);
    s.hd = (int) rd_u64(out.data(), 8);
    s.rot = (int) rd_u64(out.data(), 16);
    s.window = (int) rd_u64(out.data(), 24);
    s.one = rd_u64(out.data(), 32) != 0;
    return s;
#else
    (void) is_swa; (void) n_head; (void) n_kv_swa; (void) n_kv_full; (void) hd_swa; (void) hd_full;
    (void) window; (void) k_eq_v; (void) partial_rotary; return {};
#endif
}

VramRoomM blood_vram_room(uint64_t avail_after_spare, uint64_t raw_free, uint64_t card_spare, uint64_t vision_room) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, avail_after_spare);
    wr_u64(in.data(), 16, raw_free);
    wr_u64(in.data(), 24, card_spare);
    wr_u64(in.data(), 32, vision_room);
    VramRoomM r;
    if (!mf2_run(in, out, err, 16)) return r;   // M289: vram_room expects 16 out bytes
    r.avail = rd_u64(out.data(), 0);
    r.plan_free = rd_u64(out.data(), 8);
    return r;
#else
    (void) avail_after_spare; (void) raw_free; (void) card_spare; (void) vision_room; return {};
#endif
}

uint64_t blood_key_plane_bytes(int n_head, int n_kv, int hd, int rows, int64_t keys) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) n_head);
    wr_u64(in.data(), 16, (uint64_t) n_kv);
    wr_u64(in.data(), 24, (uint64_t) hd);
    wr_u64(in.data(), 32, (uint64_t) rows);
    wr_u64(in.data(), 40, (uint64_t) keys);
    if (!mf2_run(in, out, err, 8)) return 0;   // M289: key_plane_bytes expects 8 out bytes
    return rd_u64(out.data(), 0);
#else
    (void) n_head; (void) n_kv; (void) hd; (void) rows; (void) keys; return 0;
#endif
}

uint64_t blood_typed_unsupported() {
#ifdef _WIN32
    std::vector<uint8_t> in(8, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 7);   // mode 7: the Blood returns rc = 2 (typed unsupported).
    if (!mf2_run(in, out, err, 8)) return 0;   // M289: typed_unsupported expects 8 out bytes   // mf2_run sets Unsupported (rc = 2), does NOT count it as success.
    return rd_u64(out.data(), 0);
#else
    return 0;
#endif
}

}  // namespace basalt::core::mf2
