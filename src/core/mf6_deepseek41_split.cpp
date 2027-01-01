// src/core/mf6_deepseek41_split.cpp - the MF6 DeepSeek-V4.1 GPU-mode split / layer-cache planning Blood ABI
// bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood mf6_deepseek41_split export
// expects and hands the decision back. The stock deepseek41 model_split_plan.cpp (layer_cache_bytes, split_spec) +
// layer_ops.hpp (index_source) consume it under BLOOD_MF6_DEEPSEEK41_SPLIT=1; a missing DLL or a Blood error falls
// back to stock (safe).
#include "basalt/core/mf6_deepseek41_split.hpp"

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

std::atomic<uint64_t> g_mf6_calls{0};
thread_local basalt::core::mf6::Mf6Status g_mf6_status = basalt::core::mf6::Mf6Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf6Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf6Fn g_mf6 = nullptr;
bool g_mf6_tried = false;
bool mf6_load(std::string& err) {
    if (g_mf6 != nullptr) return true;
    if (g_mf6_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf6_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF6_DEEPSEEK41_SPLIT=1 but blood_m193.dll did not load"; return false; }
    g_mf6 = (Mf6Fn) GetProcAddress(h, "mf6_deepseek41_split");
    if (g_mf6 == nullptr) { err = "blood_m193.dll is missing mf6_deepseek41_split"; return false; }
    return true;
}
bool mf6_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out = 0) {
    using basalt::core::mf6::Mf6Status;
    if (!mf6_load(err)) { g_mf6_status = Mf6Status::DllFail; return false; }
    if (expect_out != 0 && out.size() < expect_out) { g_mf6_status = Mf6Status::Truncated; return false; }   // M284 sync: truncated output -> stock fallback
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf6(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf6_status = Mf6Status::Exc; err = "Blood mf6 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf6_status = Mf6Status::Ok;
        g_mf6_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf6 typed unsupported";
        g_mf6_status = Mf6Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf6 plan failed";
    g_mf6_status = Mf6Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf6 {

bool blood_mf6_enabled() {
    const char* e = std::getenv("BLOOD_MF6_DEEPSEEK41_SPLIT");
    return e != nullptr && std::string(e) == "1";
}
Mf6Status last_status() { return g_mf6_status; }
uint64_t call_count() { return g_mf6_calls.load(std::memory_order_relaxed); }

uint64_t blood_layer_cache_bytes(uint64_t k_window_slots, uint64_t win_row_bytes, uint64_t ratio, bool owns_cache,
                                 uint64_t rows, uint64_t latent_row_bytes, uint64_t index_row_bytes, uint64_t k_latent,
                                 uint64_t compress_workspace_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(80, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, k_window_slots);
    wr_u64(in.data(), 16, win_row_bytes);
    wr_u64(in.data(), 24, ratio);
    wr_u64(in.data(), 32, owns_cache ? 1 : 0);
    wr_u64(in.data(), 40, rows);
    wr_u64(in.data(), 48, latent_row_bytes);
    wr_u64(in.data(), 56, index_row_bytes);
    wr_u64(in.data(), 64, k_latent);
    wr_u64(in.data(), 72, compress_workspace_bytes);
    if (!mf6_run(in, out, err, 8)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) k_window_slots; (void) win_row_bytes; (void) ratio; (void) owns_cache; (void) rows; (void) latent_row_bytes; (void) index_row_bytes; (void) k_latent; (void) compress_workspace_bytes; return 0;
#endif
}

uint64_t blood_split_layer_bytes(uint64_t tensor_layer_bytes, uint64_t layer_cache_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, tensor_layer_bytes);
    wr_u64(in.data(), 16, layer_cache_bytes);
    if (!mf6_run(in, out, err, 8)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) tensor_layer_bytes; (void) layer_cache_bytes; return 0;
#endif
}

int blood_index_source(int64_t il) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) il);
    if (!mf6_run(in, out, err, 8)) return -1;
    return (int) (int64_t) rd_u64(out.data(), 0);
#else
    (void) il; return -1;
#endif
}

SplitFixed blood_split_fixed(uint64_t k_split_prompt_floor, uint64_t ws_bytes, uint64_t card0_side, uint64_t head_side) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, k_split_prompt_floor);
    wr_u64(in.data(), 16, ws_bytes);
    wr_u64(in.data(), 24, card0_side);
    wr_u64(in.data(), 32, head_side);
    SplitFixed s;
    if (!mf6_run(in, out, err, 16)) return s;
    s.fixed0 = rd_u64(out.data(), 0);
    s.fixed1 = rd_u64(out.data(), 8);
    return s;
#else
    (void) k_split_prompt_floor; (void) ws_bytes; (void) card0_side; (void) head_side; return {};
#endif
}

uint64_t blood_per_moe_weight(uint64_t room_total, uint64_t base_total, uint64_t n_moe) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, room_total);
    wr_u64(in.data(), 16, base_total);
    wr_u64(in.data(), 24, n_moe);
    if (!mf6_run(in, out, err, 8)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) room_total; (void) base_total; (void) n_moe; return 0;
#endif
}

DsparkSplit blood_dspark_split_bytes(uint64_t dsp, uint64_t k_drafter_scratch, uint64_t output_weight_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, dsp);
    wr_u64(in.data(), 16, k_drafter_scratch);
    wr_u64(in.data(), 24, output_weight_bytes);
    DsparkSplit s;
    if (!mf6_run(in, out, err, 16)) return s;
    s.dsp_head = rd_u64(out.data(), 0);
    s.dsp_card0 = rd_u64(out.data(), 8);
    return s;
#else
    (void) dsp; (void) k_drafter_scratch; (void) output_weight_bytes; return {};
#endif
}

}  // namespace basalt::core::mf6
