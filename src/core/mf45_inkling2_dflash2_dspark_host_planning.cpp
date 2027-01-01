// src/core/mf45_inkling2_dflash2_dspark_host_planning.cpp - the MF45 Inkling2 dflash2/dspark host planning + effective metadata
// Blood ABI bridge. Loads blood_m193.dll once, packs each mode's flat input the pure Blood
// mf45_inkling2_dflash2_dspark_host_planning export expects and hands the decision back. The stock inkling2 dflash2.cpp
// (dflash2_plan, dflash2_session_bytes, dflash2_pool_bytes, load_draft_vocab) + meta.hpp (validate_meta, describe_meta)
// consume it under BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING=1; a missing DLL or a Blood error falls back to stock
// (safe).
#include "basalt/core/mf45_inkling2_dflash2_dspark_host_planning.hpp"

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

std::atomic<uint64_t> g_mf45_calls{0};
thread_local basalt::core::mf45::Mf45Status g_mf45_status = basalt::core::mf45::Mf45Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf45Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf45Fn g_mf45 = nullptr;
bool g_mf45_tried = false;
bool mf45_load(std::string& err) {
    if (g_mf45 != nullptr) return true;
    if (g_mf45_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf45_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING=1 but blood_m193.dll did not load"; return false; }
    g_mf45 = (Mf45Fn) GetProcAddress(h, "mf45_inkling2_dflash2_dspark_host_planning");
    if (g_mf45 == nullptr) { err = "blood_m193.dll is missing mf45_inkling2_dflash2_dspark_host_planning"; return false; }
    return true;
}
bool mf45_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf45::Mf45Status;
    if (!mf45_load(err)) { g_mf45_status = Mf45Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf45(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf45_status = Mf45Status::Exc; err = "Blood mf45 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf45_status = Mf45Status::Ok;
        g_mf45_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf45 typed unsupported";
        g_mf45_status = Mf45Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf45 plan failed";
    g_mf45_status = Mf45Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf45 {

bool blood_mf45_enabled() {
    const char* e = std::getenv("BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING");
    return e != nullptr && std::string(e) == "1";
}
Mf45Status last_status() { return g_mf45_status; }
uint64_t call_count() { return g_mf45_calls.load(std::memory_order_relaxed); }

uint64_t blood_dflash2_plan_validate(int64_t n_layers, int64_t kDf2MaxLayers, int64_t block, int64_t kDf2Block, int64_t n_head,
                                     int64_t kDf2Heads, int64_t n_head_kv, int64_t kDf2KvHeads, int64_t head_dim,
                                     int64_t kDf2HeadDim, int64_t conv_kernel, int64_t conv_group, int64_t kDf2ConvGroup,
                                     int64_t selector_rank, int64_t kDf2Rank, int64_t selector_top_k, int64_t kDf2TopK,
                                     int64_t n_ff, int64_t window, int64_t mask_id, int64_t n_vocab, int64_t targets_size,
                                     int64_t kDf2Targets, int64_t n_embd, int64_t kE) {
#ifdef _WIN32
    std::vector<uint8_t> in(208, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) n_layers);
    wr_u64(in.data(), 16, (uint64_t) kDf2MaxLayers);
    wr_u64(in.data(), 24, (uint64_t) block);
    wr_u64(in.data(), 32, (uint64_t) kDf2Block);
    wr_u64(in.data(), 40, (uint64_t) n_head);
    wr_u64(in.data(), 48, (uint64_t) kDf2Heads);
    wr_u64(in.data(), 56, (uint64_t) n_head_kv);
    wr_u64(in.data(), 64, (uint64_t) kDf2KvHeads);
    wr_u64(in.data(), 72, (uint64_t) head_dim);
    wr_u64(in.data(), 80, (uint64_t) kDf2HeadDim);
    wr_u64(in.data(), 88, (uint64_t) conv_kernel);
    wr_u64(in.data(), 96, (uint64_t) conv_group);
    wr_u64(in.data(), 104, (uint64_t) kDf2ConvGroup);
    wr_u64(in.data(), 112, (uint64_t) selector_rank);
    wr_u64(in.data(), 120, (uint64_t) kDf2Rank);
    wr_u64(in.data(), 128, (uint64_t) selector_top_k);
    wr_u64(in.data(), 136, (uint64_t) kDf2TopK);
    wr_u64(in.data(), 144, (uint64_t) n_ff);
    wr_u64(in.data(), 152, (uint64_t) window);
    wr_u64(in.data(), 160, (uint64_t) mask_id);
    wr_u64(in.data(), 168, (uint64_t) n_vocab);
    wr_u64(in.data(), 176, (uint64_t) targets_size);
    wr_u64(in.data(), 184, (uint64_t) kDf2Targets);
    wr_u64(in.data(), 192, (uint64_t) n_embd);
    wr_u64(in.data(), 200, (uint64_t) kE);
    if (!mf45_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_layers; (void) kDf2MaxLayers; (void) block; (void) kDf2Block; (void) n_head; (void) kDf2Heads; (void) n_head_kv;
    (void) kDf2KvHeads; (void) head_dim; (void) kDf2HeadDim; (void) conv_kernel; (void) conv_group; (void) kDf2ConvGroup;
    (void) selector_rank; (void) kDf2Rank; (void) selector_top_k; (void) kDf2TopK; (void) n_ff; (void) window; (void) mask_id;
    (void) n_vocab; (void) targets_size; (void) kDf2Targets; (void) n_embd; (void) kE; return 0;
#endif
}

uint64_t blood_dflash2_targets_validate(uint64_t targets_in_order, uint64_t last_target_is_final) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, targets_in_order);
    wr_u64(in.data(), 16, last_target_is_final);
    if (!mf45_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) targets_in_order; (void) last_target_is_final; return 0;
#endif
}

uint64_t blood_dflash2_session_bytes(uint64_t present) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, present);
    if (!mf45_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) present; return 0;
#endif
}

uint64_t blood_dflash2_pool_bytes(uint64_t ring_cells, uint64_t positions, uint64_t kDf2Block, uint64_t kDf2KV,
                                  uint64_t n_layers, uint64_t gran) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, ring_cells);
    wr_u64(in.data(), 16, positions);
    wr_u64(in.data(), 24, kDf2Block);
    wr_u64(in.data(), 32, kDf2KV);
    wr_u64(in.data(), 40, n_layers);
    wr_u64(in.data(), 48, gran);
    if (!mf45_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) ring_cells; (void) positions; (void) kDf2Block; (void) kDf2KV; (void) n_layers; (void) gran; return 0;
#endif
}

uint64_t blood_load_draft_vocab_validate(uint64_t path_is_none) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, path_is_none);
    if (!mf45_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) path_is_none; return 0;
#endif
}

uint64_t blood_validate_meta_arch(uint64_t arch_ok, uint64_t keys_nonzero) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, arch_ok);
    wr_u64(in.data(), 16, keys_nonzero);
    if (!mf45_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) arch_ok; (void) keys_nonzero; return 0;
#endif
}

uint64_t blood_describe_meta_n_vocab(uint64_t has_tokens, uint64_t n_vocab) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, has_tokens);
    wr_u64(in.data(), 16, n_vocab);
    if (!mf45_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) has_tokens; (void) n_vocab; return 0;
#endif
}

}  // namespace basalt::core::mf45
