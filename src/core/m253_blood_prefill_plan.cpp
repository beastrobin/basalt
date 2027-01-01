// src/core/m253_blood_prefill_plan.cpp - the M253 deepseek41 prefill chunk sizing + memory scheduling
// Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// m253_prefill_plan export expects and hands the decision back. The stock prefillp
// (prefill_plan.hpp, free of CUDA) consumes it under BLOOD_M253_PREFILL_PLAN=1; a missing DLL or a
// Blood error is fatal (fail closed).
#include "basalt/core/m253_blood_prefill_plan.hpp"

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

std::atomic<uint64_t> g_m253_calls{0};
#ifdef _WIN32
typedef uint64_t (*M253Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M253Fn g_m253 = nullptr;
bool g_m253_tried = false;
bool m253_load(std::string& err) {
    if (g_m253 != nullptr) return true;
    if (g_m253_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m253_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M253_PREFILL_PLAN=1 but blood_m193.dll did not load"; return false; }
    g_m253 = (M253Fn) GetProcAddress(h, "m253_prefill_plan");
    if (g_m253 == nullptr) { err = "blood_m193.dll is missing m253_prefill_plan"; return false; }
    return true;
}
bool m253_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m253_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m253_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m253(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood prefill plan failed";
        return false;
    }
    return true;
}
// Packs the 13 Dims fields at in[8..112].
void pack_dims(std::vector<uint8_t>& in, const basalt::core::m253::PrefillDims& d) {
    wr_u64(in.data(), 8, (uint64_t) d.n_embd);
    wr_u64(in.data(), 16, (uint64_t) d.n_used);
    wr_u64(in.data(), 24, (uint64_t) d.n_expert);
    wr_u64(in.data(), 32, (uint64_t) d.n_ff_exp);
    wr_u64(in.data(), 40, (uint64_t) d.hc_coef);
    wr_u64(in.data(), 48, (uint64_t) d.hc_splits);
    wr_u64(in.data(), 56, (uint64_t) d.engram_cols);
    wr_u64(in.data(), 64, d.expert_blob_bytes);
    wr_u64(in.data(), 72, d.engram_row_bytes);
    wr_u64(in.data(), 80, d.attn_fixed_bytes);
    wr_u64(in.data(), 88, d.attn_token_bytes);
    wr_u64(in.data(), 96, d.stq_dq_bytes);
    wr_u64(in.data(), 104, d.native_experts ? 1 : 0);
}
#endif
}  // namespace

namespace basalt::core::m253 {

bool blood_prefill_plan_enabled() {
    const char* e = std::getenv("BLOOD_M253_PREFILL_PLAN");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m253_calls.load(std::memory_order_relaxed); }

uint64_t blood_plan_chunk(const PrefillDims& d, uint64_t free_bytes, uint64_t margin, int tokens, int max_chunk,
                          int min_chunk, int& chunk_out, int& error_code) {
#ifdef _WIN32
    std::vector<uint8_t> in(152, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    pack_dims(in, d);
    wr_u64(in.data(), 112, free_bytes);
    wr_u64(in.data(), 120, margin);
    wr_u64(in.data(), 128, (uint64_t) tokens);
    wr_u64(in.data(), 136, (uint64_t) max_chunk);
    wr_u64(in.data(), 144, (uint64_t) min_chunk);
    if (!m253_run(in, out, err)) { chunk_out = 0; error_code = 1; return 1; }
    chunk_out = (int) rd_u64(out.data(), 0);
    error_code = (int) rd_u64(out.data(), 8);
    return 0;
#else
    (void) d; (void) free_bytes; (void) margin; (void) tokens; (void) max_chunk; (void) min_chunk;
    chunk_out = 0; error_code = 1; return 1;
#endif
}

uint64_t blood_per_token_bytes(const PrefillDims& d) {
#ifdef _WIN32
    std::vector<uint8_t> in(112, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    pack_dims(in, d);
    if (!m253_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) d; return 0;
#endif
}

uint64_t blood_fixed_bytes(const PrefillDims& d, int chunk) {
#ifdef _WIN32
    std::vector<uint8_t> in(120, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    pack_dims(in, d);
    wr_u64(in.data(), 112, (uint64_t) chunk);
    if (!m253_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) d; (void) chunk; return 0;
#endif
}

uint64_t blood_workspace_bytes(const PrefillDims& d, int chunk) {
#ifdef _WIN32
    std::vector<uint8_t> in(120, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    pack_dims(in, d);
    wr_u64(in.data(), 112, (uint64_t) chunk);
    if (!m253_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) d; (void) chunk; return 0;
#endif
}

uint64_t blood_ahead_bytes(const PrefillDims& d) {
#ifdef _WIN32
    std::vector<uint8_t> in(112, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    pack_dims(in, d);
    if (!m253_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) d; return 0;
#endif
}

uint64_t blood_chunk_bytes(const PrefillDims& d, int chunk, int tokens) {
#ifdef _WIN32
    std::vector<uint8_t> in(128, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    pack_dims(in, d);
    wr_u64(in.data(), 112, (uint64_t) chunk);
    wr_u64(in.data(), 120, (uint64_t) tokens);
    if (!m253_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) d; (void) chunk; (void) tokens; return 0;
#endif
}

int64_t blood_stage_rows(int64_t n_used, int chunk, int64_t experts) {
#ifdef _WIN32
    std::vector<uint8_t> in(136, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 112, (uint64_t) n_used);
    wr_u64(in.data(), 120, (uint64_t) chunk);
    wr_u64(in.data(), 128, (uint64_t) experts);
    if (!m253_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) n_used; (void) chunk; (void) experts; return 0;
#endif
}

int blood_engram_stripe(int cap) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 7);
    wr_u64(in.data(), 8, (uint64_t) cap);
    if (!m253_run(in, out, err)) return 0;
    return (int) rd_u64(out.data(), 0);
#else
    (void) cap; return 0;
#endif
}

int blood_engram_scratch(int cap) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 8);
    wr_u64(in.data(), 8, (uint64_t) cap);
    if (!m253_run(in, out, err)) return 0;
    return (int) rd_u64(out.data(), 0);
#else
    (void) cap; return 0;
#endif
}

int64_t blood_keep_positions(int64_t backed, const std::vector<int>& ratios, int fmt) {
#ifdef _WIN32
    const uint64_t n = ratios.size();
    std::vector<uint8_t> in(32 + n * 8, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 9);
    wr_u64(in.data(), 8, (uint64_t) backed);
    wr_u64(in.data(), 16, n);
    wr_u64(in.data(), 24, (uint64_t) fmt);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 32 + i * 8, (uint64_t) ratios[i]);
    if (!m253_run(in, out, err)) return backed;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) backed; (void) ratios; (void) fmt; return backed;
#endif
}

// M255: the deepseek41 prefill peer / CPU split.
namespace {
void wr_f64(uint8_t* b, size_t off, double v) { uint64_t u; memcpy(&u, &v, 8); wr_u64(b, off, u); }
void pack_stq_dims(std::vector<uint8_t>& in, const StqPeerDimsM& d) {
    wr_u64(in.data(), 8, (uint64_t) d.n_embd);
    wr_u64(in.data(), 16, (uint64_t) d.n_ff);
    wr_u64(in.data(), 24, (uint64_t) d.max_tokens);
    wr_u64(in.data(), 32, (uint64_t) d.max_rows);
    wr_u64(in.data(), 40, d.max_blob_bytes);
    wr_u64(in.data(), 48, d.fused_scratch_bytes);
    wr_u64(in.data(), 56, d.fused_plan_bytes);
}
}  // namespace

StqPeerSplitM blood_plan_stq_peer_split(double link0, double rows0, double link1, double rows1, int n_tokens,
                                        int n_embd, int fused_rows, bool peer_f16_ok, double main_work,
                                        double main_bytes, const std::vector<StqPeerItemM>& peer_items,
                                        const std::vector<StqPeerItemM>& ram_items, bool peer_reduce) {
#ifdef _WIN32
    const uint64_t np = peer_items.size(), nr = ram_items.size();
    std::vector<uint8_t> in(112 + np * 24 + nr * 24, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 10);
    wr_f64(in.data(), 8, link0);
    wr_f64(in.data(), 16, rows0);
    wr_f64(in.data(), 24, link1);
    wr_f64(in.data(), 32, rows1);
    wr_u64(in.data(), 40, (uint64_t) n_tokens);
    wr_u64(in.data(), 48, (uint64_t) n_embd);
    wr_u64(in.data(), 56, (uint64_t) fused_rows);
    wr_u64(in.data(), 64, peer_f16_ok ? 1 : 0);
    wr_f64(in.data(), 72, main_work);
    wr_f64(in.data(), 80, main_bytes);
    wr_u64(in.data(), 88, peer_reduce ? 1 : 0);
    wr_u64(in.data(), 96, np);
    wr_u64(in.data(), 104, nr);
    for (uint64_t i = 0; i < np; ++i) {
        wr_u64(in.data(), 112 + i * 24, (uint64_t) peer_items[i].rows);
        wr_u64(in.data(), 112 + i * 24 + 8, peer_items[i].bytes);
        wr_u64(in.data(), 112 + i * 24 + 16, peer_items[i].from_ram ? 1 : 0);
    }
    for (uint64_t i = 0; i < nr; ++i) {
        wr_u64(in.data(), 112 + np * 24 + i * 24, (uint64_t) ram_items[i].rows);
        wr_u64(in.data(), 112 + np * 24 + i * 24 + 8, ram_items[i].bytes);
        wr_u64(in.data(), 112 + np * 24 + i * 24 + 16, ram_items[i].from_ram ? 1 : 0);
    }
    StqPeerSplitM s;
    if (!m253_run(in, out, err)) { s.peer_f16_ok = peer_f16_ok; return s; }
    s.peer_f16_ok = rd_u64(out.data(), 0) != 0;
    s.pull_from_peer = (size_t) rd_u64(out.data(), 8);
    s.give_from_ram = (size_t) rd_u64(out.data(), 16);
    return s;
#else
    (void) link0; (void) rows0; (void) link1; (void) rows1; (void) n_tokens; (void) n_embd; (void) fused_rows;
    (void) peer_f16_ok; (void) main_work; (void) main_bytes; (void) peer_items; (void) ram_items; (void) peer_reduce;
    return {};
#endif
}

int blood_cpu_prefill_take(const CpuPrefillRatesM& r, const std::vector<CpuExpertRowsM>& ram_rows,
                           int64_t main_rows, double main_bytes, double blob, double x_row_bytes,
                           double out_row_bytes, int max_cpu_rows, bool keep_one_gpu, int small_rows) {
#ifdef _WIN32
    const uint64_t n = ram_rows.size();
    std::vector<uint8_t> in(128 + n * 16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 11);
    wr_f64(in.data(), 8, r.link0);
    wr_f64(in.data(), 16, r.rows0);
    wr_f64(in.data(), 24, r.batch_base_s);
    wr_f64(in.data(), 32, r.batch_row_s);
    wr_f64(in.data(), 40, r.quant_tok_s);
    wr_u64(in.data(), 48, (uint64_t) r.max_t);
    wr_u64(in.data(), 56, (uint64_t) main_rows);
    wr_f64(in.data(), 64, main_bytes);
    wr_f64(in.data(), 72, blob);
    wr_f64(in.data(), 80, x_row_bytes);
    wr_f64(in.data(), 88, out_row_bytes);
    wr_u64(in.data(), 96, (uint64_t) max_cpu_rows);
    wr_u64(in.data(), 104, keep_one_gpu ? 1 : 0);
    wr_u64(in.data(), 112, (uint64_t) small_rows);
    wr_u64(in.data(), 120, n);
    for (uint64_t i = 0; i < n; ++i) {
        wr_u64(in.data(), 128 + i * 16, (uint64_t) ram_rows[i].pairs);
        wr_u64(in.data(), 128 + i * 16 + 8, (uint64_t) ram_rows[i].new_inputs);
    }
    if (!m253_run(in, out, err)) return 0;
    return (int) rd_u64(out.data(), 0);
#else
    (void) r; (void) ram_rows; (void) main_rows; (void) main_bytes; (void) blob; (void) x_row_bytes;
    (void) out_row_bytes; (void) max_cpu_rows; (void) keep_one_gpu; (void) small_rows; return 0;
#endif
}

uint64_t blood_stq_peer_footprint(const StqPeerDimsM& d, int64_t chunk_rows, bool with_acc, bool fp16_x) {
#ifdef _WIN32
    std::vector<uint8_t> in(88, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 12);
    pack_stq_dims(in, d);
    wr_u64(in.data(), 64, (uint64_t) chunk_rows);
    wr_u64(in.data(), 72, with_acc ? 1 : 0);
    wr_u64(in.data(), 80, fp16_x ? 1 : 0);
    if (!m253_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) d; (void) chunk_rows; (void) with_acc; (void) fp16_x; return 0;
#endif
}

StqPeerConfigM blood_stq_peer_pick_config(const StqPeerDimsM& d, uint64_t avail, bool enable_reduce,
                                          bool allow_fp16_x) {
#ifdef _WIN32
    std::vector<uint8_t> in(88, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 13);
    pack_stq_dims(in, d);
    wr_u64(in.data(), 64, avail);
    wr_u64(in.data(), 72, enable_reduce ? 1 : 0);
    wr_u64(in.data(), 80, allow_fp16_x ? 1 : 0);
    StqPeerConfigM cfg;
    if (!m253_run(in, out, err)) return cfg;
    cfg.chunk_rows = (int64_t) rd_u64(out.data(), 0);
    cfg.with_acc = rd_u64(out.data(), 8) != 0;
    cfg.fp16_x = rd_u64(out.data(), 16) != 0;
    return cfg;
#else
    (void) d; (void) avail; (void) enable_reduce; (void) allow_fp16_x; return {};
#endif
}

uint64_t blood_stq_peer_reserve_bytes(const StqPeerDimsM& d) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 14);
    pack_stq_dims(in, d);
    if (!m253_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) d; return 0;
#endif
}

// M256: the deepseek41 prefill file / read-state planning.
FileSpanM blood_file_span(uint64_t section, uint64_t length, uint64_t offset, uint64_t bytes, uint64_t align) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 15);
    wr_u64(in.data(), 8, section);
    wr_u64(in.data(), 16, length);
    wr_u64(in.data(), 24, offset);
    wr_u64(in.data(), 32, bytes);
    wr_u64(in.data(), 40, align);
    FileSpanM fs;
    if (!m253_run(in, out, err)) return fs;
    fs.offset = rd_u64(out.data(), 0);
    fs.bytes = rd_u64(out.data(), 8);
    fs.skip = rd_u64(out.data(), 16);
    return fs;
#else
    (void) section; (void) length; (void) offset; (void) bytes; (void) align; return {};
#endif
}

uint64_t blood_file_stride(uint64_t largest, uint64_t align) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 16);
    wr_u64(in.data(), 8, largest);
    wr_u64(in.data(), 16, align);
    if (!m253_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) largest; (void) align; return 0;
#endif
}

FileStageM blood_file_stage(size_t pieces, size_t slot, size_t align) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 17);
    wr_u64(in.data(), 8, (uint64_t) pieces);
    wr_u64(in.data(), 16, (uint64_t) slot);
    wr_u64(in.data(), 24, (uint64_t) align);
    FileStageM fs;
    if (!m253_run(in, out, err)) return fs;
    fs.stride = (size_t) rd_u64(out.data(), 0);
    fs.places = (size_t) rd_u64(out.data(), 8);
    return fs;
#else
    (void) pieces; (void) slot; (void) align; return {};
#endif
}

int blood_file_pieces(uint64_t slot, uint64_t align) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 18);
    wr_u64(in.data(), 8, slot);
    wr_u64(in.data(), 16, align);
    if (!m253_run(in, out, err)) return 0;
    return (int) rd_u64(out.data(), 0);
#else
    (void) slot; (void) align; return 0;
#endif
}

int64_t blood_far_below(int64_t stop, int n_layers, int skip_layer, int window) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 19);
    wr_u64(in.data(), 8, (uint64_t) stop);
    wr_u64(in.data(), 16, (uint64_t) n_layers);
    wr_u64(in.data(), 24, (uint64_t) skip_layer);
    wr_u64(in.data(), 32, (uint64_t) window);
    if (!m253_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) stop; (void) n_layers; (void) skip_layer; (void) window; return 0;
#endif
}

int64_t blood_whole_from(int64_t stop, int window) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 20);
    wr_u64(in.data(), 8, (uint64_t) stop);
    wr_u64(in.data(), 16, (uint64_t) window);
    if (!m253_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) stop; (void) window; return 0;
#endif
}

bool blood_may_save(int64_t pos, int64_t whole) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 21);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) whole);
    if (!m253_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) pos; (void) whole; return false;
#endif
}

bool blood_may_decode(int64_t pos, int64_t whole) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 22);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) whole);
    if (!m253_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) pos; (void) whole; return false;
#endif
}

bool blood_may_resume(int64_t pos, int64_t held, int64_t stop, int64_t whole, int window) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 23);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) held);
    wr_u64(in.data(), 24, (uint64_t) stop);
    wr_u64(in.data(), 32, (uint64_t) whole);
    wr_u64(in.data(), 40, (uint64_t) window);
    if (!m253_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) pos; (void) held; (void) stop; (void) whole; (void) window; return false;
#endif
}

bool blood_short_prefill_reusable(bool short_prompt, int cached_cap, int tokens) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 24);
    wr_u64(in.data(), 8, short_prompt ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) cached_cap);
    wr_u64(in.data(), 24, (uint64_t) tokens);
    if (!m253_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) short_prompt; (void) cached_cap; (void) tokens; return false;
#endif
}

bool blood_attn_batch_cacheable(int max_tokens) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 25);
    wr_u64(in.data(), 8, (uint64_t) max_tokens);
    if (!m253_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) max_tokens; return false;
#endif
}

bool blood_stq_file_reader_allowed(int cards, bool peer, bool all_stq) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 26);
    wr_u64(in.data(), 8, (uint64_t) cards);
    wr_u64(in.data(), 16, peer ? 1 : 0);
    wr_u64(in.data(), 24, all_stq ? 1 : 0);
    if (!m253_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) cards; (void) peer; (void) all_stq; return false;
#endif
}

bool blood_iq_prefill_allowed(int cards, bool is_exl3, bool per_expert) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 27);
    wr_u64(in.data(), 8, (uint64_t) cards);
    wr_u64(in.data(), 16, is_exl3 ? 1 : 0);
    wr_u64(in.data(), 24, per_expert ? 1 : 0);
    if (!m253_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) cards; (void) is_exl3; (void) per_expert; return false;
#endif
}

bool blood_adaptive_cpu_allowed(int cards, bool peer, bool has_stq, bool reproducible, int workers) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 28);
    wr_u64(in.data(), 8, (uint64_t) cards);
    wr_u64(in.data(), 16, peer ? 1 : 0);
    wr_u64(in.data(), 24, has_stq ? 1 : 0);
    wr_u64(in.data(), 32, reproducible ? 1 : 0);
    wr_u64(in.data(), 40, (uint64_t) workers);
    if (!m253_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) cards; (void) peer; (void) has_stq; (void) reproducible; (void) workers; return false;
#endif
}

int blood_plan_chunk_tokens(int reopen_plan, int total_tokens, int n_tokens, bool more) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 29);
    wr_u64(in.data(), 8, (uint64_t) reopen_plan);
    wr_u64(in.data(), 16, (uint64_t) total_tokens);
    wr_u64(in.data(), 24, (uint64_t) n_tokens);
    wr_u64(in.data(), 32, more ? 1 : 0);
    if (!m253_run(in, out, err)) return 0;
    return (int) rd_u64(out.data(), 0);
#else
    (void) reopen_plan; (void) total_tokens; (void) n_tokens; (void) more; return 0;
#endif
}

std::vector<size_t> blood_engram_layer_order(const std::vector<int>& layers, int n_run, bool picture_rows) {
#ifdef _WIN32
    const uint64_t n = layers.size();
    std::vector<uint8_t> in(32 + n * 8, 0), out(8 + n * 8, 0);
    std::string err;
    wr_u64(in.data(), 0, 30);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, (uint64_t) n_run);
    wr_u64(in.data(), 24, picture_rows ? 1 : 0);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 32 + i * 8, (uint64_t) layers[i]);
    if (!m253_run(in, out, err)) return {};
    const uint64_t n_order = rd_u64(out.data(), 0);
    std::vector<size_t> order(n_order);
    for (uint64_t i = 0; i < n_order; ++i) order[i] = (size_t) rd_u64(out.data(), 8 + i * 8);
    return order;
#else
    (void) layers; (void) n_run; (void) picture_rows; return {};
#endif
}

std::vector<int> blood_prime_iq_experts(int rows, size_t places, const std::vector<int>& recent, int experts,
                                        const std::vector<int>& rank, const std::vector<uint8_t>& issue_mask) {
#ifdef _WIN32
    const uint64_t nr = recent.size(), ne = (uint64_t) experts;
    std::vector<uint8_t> in(40 + nr * 8 + ne * 8 + ne * 8, 0), out(8 + (nr + ne) * 8, 0);
    std::string err;
    wr_u64(in.data(), 0, 31);
    wr_u64(in.data(), 8, (uint64_t) rows);
    wr_u64(in.data(), 16, (uint64_t) places);
    wr_u64(in.data(), 24, (uint64_t) experts);
    wr_u64(in.data(), 32, nr);
    for (uint64_t i = 0; i < nr; ++i) wr_u64(in.data(), 40 + i * 8, (uint64_t) recent[i]);
    for (uint64_t i = 0; i < ne; ++i) wr_u64(in.data(), 40 + nr * 8 + i * 8, (uint64_t) rank[i]);
    for (uint64_t i = 0; i < ne; ++i) wr_u64(in.data(), 40 + nr * 8 + ne * 8 + i * 8, issue_mask[i]);
    if (!m253_run(in, out, err)) return {};
    const uint64_t count = rd_u64(out.data(), 0);
    std::vector<int> ordered(count);
    for (uint64_t i = 0; i < count; ++i) ordered[i] = (int) rd_u64(out.data(), 8 + i * 8);
    return ordered;
#else
    (void) rows; (void) places; (void) recent; (void) experts; (void) rank; (void) issue_mask; return {};
#endif
}

}  // namespace basalt::core::m253