// src/core/m267_blood_qwen4_decode_kv.cpp - the M267 Qwen4exp decode-side KV capacity / slot / window /
// stride Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// m267_qwen4_decode_kv export expects and hands the decision back. The stock decode/layer.cpp QSA state
// consumes it under BLOOD_M267_QWEN4_DECODE_KV=1; a missing DLL or a Blood error is fatal (fail closed).
#include "basalt/core/m267_blood_qwen4_decode_kv.hpp"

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

std::atomic<uint64_t> g_m267_calls{0};
thread_local basalt::core::m267::M267Status g_m267_status_tl = basalt::core::m267::M267Status::Ok;   // M281: the typed run status of the most recent dispatch on this thread
#ifdef _WIN32
typedef uint64_t (*M267Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M267Fn g_m267 = nullptr;
bool g_m267_tried = false;
bool m267_load(std::string& err) {
    if (g_m267 != nullptr) return true;
    if (g_m267_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m267_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M267_QWEN4_DECODE_KV=1 but blood_m193.dll did not load"; return false; }
    g_m267 = (M267Fn) GetProcAddress(h, "m267_qwen4_decode_kv");
    if (g_m267 == nullptr) { err = "blood_m193.dll is missing m267_qwen4_decode_kv"; return false; }
    return true;
}
bool m267_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out = 0) {
    g_m267_status_tl = basalt::core::m267::M267Status::Ok;
    if (!m267_load(err)) { g_m267_status_tl = basalt::core::m267::M267Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc;
    try {
        rc = g_m267(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) { g_m267_status_tl = basalt::core::m267::M267Status::Exc; return false; }   // M281: a throwing dispatch is an infra failure, not a valid zero plan
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood Qwen4 decode KV failed";
        g_m267_status_tl = basalt::core::m267::M267Status::BloodErr;   // M281: rc!=0 - NOT a valid zero plan
        return false;
    }
    if (expect_out != 0 && out.size() < expect_out) { g_m267_status_tl = basalt::core::m267::M267Status::Truncated; return false; }   // M281: output buffer too short for the mode
    g_m267_calls.fetch_add(1, std::memory_order_relaxed);   // M278: count SUCCESSFUL Blood plans only (not failed dispatches)
    g_m267_status_tl = basalt::core::m267::M267Status::Ok;
    return true;
}
#endif
}  // namespace

namespace basalt::core::m267 {

bool blood_qwen4_decode_kv_enabled() {
    const char* e = std::getenv("BLOOD_M267_QWEN4_DECODE_KV");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m267_calls.load(std::memory_order_relaxed); }
// M278: the dll health - the consumer gates the Blood path on enabled() && dll_ok() so a missing/corrupt
// blood_m193.dll degrades to the stock path (live KV state-zero / prompt-layout / tenant-slot) instead of
// the zero-plan fail-dead (pages=0 stale KV / st.n_slots=0).
bool dll_ok() { std::string err; return m267_load(err) && g_m267 != nullptr; }
M267Status m267_last_status() { return g_m267_status_tl; }   // M281: the typed status of the most recent dispatch
bool run_raw(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out) {
    return m267_run(in, out, err, expect_out);   // M281 test seam
}

KvPlanM blood_kv_plan(uint64_t max_cells, uint64_t ring_cells, uint64_t page_size, uint64_t idx_block,
                      int64_t kv_resident, uint64_t resident_min) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, max_cells); wr_u64(in.data(), 16, ring_cells); wr_u64(in.data(), 24, page_size);
    wr_u64(in.data(), 32, idx_block); wr_u64(in.data(), 40, (uint64_t) kv_resident);
    wr_u64(in.data(), 48, resident_min);
    KvPlanM p;
    if (!m267_run(in, out, err)) return p;
    p.mode = (int64_t) rd_u64(out.data(), 0); p.pages = rd_u64(out.data(), 8);
    p.slots = rd_u64(out.data(), 16); p.pooled_rows = rd_u64(out.data(), 24);
    return p;
#else
    (void) max_cells; (void) ring_cells; (void) page_size; (void) idx_block; (void) kv_resident;
    (void) resident_min; return {};
#endif
}

uint64_t blood_kv_elastic_layout(uint64_t idx_block, uint64_t page_size, int64_t pmode) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, idx_block); wr_u64(in.data(), 16, page_size);
    wr_u64(in.data(), 24, (uint64_t) pmode);
    if (!m267_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) idx_block; (void) page_size; (void) pmode; return 0;
#endif
}

KvPageBytesM blood_kv_page_bytes(uint64_t n_head_kv, uint64_t page_size, uint64_t head_dim, bool hybrid,
                                 bool k8v5, bool q4, bool int8, int64_t pmode) {
#ifdef _WIN32
    std::vector<uint8_t> in(72, 0), out(40, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, n_head_kv); wr_u64(in.data(), 16, page_size); wr_u64(in.data(), 24, head_dim);
    wr_u64(in.data(), 32, hybrid ? 1 : 0); wr_u64(in.data(), 40, k8v5 ? 1 : 0);
    wr_u64(in.data(), 48, q4 ? 1 : 0); wr_u64(in.data(), 56, int8 ? 1 : 0);
    wr_u64(in.data(), 64, (uint64_t) pmode);
    KvPageBytesM r;
    if (!m267_run(in, out, err)) return r;
    r.count = rd_u64(out.data(), 0);
    for (int i = 0; i < 4; ++i) r.b[i] = rd_u64(out.data(), 8 + i * 8);
    return r;
#else
    (void) n_head_kv; (void) page_size; (void) head_dim; (void) hybrid; (void) k8v5; (void) q4; (void) int8;
    (void) pmode; return {};
#endif
}

uint64_t blood_kv_pool_bytes(uint64_t n_head_kv, uint64_t page_size, uint64_t head_dim, uint64_t pages,
                             bool k8v5, bool hybrid, bool int8, bool q4) {
#ifdef _WIN32
    std::vector<uint8_t> in(72, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, n_head_kv); wr_u64(in.data(), 16, page_size); wr_u64(in.data(), 24, head_dim);
    wr_u64(in.data(), 32, pages); wr_u64(in.data(), 40, k8v5 ? 1 : 0); wr_u64(in.data(), 48, hybrid ? 1 : 0);
    wr_u64(in.data(), 56, int8 ? 1 : 0); wr_u64(in.data(), 64, q4 ? 1 : 0);
    if (!m267_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_head_kv; (void) page_size; (void) head_dim; (void) pages; (void) k8v5; (void) hybrid; (void) int8;
    (void) q4; return 0;
#endif
}

uint64_t blood_kv_resident_min(uint64_t idx_top_k, uint64_t idx_block, uint64_t page_size, int64_t rows) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, idx_top_k); wr_u64(in.data(), 16, idx_block); wr_u64(in.data(), 24, page_size);
    wr_u64(in.data(), 32, (uint64_t) rows);
    if (!m267_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) idx_top_k; (void) idx_block; (void) page_size; (void) rows; return 0;
#endif
}

uint64_t blood_kv_floor_bytes(uint64_t max_cells, int64_t ring_cells, int64_t states, bool owns_rope,
                              uint64_t gran, int64_t cells, bool draft, uint64_t n_head_kv, uint64_t page_size,
                              uint64_t idx_block, uint64_t idx_dim, uint64_t n_rot, uint64_t head_dim,
                              int64_t kv_resident, uint64_t resident_min, uint64_t gbits) {
#ifdef _WIN32
    std::vector<uint8_t> in(136, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, max_cells); wr_u64(in.data(), 16, (uint64_t) ring_cells);
    wr_u64(in.data(), 24, (uint64_t) states); wr_u64(in.data(), 32, owns_rope ? 1 : 0);
    wr_u64(in.data(), 40, gran); wr_u64(in.data(), 48, (uint64_t) cells); wr_u64(in.data(), 56, draft ? 1 : 0);
    wr_u64(in.data(), 64, n_head_kv); wr_u64(in.data(), 72, page_size); wr_u64(in.data(), 80, idx_block);
    wr_u64(in.data(), 88, idx_dim); wr_u64(in.data(), 96, n_rot); wr_u64(in.data(), 104, head_dim);
    wr_u64(in.data(), 112, (uint64_t) kv_resident); wr_u64(in.data(), 120, resident_min);
    wr_u64(in.data(), 128, gbits);
    if (!m267_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) max_cells; (void) ring_cells; (void) states; (void) owns_rope; (void) gran; (void) cells; (void) draft;
    (void) n_head_kv; (void) page_size; (void) idx_block; (void) idx_dim; (void) n_rot; (void) head_dim;
    (void) kv_resident; (void) resident_min; (void) gbits; return 0;
#endif
}

uint64_t blood_state_host_bytes(uint64_t pages, int64_t pmode, int64_t ring_cells, bool disk, uint64_t kvbb) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, pages); wr_u64(in.data(), 16, (uint64_t) pmode);
    wr_u64(in.data(), 24, (uint64_t) ring_cells); wr_u64(in.data(), 32, disk ? 1 : 0);
    wr_u64(in.data(), 40, kvbb);
    if (!m267_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) pages; (void) pmode; (void) ring_cells; (void) disk; (void) kvbb; return 0;
#endif
}

uint64_t blood_state_bytes(uint64_t pages, uint64_t slots, uint64_t pooled_rows, int64_t pmode, bool with_rope,
                           uint64_t max_cells, bool elastic, bool external, bool k8v5, bool hybrid, bool int8,
                           uint64_t q4, int64_t ring_cells, uint64_t n_head_kv, uint64_t page_size,
                           uint64_t head_dim, uint64_t idx_block, uint64_t idx_dim, uint64_t n_rot,
                           uint64_t n_head) {
#ifdef _WIN32
    std::vector<uint8_t> in(168, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 7);
    wr_u64(in.data(), 8, pages); wr_u64(in.data(), 16, slots); wr_u64(in.data(), 24, pooled_rows);
    wr_u64(in.data(), 32, (uint64_t) pmode); wr_u64(in.data(), 40, with_rope ? 1 : 0);
    wr_u64(in.data(), 48, max_cells); wr_u64(in.data(), 56, elastic ? 1 : 0);
    wr_u64(in.data(), 64, external ? 1 : 0); wr_u64(in.data(), 72, k8v5 ? 1 : 0);
    wr_u64(in.data(), 80, hybrid ? 1 : 0); wr_u64(in.data(), 88, int8 ? 1 : 0); wr_u64(in.data(), 96, q4);
    wr_u64(in.data(), 104, (uint64_t) ring_cells); wr_u64(in.data(), 112, n_head_kv);
    wr_u64(in.data(), 120, page_size); wr_u64(in.data(), 128, head_dim); wr_u64(in.data(), 136, idx_block);
    wr_u64(in.data(), 144, idx_dim); wr_u64(in.data(), 152, n_rot); wr_u64(in.data(), 160, n_head);
    if (!m267_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) pages; (void) slots; (void) pooled_rows; (void) pmode; (void) with_rope; (void) max_cells;
    (void) elastic; (void) external; (void) k8v5; (void) hybrid; (void) int8; (void) q4; (void) ring_cells;
    (void) n_head_kv; (void) page_size; (void) head_dim; (void) idx_block; (void) idx_dim; (void) n_rot;
    (void) n_head; return 0;
#endif
}

uint64_t blood_prompt_state_bytes(uint64_t max_cells, uint64_t page_size, uint64_t n_head_kv, uint64_t head_dim,
                                  uint64_t idx_block, uint64_t idx_dim, bool hybrid, bool k8v5, bool q4,
                                  bool int8) {
#ifdef _WIN32
    std::vector<uint8_t> in(88, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 8);
    wr_u64(in.data(), 8, max_cells); wr_u64(in.data(), 16, page_size); wr_u64(in.data(), 24, n_head_kv);
    wr_u64(in.data(), 32, head_dim); wr_u64(in.data(), 40, idx_block); wr_u64(in.data(), 48, idx_dim);
    wr_u64(in.data(), 56, hybrid ? 1 : 0); wr_u64(in.data(), 64, k8v5 ? 1 : 0);
    wr_u64(in.data(), 72, q4 ? 1 : 0); wr_u64(in.data(), 80, int8 ? 1 : 0);
    if (!m267_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) max_cells; (void) page_size; (void) n_head_kv; (void) head_dim; (void) idx_block; (void) idx_dim;
    (void) hybrid; (void) k8v5; (void) q4; (void) int8; return 0;
#endif
}

uint64_t blood_buffers_bytes(uint64_t n_embd, uint64_t n_head, uint64_t head_dim, uint64_t n_head_kv,
                             uint64_t idx_key_dim, uint64_t idx_q_heads, uint64_t max_blocks, uint64_t cap,
                             uint64_t attn_scratch_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(80, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 9);
    wr_u64(in.data(), 8, n_embd); wr_u64(in.data(), 16, n_head); wr_u64(in.data(), 24, head_dim);
    wr_u64(in.data(), 32, n_head_kv); wr_u64(in.data(), 40, idx_key_dim); wr_u64(in.data(), 48, idx_q_heads);
    wr_u64(in.data(), 56, max_blocks); wr_u64(in.data(), 64, cap); wr_u64(in.data(), 72, attn_scratch_bytes);
    if (!m267_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_embd; (void) n_head; (void) head_dim; (void) n_head_kv; (void) idx_key_dim; (void) idx_q_heads;
    (void) max_blocks; (void) cap; (void) attn_scratch_bytes; return 0;
#endif
}

CopyPlanM blood_copy_cells_plan(int64_t cell0, int64_t cell1, uint64_t page_size, uint64_t idx_block,
                                int64_t dst_max, int64_t src_max, int64_t dst_mode, int64_t src_mode,
                                uint64_t dst_mul, uint64_t src_mul, int64_t dst_pooled, int64_t src_pooled) {
#ifdef _WIN32
    std::vector<uint8_t> in(104, 0), out(64, 0);
    std::string err;
    wr_u64(in.data(), 0, 10);
    wr_u64(in.data(), 8, (uint64_t) cell0); wr_u64(in.data(), 16, (uint64_t) cell1);
    wr_u64(in.data(), 24, page_size); wr_u64(in.data(), 32, idx_block);
    wr_u64(in.data(), 40, (uint64_t) dst_max); wr_u64(in.data(), 48, (uint64_t) src_max);
    wr_u64(in.data(), 56, (uint64_t) dst_mode); wr_u64(in.data(), 64, (uint64_t) src_mode);
    wr_u64(in.data(), 72, dst_mul); wr_u64(in.data(), 80, src_mul);
    wr_u64(in.data(), 88, (uint64_t) dst_pooled); wr_u64(in.data(), 96, (uint64_t) src_pooled);
    CopyPlanM r;
    if (!m267_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0); r.p0 = rd_u64(out.data(), 8); r.p1 = rd_u64(out.data(), 16);
    r.r1 = rd_u64(out.data(), 24); r.r0 = rd_u64(out.data(), 32); r.path = rd_u64(out.data(), 40);
    r.n_pages = rd_u64(out.data(), 48); r.n_rows = rd_u64(out.data(), 56);
    return r;
#else
    (void) cell0; (void) cell1; (void) page_size; (void) idx_block; (void) dst_max; (void) src_max;
    (void) dst_mode; (void) src_mode; (void) dst_mul; (void) src_mul; (void) dst_pooled; (void) src_pooled;
    return {};
#endif
}

TenantAssignM blood_tenant_assign(uint64_t n_head_kv, uint64_t page_size, uint64_t head_dim, uint64_t idx_block,
                                  uint64_t idx_dim, uint64_t n_rot, int64_t pmode, int64_t layers,
                                  int64_t ring_cells, bool draft, uint64_t gbits, bool grp_has_arena,
                                  bool grp_refused, int64_t grp_pooled) {
#ifdef _WIN32
    std::vector<uint8_t> in(120, 0), out(192, 0);
    std::string err;
    wr_u64(in.data(), 0, 11);
    wr_u64(in.data(), 8, n_head_kv); wr_u64(in.data(), 16, page_size); wr_u64(in.data(), 24, head_dim);
    wr_u64(in.data(), 32, idx_block); wr_u64(in.data(), 40, idx_dim); wr_u64(in.data(), 48, n_rot);
    wr_u64(in.data(), 56, (uint64_t) pmode); wr_u64(in.data(), 64, (uint64_t) layers);
    wr_u64(in.data(), 72, (uint64_t) ring_cells); wr_u64(in.data(), 80, draft ? 1 : 0);
    wr_u64(in.data(), 88, gbits); wr_u64(in.data(), 96, grp_has_arena ? 1 : 0);
    wr_u64(in.data(), 104, grp_refused ? 1 : 0); wr_u64(in.data(), 112, (uint64_t) grp_pooled);
    TenantAssignM r;
    if (!m267_run(in, out, err)) return r;
    r.grouped = rd_u64(out.data(), 0); r.even = rd_u64(out.data(), 8); r.fits = rd_u64(out.data(), 16);
    r.n_own = rd_u64(out.data(), 24); r.pooled_grouped = rd_u64(out.data(), 32);
    r.pooled_tenant = rd_u64(out.data(), 40); r.idx_pooled_stride = rd_u64(out.data(), 48);
    for (int i = 0; i < 4; ++i) { r.tenant[i] = rd_u64(out.data(), 56 + i * 8); r.tenant_at[i] = rd_u64(out.data(), 88 + i * 8); }
    r.own_n = rd_u64(out.data(), 120);
    for (int i = 0; i < 4; ++i) { r.own_pb[i] = rd_u64(out.data(), 128 + i * 8); r.own_tail[i] = rd_u64(out.data(), 160 + i * 8); }
    return r;
#else
    (void) n_head_kv; (void) page_size; (void) head_dim; (void) idx_block; (void) idx_dim; (void) n_rot;
    (void) pmode; (void) layers; (void) ring_cells; (void) draft; (void) gbits; (void) grp_has_arena;
    (void) grp_refused; (void) grp_pooled; return {};
#endif
}

StateZeroPlanM blood_state_zero_plan(int64_t kv_mode, uint64_t n_slots, int64_t kv_group_cells,
                                     int64_t kv_arena_cells, uint64_t n_head_kv, uint64_t page_size,
                                     uint64_t head_dim, uint64_t idx_block, uint64_t idx_dim, uint64_t page_mul,
                                     bool has_kv_group, int64_t idx_pooled_rows, int64_t pooled_arena_cells,
                                     uint64_t gbits) {
#ifdef _WIN32
    std::vector<uint8_t> in(120, 0), out(104, 0);
    std::string err;
    wr_u64(in.data(), 0, 12);
    wr_u64(in.data(), 8, (uint64_t) kv_mode); wr_u64(in.data(), 16, n_slots);
    wr_u64(in.data(), 24, (uint64_t) kv_group_cells); wr_u64(in.data(), 32, (uint64_t) kv_arena_cells);
    wr_u64(in.data(), 40, n_head_kv); wr_u64(in.data(), 48, page_size); wr_u64(in.data(), 56, head_dim);
    wr_u64(in.data(), 64, idx_block); wr_u64(in.data(), 72, idx_dim); wr_u64(in.data(), 80, page_mul);
    wr_u64(in.data(), 88, has_kv_group ? 1 : 0); wr_u64(in.data(), 96, (uint64_t) idx_pooled_rows);
    wr_u64(in.data(), 104, (uint64_t) pooled_arena_cells); wr_u64(in.data(), 112, gbits);
    StateZeroPlanM r;
    if (!m267_run(in, out, err)) return r;
    r.pages = rd_u64(out.data(), 0); r.rows = rd_u64(out.data(), 8); r.pooled_rows = rd_u64(out.data(), 16);
    r.clear_path = rd_u64(out.data(), 24); r.n_arr = rd_u64(out.data(), 32);
    for (int i = 0; i < 4; ++i) r.row_b[i] = rd_u64(out.data(), 40 + i * 8);
    r.idx_tail = rd_u64(out.data(), 72); r.idx_dead = rd_u64(out.data(), 80);
    r.idx_pooled_row = rd_u64(out.data(), 88); r.pooled_rows_out = rd_u64(out.data(), 96);
    return r;
#else
    (void) kv_mode; (void) n_slots; (void) kv_group_cells; (void) kv_arena_cells; (void) n_head_kv; (void) page_size;
    (void) head_dim; (void) idx_block; (void) idx_dim; (void) page_mul; (void) has_kv_group; (void) idx_pooled_rows;
    (void) pooled_arena_cells; (void) gbits; return {};
#endif
}

CopyDescM blood_copy_desc(int64_t cell0, int64_t cell1, uint64_t page_size, uint64_t idx_block, uint64_t idx_dim,
                          uint64_t n_head_kv, uint64_t head_dim, uint64_t dst_mul, uint64_t src_mul,
                          uint64_t gbits, uint64_t dst_pooled_stride, uint64_t src_pooled_stride,
                          bool has_copy_2d, int64_t dst_pooled_rows, int64_t src_pooled_rows) {
#ifdef _WIN32
    std::vector<uint8_t> in(128, 0), out(224, 0);
    std::string err;
    wr_u64(in.data(), 0, 13);
    wr_u64(in.data(), 8, (uint64_t) cell0); wr_u64(in.data(), 16, (uint64_t) cell1);
    wr_u64(in.data(), 24, page_size); wr_u64(in.data(), 32, idx_block); wr_u64(in.data(), 40, idx_dim);
    wr_u64(in.data(), 48, n_head_kv); wr_u64(in.data(), 56, head_dim); wr_u64(in.data(), 64, dst_mul);
    wr_u64(in.data(), 72, src_mul); wr_u64(in.data(), 80, gbits); wr_u64(in.data(), 88, dst_pooled_stride);
    wr_u64(in.data(), 96, src_pooled_stride); wr_u64(in.data(), 104, has_copy_2d ? 1 : 0);
    wr_u64(in.data(), 112, (uint64_t) dst_pooled_rows); wr_u64(in.data(), 120, (uint64_t) src_pooled_rows);
    CopyDescM r;
    if (!m267_run(in, out, err)) return r;
    r.p0 = rd_u64(out.data(), 0); r.p1 = rd_u64(out.data(), 8); r.n_pages = rd_u64(out.data(), 16);
    r.n_arr = rd_u64(out.data(), 24);
    for (int i = 0; i < 4; ++i) {
        r.arr_page[i] = rd_u64(out.data(), 32 + i * 8); r.arr_dstp[i] = rd_u64(out.data(), 64 + i * 8);
        r.arr_srcp[i] = rd_u64(out.data(), 96 + i * 8); r.arr_path[i] = rd_u64(out.data(), 128 + i * 8);
    }
    r.r0 = rd_u64(out.data(), 160); r.r1 = rd_u64(out.data(), 168); r.dpitch = rd_u64(out.data(), 176);
    r.spitch = rd_u64(out.data(), 184); r.ppath = rd_u64(out.data(), 192); r.row = rd_u64(out.data(), 200);
    r.idx_tail = rd_u64(out.data(), 208); r.idx_dead = rd_u64(out.data(), 216);
    return r;
#else
    (void) cell0; (void) cell1; (void) page_size; (void) idx_block; (void) idx_dim; (void) n_head_kv; (void) head_dim;
    (void) dst_mul; (void) src_mul; (void) gbits; (void) dst_pooled_stride; (void) src_pooled_stride;
    (void) has_copy_2d; (void) dst_pooled_rows; (void) src_pooled_rows; return {};
#endif
}

PromptLayoutM blood_prompt_layout(uint64_t max_cells, uint64_t page_size, uint64_t n_head_kv, uint64_t head_dim,
                                  uint64_t idx_block, uint64_t idx_dim, bool g_int8, bool g_q4, bool g_fp4,
                                  bool g_hybrid, bool g_k8v5) {
#ifdef _WIN32
    std::vector<uint8_t> in(96, 0), out(256, 0);
    std::string err;
    wr_u64(in.data(), 0, 14);
    wr_u64(in.data(), 8, max_cells); wr_u64(in.data(), 16, page_size); wr_u64(in.data(), 24, n_head_kv);
    wr_u64(in.data(), 32, head_dim); wr_u64(in.data(), 40, idx_block); wr_u64(in.data(), 48, idx_dim);
    wr_u64(in.data(), 56, g_int8 ? 1 : 0); wr_u64(in.data(), 64, g_q4 ? 1 : 0);
    wr_u64(in.data(), 72, g_fp4 ? 1 : 0); wr_u64(in.data(), 80, g_hybrid ? 1 : 0);
    wr_u64(in.data(), 88, g_k8v5 ? 1 : 0);
    PromptLayoutM r;
    if (!m267_run(in, out, err)) return r;
    r.kv_int8 = rd_u64(out.data(), 0); r.kv_q4 = rd_u64(out.data(), 8); r.kv_fp4 = rd_u64(out.data(), 16);
    r.kv_hybrid = rd_u64(out.data(), 24); r.kv_k8v5 = rd_u64(out.data(), 32); r.kv_rot = rd_u64(out.data(), 40);
    r.kv_mode = rd_u64(out.data(), 48); r.n_slots = rd_u64(out.data(), 56); r.pages = rd_u64(out.data(), 64);
    r.rows = rd_u64(out.data(), 72); r.n_arr = rd_u64(out.data(), 80);
    for (int i = 0; i < 9; ++i) { r.arr_off[i] = rd_u64(out.data(), 88 + i * 8); r.arr_sz[i] = rd_u64(out.data(), 160 + i * 8); }
    r.idx_pooled_rows = rd_u64(out.data(), 232); r.idx_pooled_stride = rd_u64(out.data(), 240);
    r.used = rd_u64(out.data(), 248);
    return r;
#else
    (void) max_cells; (void) page_size; (void) n_head_kv; (void) head_dim; (void) idx_block; (void) idx_dim;
    (void) g_int8; (void) g_q4; (void) g_fp4; (void) g_hybrid; (void) g_k8v5; return {};
#endif
}

ShapeCheckM blood_shape_check(const uint64_t* geom, uint64_t n_tensors, const uint64_t* tensors) {
#ifdef _WIN32
    const uint64_t in_size = 168 + n_tensors * 40;
    std::vector<uint8_t> in(in_size, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 15);
    for (int i = 0; i < 18; ++i) wr_u64(in.data(), 8 + i * 8, geom[i]);
    wr_u64(in.data(), 152, n_tensors);
    wr_u64(in.data(), 160, 168);
    for (uint64_t t = 0; t < n_tensors; ++t)
        for (int k = 0; k < 5; ++k) wr_u64(in.data(), 168 + t * 40 + k * 8, tensors[t * 5 + k]);
    ShapeCheckM r;
    if (!m267_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0); r.fail_code = rd_u64(out.data(), 8); r.fail_suffix = rd_u64(out.data(), 16);
    return r;
#else
    (void) geom; (void) n_tensors; (void) tensors; return {};
#endif
}

TenantSlotM blood_tenant_slot(uint64_t nkv, const uint64_t* kv_pb, const uint64_t* taken, const uint64_t* gpb,
                              uint64_t gnsizes, uint64_t gmul, int64_t gpooled, uint64_t gpooled_taken,
                              uint64_t page_size, uint64_t idx_block, uint64_t idx_dim, uint64_t n_rot,
                              int64_t layers, int64_t ring_cells, uint64_t max_cells) {
#ifdef _WIN32
    std::vector<uint8_t> in(232, 0), out(368, 0);
    std::string err;
    wr_u64(in.data(), 0, 16);
    wr_u64(in.data(), 8, nkv);
    for (int i = 0; i < 4; ++i) { wr_u64(in.data(), 16 + i * 8, kv_pb[i]); wr_u64(in.data(), 48 + i * 8, taken[i]); wr_u64(in.data(), 80 + i * 8, gpb[i]); }
    wr_u64(in.data(), 112, gnsizes); wr_u64(in.data(), 120, gmul); wr_u64(in.data(), 128, (uint64_t) gpooled);
    wr_u64(in.data(), 136, gpooled_taken); wr_u64(in.data(), 144, 0); wr_u64(in.data(), 152, page_size);
    wr_u64(in.data(), 160, 0); wr_u64(in.data(), 168, idx_block); wr_u64(in.data(), 176, idx_dim);
    wr_u64(in.data(), 184, n_rot); wr_u64(in.data(), 192, (uint64_t) layers); wr_u64(in.data(), 200, (uint64_t) ring_cells);
    wr_u64(in.data(), 208, 0); wr_u64(in.data(), 216, 0); wr_u64(in.data(), 224, max_cells);
    TenantSlotM r;
    if (!m267_run(in, out, err)) return r;
    r.fits = rd_u64(out.data(), 0); r.grouped = rd_u64(out.data(), 8); r.even = rd_u64(out.data(), 16);
    r.pooled_grouped = rd_u64(out.data(), 24); r.pooled_tenant = rd_u64(out.data(), 32);
    r.n_own = rd_u64(out.data(), 40); r.idx_pooled_stride = rd_u64(out.data(), 48);
    for (int i = 0; i < 4; ++i) {
        r.taken[i] = rd_u64(out.data(), 56 + i * 8); r.gpb[i] = rd_u64(out.data(), 88 + i * 8);
        r.tenant[i] = rd_u64(out.data(), 152 + i * 8); r.tenant_at[i] = rd_u64(out.data(), 184 + i * 8);
        r.own_pb[i] = rd_u64(out.data(), 224 + i * 8); r.own_tail[i] = rd_u64(out.data(), 256 + i * 8);
        r.arena_stride[i] = rd_u64(out.data(), 288 + i * 8); r.arena_tail[i] = rd_u64(out.data(), 320 + i * 8);
    }
    r.gnsizes = rd_u64(out.data(), 120); r.gmul = rd_u64(out.data(), 128);
    r.gpooled = rd_u64(out.data(), 136); r.gpooled_taken = rd_u64(out.data(), 144);
    r.own_n = rd_u64(out.data(), 216); r.rope_host = rd_u64(out.data(), 352);
    return r;
#else
    (void) nkv; (void) kv_pb; (void) taken; (void) gpb; (void) gnsizes; (void) gmul; (void) gpooled;
    (void) gpooled_taken; (void) page_size; (void) idx_block; (void) idx_dim; (void) n_rot; (void) layers;
    (void) ring_cells; (void) max_cells; return {};
#endif
}

}  // namespace basalt::core::m267