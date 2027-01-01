#pragma once
// M267: the Qwen4exp (production Qwen4) decode-side KV capacity / slot / window / stride host planning in
// pure Blood (blood_m193.dll m267_qwen4_decode_kv), consumed by the stock decode/layer.cpp QSA state +
// decode/layout.cpp shape checks under BLOOD_M267_QWEN4_DECODE_KV=1. Blood is the decision-maker for the KV
// plan, the elastic layout + page bytes, the K/V pool bytes, the streamed-resident minimum, the elastic floor
// bytes, the state host ring bytes, the whole state bytes, the prompt-state bytes, the QSA buffer bytes and
// the state-copy cell / page / row planning; C keeps the CUDA handles, the device memory, the kernel sizing
// internals (kv_block_bytes / kv_q4 / kv_k8v5 / kv_q8 / q8k / KvArena granule) and the actual allocs.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m267 {

/// True when BLOOD_M267_QWEN4_DECODE_KV=1. Default off keeps the stock C++ decode KV planning.
bool blood_qwen4_decode_kv_enabled();

/// The flat mirror of layer.cpp's KvPlan.
struct KvPlanM { int64_t mode = 0; uint64_t pages = 0, slots = 0, pooled_rows = 0; };
/// The flat mirror of kv_page_bytes (up to four page row bytes).
struct KvPageBytesM { uint64_t count = 0; uint64_t b[4] = {0, 0, 0, 0}; };
/// The flat mirror of qsa_state_copy_cells' cell / page / row planning.
struct CopyPlanM {
    uint64_t ok = 0, p0 = 0, p1 = 0, r1 = 0, r0 = 0, path = 0, n_pages = 0, n_rows = 0;
};

// mode 0: kv_plan.
KvPlanM blood_kv_plan(uint64_t max_cells, uint64_t ring_cells, uint64_t page_size, uint64_t idx_block,
                      int64_t kv_resident, uint64_t resident_min);
// mode 1: kv_elastic_layout.
uint64_t blood_kv_elastic_layout(uint64_t idx_block, uint64_t page_size, int64_t pmode);
// mode 2: kv_page_bytes.
KvPageBytesM blood_kv_page_bytes(uint64_t n_head_kv, uint64_t page_size, uint64_t head_dim, bool hybrid,
                                 bool k8v5, bool q4, bool int8, int64_t pmode);
// mode 3: kv_pool_bytes.
uint64_t blood_kv_pool_bytes(uint64_t n_head_kv, uint64_t page_size, uint64_t head_dim, uint64_t pages,
                             bool k8v5, bool hybrid, bool int8, bool q4);
// mode 4: kv_resident_min_for_rows.
uint64_t blood_kv_resident_min(uint64_t idx_top_k, uint64_t idx_block, uint64_t page_size, int64_t rows);
// mode 5: kv_floor_bytes (gbits: bit0 hybrid, bit1 k8v5, bit2 q4, bit3 int8).
uint64_t blood_kv_floor_bytes(uint64_t max_cells, int64_t ring_cells, int64_t states, bool owns_rope,
                              uint64_t gran, int64_t cells, bool draft, uint64_t n_head_kv, uint64_t page_size,
                              uint64_t idx_block, uint64_t idx_dim, uint64_t n_rot, uint64_t head_dim,
                              int64_t kv_resident, uint64_t resident_min, uint64_t gbits);
// mode 6: state_host_bytes (kvbb = kv_block_bytes(s, fmt)).
uint64_t blood_state_host_bytes(uint64_t pages, int64_t pmode, int64_t ring_cells, bool disk, uint64_t kvbb);
// mode 7: state_bytes.
uint64_t blood_state_bytes(uint64_t pages, uint64_t slots, uint64_t pooled_rows, int64_t pmode, bool with_rope,
                           uint64_t max_cells, bool elastic, bool external, bool k8v5, bool hybrid, bool int8,
                           uint64_t q4, int64_t ring_cells, uint64_t n_head_kv, uint64_t page_size,
                           uint64_t head_dim, uint64_t idx_block, uint64_t idx_dim, uint64_t n_rot,
                           uint64_t n_head);
// mode 8: prompt_state_bytes.
uint64_t blood_prompt_state_bytes(uint64_t max_cells, uint64_t page_size, uint64_t n_head_kv, uint64_t head_dim,
                                  uint64_t idx_block, uint64_t idx_dim, bool hybrid, bool k8v5, bool q4,
                                  bool int8);
// mode 9: buffers_bytes (attn_scratch_bytes = qsa_decode_attn_scratch_floats(cap, s) * 4 + 16).
uint64_t blood_buffers_bytes(uint64_t n_embd, uint64_t n_head, uint64_t head_dim, uint64_t n_head_kv,
                             uint64_t idx_key_dim, uint64_t idx_q_heads, uint64_t max_blocks, uint64_t cap,
                             uint64_t attn_scratch_bytes);
// mode 10: copy_cells_plan.
CopyPlanM blood_copy_cells_plan(int64_t cell0, int64_t cell1, uint64_t page_size, uint64_t idx_block,
                                int64_t dst_max, int64_t src_max, int64_t dst_mode, int64_t src_mode,
                                uint64_t dst_mul, uint64_t src_mul, int64_t dst_pooled, int64_t src_pooled);

/// mode 11: qsa_state_init's elastic grouped-range tenant / group assignment.
struct TenantAssignM {
    uint64_t grouped = 0, even = 0, fits = 0, n_own = 0, pooled_grouped = 0, pooled_tenant = 0,
               idx_pooled_stride = 0, own_n = 0;
    uint64_t tenant[4] = {0}, tenant_at[4] = {0}, own_pb[4] = {0}, own_tail[4] = {0};
};
TenantAssignM blood_tenant_assign(uint64_t n_head_kv, uint64_t page_size, uint64_t head_dim, uint64_t idx_block,
                                  uint64_t idx_dim, uint64_t n_rot, int64_t pmode, int64_t layers,
                                  int64_t ring_cells, bool draft, uint64_t gbits, bool grp_has_arena,
                                  bool grp_refused, int64_t grp_pooled);

/// mode 12: qsa_state_zero's clear plan.
struct StateZeroPlanM {
    uint64_t pages = 0, rows = 0, pooled_rows = 0, clear_path = 0, n_arr = 0;
    uint64_t row_b[4] = {0}, idx_tail = 0, idx_dead = 0, idx_pooled_row = 0, pooled_rows_out = 0;
};
StateZeroPlanM blood_state_zero_plan(int64_t kv_mode, uint64_t n_slots, int64_t kv_group_cells,
                                     int64_t kv_arena_cells, uint64_t n_head_kv, uint64_t page_size,
                                     uint64_t head_dim, uint64_t idx_block, uint64_t idx_dim, uint64_t page_mul,
                                     bool has_kv_group, int64_t idx_pooled_rows, int64_t pooled_arena_cells,
                                     uint64_t gbits);

/// mode 13: qsa_state_copy_cells' host copy descriptors.
struct CopyDescM {
    uint64_t p0 = 0, p1 = 0, n_pages = 0, n_arr = 0;
    uint64_t arr_page[4] = {0}, arr_dstp[4] = {0}, arr_srcp[4] = {0}, arr_path[4] = {0};
    uint64_t r0 = 0, r1 = 0, dpitch = 0, spitch = 0, ppath = 0, row = 0, idx_tail = 0, idx_dead = 0;
};
CopyDescM blood_copy_desc(int64_t cell0, int64_t cell1, uint64_t page_size, uint64_t idx_block, uint64_t idx_dim,
                          uint64_t n_head_kv, uint64_t head_dim, uint64_t dst_mul, uint64_t src_mul,
                          uint64_t gbits, uint64_t dst_pooled_stride, uint64_t src_pooled_stride,
                          bool has_copy_2d, int64_t dst_pooled_rows, int64_t src_pooled_rows);

/// mode 14: qsa_prompt_layout's flag / offset planning.
struct PromptLayoutM {
    uint64_t kv_int8 = 0, kv_q4 = 0, kv_fp4 = 0, kv_hybrid = 0, kv_k8v5 = 0, kv_rot = 0, kv_mode = 0,
               n_slots = 0, pages = 0, rows = 0, n_arr = 0, idx_pooled_rows = 0, idx_pooled_stride = 0,
               used = 0;
    uint64_t arr_off[9] = {0}, arr_sz[9] = {0};
};
PromptLayoutM blood_prompt_layout(uint64_t max_cells, uint64_t page_size, uint64_t n_head_kv, uint64_t head_dim,
                                  uint64_t idx_block, uint64_t idx_dim, bool g_int8, bool g_q4, bool g_fp4,
                                  bool g_hybrid, bool g_k8v5);

/// mode 15: decode/layout.cpp check_one's per-layer tensor shape constraints.
struct ShapeCheckM { uint64_t ok = 0, fail_code = 0, fail_suffix = 0; };
ShapeCheckM blood_shape_check(const uint64_t* geom, uint64_t n_tensors, const uint64_t* tensors);

/// mode 16: the cross-state stateful tenant-slot planning. Blood takes the group's CURRENT state (taken /
/// page_bytes / nsizes / mul / pooled / pooled_taken) + this state's kv page bytes, and returns the new
/// taken (C commits it atomically), the per-array tenant + slot, grouped / fits / pooled, the arena stride /
/// tails for KvArena::open, and the rope host buffer size. C keeps the VMM reserve/map + the rope compute.
struct TenantSlotM {
    uint64_t fits = 0, grouped = 0, even = 0, pooled_grouped = 0, pooled_tenant = 0, n_own = 0,
               idx_pooled_stride = 0, gnsizes = 0, gmul = 0, gpooled = 0, gpooled_taken = 0, own_n = 0,
               rope_host = 0;
    uint64_t taken[4] = {0}, gpb[4] = {0}, tenant[4] = {0}, tenant_at[4] = {0}, own_pb[4] = {0},
               own_tail[4] = {0}, arena_stride[4] = {0}, arena_tail[4] = {0};
};
TenantSlotM blood_tenant_slot(uint64_t nkv, const uint64_t* kv_pb, const uint64_t* taken, const uint64_t* gpb,
                              uint64_t gnsizes, uint64_t gmul, int64_t gpooled, uint64_t gpooled_taken,
                              uint64_t page_size, uint64_t idx_block, uint64_t idx_dim, uint64_t n_rot,
                              int64_t layers, int64_t ring_cells, uint64_t max_cells);

/// How many times the Blood Qwen4 decode-KV policy ran.
uint64_t call_count();
bool dll_ok();   // M278: the blood_m193.dll health (the consumer gates on enabled() && dll_ok())
// M281: the typed run status - a zero-default blood_ result is NOT necessarily a valid plan: DllFail
// (the dll did not load), BloodErr (the blood plan returned rc!=0), Truncated (the output buffer is too
// short for the mode), or Exc (the dispatch threw). Only Ok means the blood plan is real - and a
// fits==0 / refused result under Ok is a REAL business decision (an overcommit / uneven interleave),
// NOT an infra failure to swallow into stock.
enum class M267Status { Ok = 0, DllFail = 1, BloodErr = 2, Truncated = 3, Exc = 4 };
M267Status m267_last_status();   // the status of the most recent m267 dispatch on this thread
// M281 test seam: a direct run with caller-controlled in/out/expect_out, exposing the typed status.
bool run_raw(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out = 0);

}  // namespace basalt::core::m267