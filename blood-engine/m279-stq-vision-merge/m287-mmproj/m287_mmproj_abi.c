/* M287: the thin C ABI for the BLOOD-IFIED MMPROJ GGUF HEADER PARSE. The C++ keeps the mandatory
 * file read/map (platform::MappedFile), the tensor reference construction (the find/need map + the
 * data pointers) + the Hparams/TensorRef structs. The Blood code (m287_mmproj.blood, bbm287p) does
 * the PURE HOST GGUF BYTE PARSING: the GGUF header (magic 0x46554747, version 3, n_tensors, n_kv),
 * the KV metadata loop (the key string + the type + the value via the recursive read_value: scalars
 * 0=u8 1=i8 2=u16 3=i16 4=u32 5=i32 6=f32 7=bool 10=u64 11=i64 12=f64, arrays t==9 with the element
 * type + count + the esz skip, strings t==8 skipped), the arch / clip.projector_type string capture,
 * the hyper-parameter extraction (clip.vision.image_size / patch_size / embedding_length /
 * feed_forward_length / block_count / attention.head_count / spatial_merge_size / image_min_pixels /
 * projection_dim / attention.layer_norm_epsilon / rope.freq_base + general.alignment), the
 * hyper-parameter validation, the image_mean / image_std 3-element arrays, the tensor directory
 * (n_tensors Info {name, rank<=4, dims, type, off}) + the tensor data offset computation
 * (data0 = align(hdr, alignment), esz by type, elems = prod(ne), bytes = elems*esz, data = base +
 * data0 + off). The C++ sets the input (m287_set_input) + the projector (m287_set_proj) + calls
 * m287_mmproj_parse() (which dispatches to the Blood entry). The Blood code reads the GGUF bytes via
 * the C ABI byte readers (m287_read_u8/u16/u32/i32/u64/i64/f32_bits/f64_bits - the raw memory reads
 * stay in C, the parsing orchestration is Blood) + writes the hyper-parameters / tensor table via
 * m287_set_hp / m287_set_tensor + the rc via m287_set_rc. */
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

static const uint8_t* g_m287_input = 0;
static uint64_t g_m287_input_len = 0;
static uint64_t g_m287_proj_ptr = 0, g_m287_proj_len = 0;
static uint64_t g_m287_hp[24];          /* 0=image_size 1=patch 2=embd 3=ffn 4=layers 5=heads 6=merge
                                           7=min_pixels 8=proj 9=eps_bits 10=rope_theta_bits
                                           11=alignment 12=mean0_bits 13=mean1_bits 14=mean2_bits
                                           15=std0_bits 16=std1_bits 17=std2_bits 18=arch_off
                                           19=arch_len 20=proj_type_off 21=proj_type_len 22=data0 23=hdr */
static uint64_t g_m287_tensors[2048][9];  /* 0=name_off 1=name_len 2=rank 3=dims_off 4=type 5=off
                                           6=elems 7=bytes 8=data_ptr */
static uint64_t g_m287_n_tensors = 0;
static int64_t g_m287_rc = -1;
static __thread int g_m287_active;

__declspec(dllexport) void m287_set_input(uint64_t ptr, uint64_t len) {
    g_m287_input = (const uint8_t*)(uintptr_t)ptr;
    g_m287_input_len = len;
}
__declspec(dllexport) void m287_set_proj(uint64_t ptr, uint64_t len) {
    g_m287_proj_ptr = ptr; g_m287_proj_len = len;
}
/* the accessors for the Blood code */
__declspec(dllexport) uint64_t m287_input_ptr() { return (uint64_t)(uintptr_t)g_m287_input; }
__declspec(dllexport) uint64_t m287_input_len() { return g_m287_active ? g_m287_input_len : UINT64_MAX; }
__declspec(dllexport) uint64_t m287_g_proj(int which) { return which == 0 ? g_m287_proj_ptr : g_m287_proj_len; }

/* the bounds-checked LE byte readers (the raw memory reads stay in C; off is absolute into the input) */
#define M287_RD(NAME, TYPE, SZ) \
__declspec(dllexport) uint64_t NAME(uint64_t off) { \
    if (!g_m287_input || off + (uint64_t)sizeof(TYPE) > g_m287_input_len) return 0; \
    TYPE v; memcpy(&v, g_m287_input + off, sizeof(TYPE)); return (uint64_t)(uint64_t)v; \
}
M287_RD(m287_read_u8, uint8_t, 1)
M287_RD(m287_read_u16, uint16_t, 2)
M287_RD(m287_read_u32, uint32_t, 4)
M287_RD(m287_read_u64, uint64_t, 8)
__declspec(dllexport) int64_t m287_read_i32(uint64_t off) {
    if (!g_m287_input || off + 4 > g_m287_input_len) return 0;
    int32_t v; memcpy(&v, g_m287_input + off, 4); return (int64_t)v;
}
__declspec(dllexport) int64_t m287_read_i64(uint64_t off) {
    if (!g_m287_input || off + 8 > g_m287_input_len) return 0;
    int64_t v; memcpy(&v, g_m287_input + off, 8); return v;
}
__declspec(dllexport) uint64_t m287_read_f32_bits(uint64_t off) {
    if (!g_m287_input || off + 4 > g_m287_input_len) return 0;
    uint32_t v; memcpy(&v, g_m287_input + off, 4); return (uint64_t)v;
}
__declspec(dllexport) uint64_t m287_read_f64_bits(uint64_t off) {
    if (!g_m287_input || off + 8 > g_m287_input_len) return 0;
    uint64_t v; memcpy(&v, g_m287_input + off, 8); return v;
}

/* the parse state (the Blood code writes it, the C++ reads it) */
__declspec(dllexport) void m287_set_hp(int which, uint64_t val) { if (which >= 0 && which < 24) g_m287_hp[which] = val; }
__declspec(dllexport) uint64_t m287_get_hp(int which) { return (which >= 0 && which < 24) ? g_m287_hp[which] : 0; }
__declspec(dllexport) void m287_set_tensor(int t, int field, uint64_t val) {
    if (t >= 0 && t < 2048 && field >= 0 && field < 9) g_m287_tensors[t][field] = val;
}
__declspec(dllexport) uint64_t m287_get_tensor(int t, int field) {
    return (t >= 0 && t < 2048 && field >= 0 && field < 9) ? g_m287_tensors[t][field] : 0;
}
__declspec(dllexport) void m287_set_n_tensors(uint64_t n) { g_m287_n_tensors = n; }
__declspec(dllexport) uint64_t m287_get_n_tensors() { return g_m287_n_tensors; }
__declspec(dllexport) void m287_set_rc(int64_t r) { g_m287_rc = r; }

/* Stable Blood owner entry. */
extern uint8_t m287_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);

__declspec(dllexport) int64_t m287_mmproj_parse() {
    if (g_m287_active) return -1;
    g_m287_rc = -1;
    g_m287_n_tensors = 0;
    for (int i = 0; i < 24; i++) g_m287_hp[i] = 0;
    for (int t = 0; t < 2048; t++) for (int f = 0; f < 9; f++) g_m287_tensors[t][f] = 0;
    if (blood_thread_enter() != 0) { g_m287_input = 0; g_m287_input_len = 0; return -1; }
    g_m287_active = 1;
    const uint8_t rc = m287_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    g_m287_active = 0;
    blood_thread_leave();
    if (rc != 0 || trap != 0) { g_m287_rc = -1; g_m287_n_tensors = 0; }

    if (getenv("BLOOD_M287_DEBUG")) {
        fprintf(stderr, "[M287 debug] rc=%lld n_tensors=%llu base_len=%llu\n",
                (long long)g_m287_rc, (unsigned long long)g_m287_n_tensors, (unsigned long long)g_m287_input_len);
        fprintf(stderr, "[M287 debug] hp: image_size=%lld patch=%lld embd=%lld ffn=%lld layers=%lld heads=%lld merge=%lld min_pixels=%lld proj=%lld\n",
                (long long)(int64_t)g_m287_hp[0], (long long)(int64_t)g_m287_hp[1], (long long)(int64_t)g_m287_hp[2],
                (long long)(int64_t)g_m287_hp[3], (long long)(int64_t)g_m287_hp[4], (long long)(int64_t)g_m287_hp[5],
                (long long)(int64_t)g_m287_hp[6], (long long)(int64_t)g_m287_hp[7], (long long)(int64_t)g_m287_hp[8]);
        uint32_t epsb = (uint32_t)g_m287_hp[9], rob = (uint32_t)g_m287_hp[10];
        float epsf, robf; memcpy(&epsf, &epsb, 4); memcpy(&robf, &rob, 4);
        fprintf(stderr, "[M287 debug] eps_bits=%#x eps=%g rope_bits=%#x rope=%g align=%llu arch_off=%llu arch_len=%llu proj_off=%llu proj_len=%llu data0=%llu hdr=%llu\n",
                epsb, (double)epsf, rob, (double)robf, (unsigned long long)g_m287_hp[11],
                (unsigned long long)g_m287_hp[18], (unsigned long long)g_m287_hp[19],
                (unsigned long long)g_m287_hp[20], (unsigned long long)g_m287_hp[21],
                (unsigned long long)g_m287_hp[22], (unsigned long long)g_m287_hp[23]);
    }
    g_m287_input = 0; g_m287_input_len = 0;
    return g_m287_rc;
}