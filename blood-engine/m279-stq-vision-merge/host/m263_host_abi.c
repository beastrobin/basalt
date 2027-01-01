/* M263: the thin C ABI for the BLOOD-IFIED VISION HOST RESIDUAL - the GENI 20-byte header + embedding
 * bytes marshalling + the encoder context shape / layer parameter organization (the pure host derived
 * dims). The C++ keeps the mandatory C ABI / accessors (m244_set_context + the m244 accessors), the
 * actual allocation (the encoder's buffers), the mature GEMM (gemm_bf16w / gemm_f32w) + the external
 * stb decoder. The Blood code (m263_host.blood, bbm263h) does:
 *   - mode 0 (GENI marshal): the GENI 20-byte header construction (5 int32 LE {magic 0x31455653, rows,
 *     cw/32, ch/32, proj}) + the embedding bytes marshalling (emb_n floats copied to out+20).
 *   - mode 1 (ctx dims): the encoder context shape / layer parameter organization (the pure host derived
 *     dims m = n/4, P = proj, QBg = 64, nqbg = ceil(n/QBg), kqg = 1/sqrt(D), tsg = pow(10000, -2/36),
 *     Sg = hy4 ? edge : 48).
 * The C++ sets the context (m263_set_geni / m263_set_ctx) + calls m263_geni_marshal() / m263_ctx_dims()
 * (which dispatch to the Blood entry). The Blood code reads the context via the accessors + orchestrates
 * (the raw memory writes via the C ABI helpers m263_write_u32_le / m263_write_u64_le / m263_write_f32 /
 * m263_memcpy - the raw memory stays in C, the marshalling / dimension orchestration is Blood). */
#include <stdint.h>
#include <string.h>

struct M263Ctx {
    int mode;   /* 0 = GENI marshal, 1 = ctx dims */
    uint64_t emb_ptr, emb_n, rows, cw32, ch32, proj, out_ptr, cap;   /* GENI marshal */
    uint64_t n, D, hy4, edge, ctx_out_ptr;                           /* ctx dims */
    int64_t result;
};
static __thread struct M263Ctx g_c263;
static __thread int g_active263;
static __thread int g_ready263;

__declspec(dllexport) void m263_set_geni(uint64_t emb_ptr, uint64_t emb_n, uint64_t rows, uint64_t cw32,
                                         uint64_t ch32, uint64_t proj, uint64_t out_ptr, uint64_t cap) {
    g_ready263 = 1;
    g_c263.mode = 0;
    g_c263.emb_ptr = emb_ptr; g_c263.emb_n = emb_n; g_c263.rows = rows;
    g_c263.cw32 = cw32; g_c263.ch32 = ch32; g_c263.proj = proj;
    g_c263.out_ptr = out_ptr; g_c263.cap = cap;
}

__declspec(dllexport) void m263_set_ctx(uint64_t n, uint64_t D, uint64_t hy4, uint64_t edge,
                                        uint64_t proj, uint64_t ctx_out_ptr) {
    g_ready263 = 1;
    g_c263.mode = 1;
    g_c263.n = n; g_c263.D = D; g_c263.hy4 = hy4; g_c263.edge = edge;
    g_c263.proj = proj; g_c263.ctx_out_ptr = ctx_out_ptr;
}

/* the accessors for the Blood code */
__declspec(dllexport) uint64_t m263_mode() { return g_active263 ? (uint64_t)g_c263.mode : 2; }
__declspec(dllexport) uint64_t m263_g(int which) {
    switch (which) {
        case 0: return g_c263.emb_ptr;
        case 1: return g_c263.emb_n;
        case 2: return g_c263.rows;
        case 3: return g_c263.cw32;
        case 4: return g_c263.ch32;
        case 5: return g_c263.proj;
        case 6: return g_c263.out_ptr;
        case 7: return g_c263.cap;
        case 8: return g_c263.n;
        case 9: return g_c263.D;
        case 10: return g_c263.hy4;
        case 11: return g_c263.edge;
        case 12: return g_c263.ctx_out_ptr;
    }
    return 0;
}
__declspec(dllexport) void m263_set_result(int64_t r) { g_c263.result = r; }

/* the raw memory helpers (the C++ out_ptr / emb_ptr / ctx_out_ptr). The raw memory stays in C; the
 * marshalling / dimension orchestration (which field, which order, the need computation) is Blood. */
__declspec(dllexport) void m263_write_u32_le(uint64_t ptr, uint64_t val) {
    *(uint32_t*)(uintptr_t)ptr = (uint32_t)val;
}
__declspec(dllexport) void m263_write_u64_le(uint64_t ptr, uint64_t val) {
    *(uint64_t*)(uintptr_t)ptr = val;
}
__declspec(dllexport) void m263_write_f32(uint64_t ptr, float val) {
    *(float*)(uintptr_t)ptr = val;
}
__declspec(dllexport) void m263_memcpy(uint64_t dst, uint64_t src, uint64_t n) {
    memcpy((void*)(uintptr_t)dst, (const void*)(uintptr_t)src, (size_t)n);
}

/* Stable Blood export: only the native owner opens the dispatch interval. */
extern uint8_t m263_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);

static int64_t m263_run(int mode) {
    if (g_active263 || !g_ready263 || g_c263.mode != mode) return -1;
    g_ready263 = 0;
    if (blood_thread_enter() != 0) {
        memset(&g_c263, 0, sizeof(g_c263)); return -1;
    }
    g_c263.result = -1;
    g_active263 = 1;
    const uint8_t rc = m263_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    g_active263 = 0;
    blood_thread_leave();
    const int64_t result = g_c263.result;
    memset(&g_c263, 0, sizeof(g_c263));
    return rc != 0 || trap != 0 ? -1 : result;
}
__declspec(dllexport) int64_t m263_geni_marshal() { return m263_run(0); }
__declspec(dllexport) int64_t m263_ctx_dims() { return m263_run(1); }
