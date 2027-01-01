/* M244: the thin C ABI for the WHOLE-ENCODER GRAPH ORCHESTRATION IN BLOOD. The C++ keeps the mature
 * GEMM (gemm_bf16w / gemm_f32w, the original library); the Blood code (m244_graph.blood, bbm244g)
 * orchestrates the encode's control flow (the embed -> RoPE table -> layer loop -> merge, with each
 * layer's attention -> FFN scheduled by Blood).
 *
 * The graph dll is SELF-CONTAINED (pure C, the blood build compiles it): it defines its own op hooks
 * (g244_ln ... g244_qkv_bias, the Blood dll entries set by the host via m244_set_ophooks) + its own
 * counts (c244_ln ... c244_qkv_bias, incremented by the ABI wrappers) + the gemm function pointers
 * (g244_gemm_bf16 / g244_gemm_f32, the host's gemm set via m244_set_gemm - so no gemm_cpu.cpp link is
 * needed in the cdylib). The host sets the graph dll's op hooks to the SAME Blood dll entries as the
 * encoder's op hooks (the M235/M239 twelve), so the blood_graph arm fires the same ops as the all_twelve
 * arm. The Blood orchestration calls the ABI wrappers (m244_ln ...), which call the op hooks + increment
 * the counts. The host reads the counts via m244_read_counts.
 *
 * The C++ (m244_encoder_cpu.cpp) sets a thread_local context (the buffer + weight pointers + the dims +
 * the layers) before calling m244_run_encode -> the Blood orchestration. The op order is preserved
 * exactly (the same ops in the same order as the C++ control flow), so the Blood-orchestrated GENI is
 * BITWISE identical to the M239 all_twelve GENI.
 *
 * The Layer struct (encoder_cpu.hpp:36-39) is 14 pointers: ln1w ln1b ln2w ln2b bqkv bo bup bdown wqkv
 * wo wup wdown ls1 ls2. m244_lwt(layer, which) maps which (0=ln1w 1=ln1b 2=ln2w 3=ln2b 4=wqkv 5=bqkv
 * 6=wo 7=bo 8=wup 9=bup 10=wdown 11=bdown) to the struct offset {0,1,2,3,8,4,9,5,10,6,11,7}. */
#include <stdint.h>
#include <string.h>

/* the op hook function pointer types (the Blood dll entries) */
typedef int (*m244_ln_fn)(const float*, const float*, const float*, float*, int, int, float);
typedef int (*m244_gelu_fn)(const float*, const float*, float*, int, int);
typedef int (*m244_softmax_fn)(float*, int, int, float);
typedef int (*m244_table_fn)(int, int, float, float*, float*);
typedef int (*m244_rot_fn)(const float*, const float*, const float*, float*, int, int, int, int);
typedef int (*m244_pos_fn)(const float*, const float*, const float*, int, int, int, int, int);
typedef int (*m244_residual_fn)(float*, const float*, const float*, int, int);
typedef int (*m244_merge_fn)(float*, const float*, int, int);
typedef int (*m244_layout_fn)(const float*, float*, float*, int, int, int, int);
typedef int (*m244_head_scatter_fn)(const float*, float*, int, int, int, int, int);
typedef int (*m244_q_gather_fn)(const float*, float*, int, int, int, int, int);
typedef int (*m244_qkv_bias_fn)(float*, const float*, int, int);
typedef void (*m244_gemm_bf16_fn)(const float*, const uint16_t*, float*, int, int, int, int, int);
typedef void (*m244_gemm_f32_fn)(const float*, const float*, float*, int, int, int, int);

static m244_ln_fn g244_ln = 0;
static m244_gelu_fn g244_gelu = 0;
static m244_softmax_fn g244_softmax = 0;
static m244_table_fn g244_table = 0;
static m244_rot_fn g244_rot = 0;
static m244_pos_fn g244_pos = 0;
static m244_residual_fn g244_residual = 0;
static m244_merge_fn g244_merge = 0;
static m244_layout_fn g244_layout = 0;
static m244_head_scatter_fn g244_head_scatter = 0;
static m244_q_gather_fn g244_q_gather = 0;
static m244_qkv_bias_fn g244_qkv_bias = 0;
static m244_gemm_bf16_fn g244_gemm_bf16 = 0;
static m244_gemm_f32_fn g244_gemm_f32 = 0;
static int c244_ln = 0, c244_gelu = 0, c244_softmax = 0, c244_table = 0, c244_rot = 0, c244_pos = 0;
static int c244_residual = 0, c244_merge = 0, c244_layout = 0, c244_head_scatter = 0, c244_q_gather = 0, c244_qkv_bias = 0;

/* the thread_local context (the C++ sets it before the Blood orchestration) */
struct M244Ctx {
    float *p16, *x, *h, *qkv, *att, *tmp, *ffn, *kh, *vt, *mid, *out, *qc, *sc, *oc, *rc, *rs;
    const float *wpatch, *pos, *bpatch, *postw, *postb, *bm0, *bm2;
    const uint16_t *wm0, *wm2;
    const void* layers;   /* the CpuEncoder::Layer array (14 pointers each) */
    int n, E, F, H, D, gx, gy, layers_n, m, P, T, S, QB, nqb;
    float eps, kq, ts;
    int round_;
};
static __thread struct M244Ctx g_c244;
static __thread int g_err244 = 0;
static __thread int g_active244 = 0;

#define M244_F32(u) (*(const float*)&(u))

/* the Layer struct pointer offset for each m244_lwt "which" (the struct: ln1w ln1b ln2w ln2b bqkv bo
 * bup bdown wqkv wo wup wdown ls1 ls2 = 14 pointers) */
static const int M244_LWT_OFF[12] = {0, 1, 2, 3, 8, 4, 9, 5, 10, 6, 11, 7};

__declspec(dllexport) void m244_set_context(uint64_t p16, uint64_t x, uint64_t h, uint64_t qkv, uint64_t att,
        uint64_t tmp, uint64_t ffn, uint64_t kh, uint64_t vt, uint64_t mid, uint64_t out, uint64_t qc,
        uint64_t sc, uint64_t oc, uint64_t rc, uint64_t rs, uint64_t wpatch, uint64_t pos, uint64_t bpatch,
        uint64_t postw, uint64_t postb, uint64_t bm0, uint64_t bm2, uint64_t wm0, uint64_t wm2,
        const void* layers, int n, int E, int F, int H, int D, int gx, int gy, int layers_n, int m, int P,
        int T, int S, int QB, int nqb, float eps, float kq, float ts, int round_) {
    g_c244.p16 = (float*)p16; g_c244.x = (float*)x; g_c244.h = (float*)h; g_c244.qkv = (float*)qkv;
    g_c244.att = (float*)att; g_c244.tmp = (float*)tmp; g_c244.ffn = (float*)ffn; g_c244.kh = (float*)kh;
    g_c244.vt = (float*)vt; g_c244.mid = (float*)mid; g_c244.out = (float*)out; g_c244.qc = (float*)qc;
    g_c244.sc = (float*)sc; g_c244.oc = (float*)oc; g_c244.rc = (float*)rc; g_c244.rs = (float*)rs;
    g_c244.wpatch = (const float*)wpatch; g_c244.pos = (const float*)pos; g_c244.bpatch = (const float*)bpatch;
    g_c244.postw = (const float*)postw; g_c244.postb = (const float*)postb; g_c244.bm0 = (const float*)bm0;
    g_c244.bm2 = (const float*)bm2; g_c244.wm0 = (const uint16_t*)wm0; g_c244.wm2 = (const uint16_t*)wm2;
    g_c244.layers = layers;
    g_c244.n = n; g_c244.E = E; g_c244.F = F; g_c244.H = H; g_c244.D = D; g_c244.gx = gx; g_c244.gy = gy;
    g_c244.layers_n = layers_n; g_c244.m = m; g_c244.P = P; g_c244.T = T; g_c244.S = S; g_c244.QB = QB; g_c244.nqb = nqb;
    g_c244.eps = eps; g_c244.kq = kq; g_c244.ts = ts; g_c244.round_ = round_;
    g_err244 = 0;
}

/* set the graph dll's op hooks (the Blood dll entries) + reset the counts */
__declspec(dllexport) void m244_set_ophooks(uint64_t ln, uint64_t gelu, uint64_t softmax, uint64_t table,
        uint64_t rot, uint64_t pos, uint64_t residual, uint64_t merge, uint64_t layout, uint64_t head_scatter,
        uint64_t q_gather, uint64_t qkv_bias) {
    g244_ln = (m244_ln_fn)ln; g244_gelu = (m244_gelu_fn)gelu; g244_softmax = (m244_softmax_fn)softmax;
    g244_table = (m244_table_fn)table; g244_rot = (m244_rot_fn)rot; g244_pos = (m244_pos_fn)pos;
    g244_residual = (m244_residual_fn)residual; g244_merge = (m244_merge_fn)merge; g244_layout = (m244_layout_fn)layout;
    g244_head_scatter = (m244_head_scatter_fn)head_scatter; g244_q_gather = (m244_q_gather_fn)q_gather;
    g244_qkv_bias = (m244_qkv_bias_fn)qkv_bias;
    c244_ln = 0; c244_gelu = 0; c244_softmax = 0; c244_table = 0; c244_rot = 0; c244_pos = 0;
    c244_residual = 0; c244_merge = 0; c244_layout = 0; c244_head_scatter = 0; c244_q_gather = 0; c244_qkv_bias = 0;
}
/* set the graph dll's gemm function pointers (the host's gemm_bf16w / gemm_f32w) */
__declspec(dllexport) void m244_set_gemm(uint64_t bf16, uint64_t f32) {
    g244_gemm_bf16 = (m244_gemm_bf16_fn)bf16;
    g244_gemm_f32 = (m244_gemm_f32_fn)f32;
}
/* read the graph dll's counts: 0=ln 1=gelu 2=softmax 3=table 4=rot 5=pos 6=residual 7=merge 8=layout
 * 9=head_scatter 10=q_gather 11=qkv_bias */
__declspec(dllexport) uint64_t m244_read_counts(int which) {
    switch (which) {
        case 0: return (uint64_t)c244_ln; case 1: return (uint64_t)c244_gelu; case 2: return (uint64_t)c244_softmax;
        case 3: return (uint64_t)c244_table; case 4: return (uint64_t)c244_rot; case 5: return (uint64_t)c244_pos;
        case 6: return (uint64_t)c244_residual; case 7: return (uint64_t)c244_merge; case 8: return (uint64_t)c244_layout;
        case 9: return (uint64_t)c244_head_scatter; case 10: return (uint64_t)c244_q_gather; case 11: return (uint64_t)c244_qkv_bias;
    }
    return 0;
}

/* the mature GEMM (the original library) - the host's gemm via the function pointers */
__declspec(dllexport) int m244_gemm_bf16w(uint64_t a, uint64_t b, uint64_t c, uint64_t m, uint64_t n, uint64_t k, uint64_t T) {
    g244_gemm_bf16((const float*)a, (const uint16_t*)b, (float*)c, (int)m, (int)n, (int)k, (int)T, g_c244.round_);
    return 0;
}
__declspec(dllexport) int m244_gemm_f32w(uint64_t a, uint64_t b, uint64_t c, uint64_t m, uint64_t n, uint64_t k, uint64_t T) {
    g244_gemm_f32((const float*)a, (const float*)b, (float*)c, (int)m, (int)n, (int)k, (int)T);
    return 0;
}

/* the buffer accessors: 0=p16 1=x 2=h 3=qkv 4=att 5=tmp 6=ffn 7=kh 8=vt 9=mid 10=out 11=qc 12=sc 13=oc 14=rc 15=rs */
__declspec(dllexport) uint64_t m244_buf(int which) {
    switch (which) {
        case 0: return (uint64_t)g_c244.p16; case 1: return (uint64_t)g_c244.x; case 2: return (uint64_t)g_c244.h;
        case 3: return (uint64_t)g_c244.qkv; case 4: return (uint64_t)g_c244.att; case 5: return (uint64_t)g_c244.tmp;
        case 6: return (uint64_t)g_c244.ffn; case 7: return (uint64_t)g_c244.kh; case 8: return (uint64_t)g_c244.vt;
        case 9: return (uint64_t)g_c244.mid; case 10: return (uint64_t)g_c244.out; case 11: return (uint64_t)g_c244.qc;
        case 12: return (uint64_t)g_c244.sc; case 13: return (uint64_t)g_c244.oc; case 14: return (uint64_t)g_c244.rc;
        case 15: return (uint64_t)g_c244.rs;
    }
    return 0;
}
/* the global weight accessors: 0=wpatch 1=pos 2=bpatch 3=postw 4=postb 5=bm0 6=bm2 7=wm0 8=wm2 */
__declspec(dllexport) uint64_t m244_gwt(int which) {
    switch (which) {
        case 0: return (uint64_t)g_c244.wpatch; case 1: return (uint64_t)g_c244.pos; case 2: return (uint64_t)g_c244.bpatch;
        case 3: return (uint64_t)g_c244.postw; case 4: return (uint64_t)g_c244.postb; case 5: return (uint64_t)g_c244.bm0;
        case 6: return (uint64_t)g_c244.bm2; case 7: return (uint64_t)g_c244.wm0; case 8: return (uint64_t)g_c244.wm2;
    }
    return 0;
}
/* the per-layer weight accessors (the Layer struct: 14 pointers, M244_LWT_OFF maps which) */
__declspec(dllexport) uint64_t m244_lwt(int layer, int which) {
    const uint64_t* L = (const uint64_t*)g_c244.layers;
    return L[(size_t)layer * 14 + M244_LWT_OFF[which]];
}
/* the dims: 0=n 1=E 2=F 3=H 4=D 5=gx 6=gy 7=layers 8=m 9=P 10=T 11=S 12=QB 13=nqb */
__declspec(dllexport) uint64_t m244_dim(int which) {
    if (!g_active244) return 0;
    switch (which) {
        case 0: return (uint64_t)g_c244.n; case 1: return (uint64_t)g_c244.E; case 2: return (uint64_t)g_c244.F;
        case 3: return (uint64_t)g_c244.H; case 4: return (uint64_t)g_c244.D; case 5: return (uint64_t)g_c244.gx;
        case 6: return (uint64_t)g_c244.gy; case 7: return (uint64_t)g_c244.layers_n; case 8: return (uint64_t)g_c244.m;
        case 9: return (uint64_t)g_c244.P; case 10: return (uint64_t)g_c244.T; case 11: return (uint64_t)g_c244.S;
        case 12: return (uint64_t)g_c244.QB; case 13: return (uint64_t)g_c244.nqb;
    }
    return 0;
}
__declspec(dllexport) uint64_t m244_eps() { uint32_t b; float f = g_c244.eps; memcpy(&b, &f, 4); return b; }
__declspec(dllexport) uint64_t m244_kq() { uint32_t b; float f = g_c244.kq; memcpy(&b, &f, 4); return b; }
__declspec(dllexport) uint64_t m244_ts() { uint32_t b; float f = g_c244.ts; memcpy(&b, &f, 4); return b; }

/* the Blood op hooks (the ABI wrappers: call the graph dll's op hooks + increment the counts) */
__declspec(dllexport) int m244_ln(uint64_t x, uint64_t w, uint64_t b, uint64_t y, uint64_t rows, uint64_t n, uint64_t eps) {
    int r = g244_ln((const float*)x, (const float*)w, (const float*)b, (float*)y, (int)rows, (int)n, M244_F32(eps));
    ++c244_ln; return r;
}
__declspec(dllexport) int m244_gelu(uint64_t x, uint64_t b, uint64_t y, uint64_t rows, uint64_t C) {
    int r = g244_gelu((const float*)x, (const float*)b, (float*)y, (int)rows, (int)C);
    ++c244_gelu; return r;
}
__declspec(dllexport) int m244_softmax(uint64_t s, uint64_t rows, uint64_t n, uint64_t kq) {
    int r = g244_softmax((float*)s, (int)rows, (int)n, M244_F32(kq));
    ++c244_softmax; return r;
}
__declspec(dllexport) int m244_table(uint64_t n, uint64_t gx, uint64_t ts, uint64_t rc, uint64_t rs) {
    int r = g244_table((int)n, (int)gx, M244_F32(ts), (float*)rc, (float*)rs);
    ++c244_table; return r;
}
__declspec(dllexport) int m244_rot(uint64_t x, uint64_t rc, uint64_t rs, uint64_t y, uint64_t rows, uint64_t E, uint64_t H, uint64_t D) {
    int r = g244_rot((const float*)x, (const float*)rc, (const float*)rs, (float*)y, (int)rows, (int)E, (int)H, (int)D);
    ++c244_rot; return r;
}
__declspec(dllexport) int m244_pos(uint64_t x, uint64_t pos, uint64_t bpatch, uint64_t n, uint64_t E, uint64_t gx, uint64_t gy, uint64_t S) {
    int r = g244_pos((float*)x, (const float*)pos, (const float*)bpatch, (int)n, (int)E, (int)gx, (int)gy, (int)S);
    ++c244_pos; return r;
}
__declspec(dllexport) int m244_residual(uint64_t x, uint64_t tmp, uint64_t b, uint64_t n, uint64_t E) {
    int r = g244_residual((float*)x, (const float*)tmp, (const float*)b, (int)n, (int)E);
    ++c244_residual; return r;
}
__declspec(dllexport) int m244_merge(uint64_t out, uint64_t bm2, uint64_t m, uint64_t P) {
    int r = g244_merge((float*)out, (const float*)bm2, (int)m, (int)P);
    ++c244_merge; return r;
}
__declspec(dllexport) int m244_layout(uint64_t qkv, uint64_t kh, uint64_t vt, uint64_t n, uint64_t E, uint64_t H, uint64_t D) {
    int r = g244_layout((const float*)qkv, (float*)kh, (float*)vt, (int)n, (int)E, (int)H, (int)D);
    ++c244_layout; return r;
}
__declspec(dllexport) int m244_head_scatter(uint64_t oc, uint64_t att, uint64_t q0, uint64_t hd, uint64_t rows, uint64_t D, uint64_t E) {
    int r = g244_head_scatter((const float*)oc, (float*)att, (int)q0, (int)hd, (int)rows, (int)D, (int)E);
    ++c244_head_scatter; return r;
}
__declspec(dllexport) int m244_q_gather(uint64_t qkv, uint64_t qc, uint64_t q0, uint64_t hd, uint64_t rows, uint64_t D, uint64_t E) {
    int r = g244_q_gather((const float*)qkv, (float*)qc, (int)q0, (int)hd, (int)rows, (int)D, (int)E);
    ++c244_q_gather; return r;
}
__declspec(dllexport) int m244_qkv_bias(uint64_t qkv, uint64_t bqkv, uint64_t n, uint64_t E) {
    int r = g244_qkv_bias((float*)qkv, (const float*)bqkv, (int)n, (int)E);
    ++c244_qkv_bias; return r;
}

/* Stable Blood export: only the native owner opens the dispatch interval. */
extern uint8_t m244_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);

/* run the Blood-orchestrated encode (the whole graph orchestration in Blood) */
__declspec(dllexport) int m244_run_encode() {
    if (g_active244 || g_c244.n <= 0) return -1;
    if (blood_thread_enter() != 0) {
        memset(&g_c244, 0, sizeof(g_c244)); return -1;
    }
    g_active244 = 1;
    const uint8_t rc = m244_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    g_active244 = 0;
    blood_thread_leave();
    memset(&g_c244, 0, sizeof(g_c244));
    return rc != 0 || trap != 0 ? -1 : g_err244;
}