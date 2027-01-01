/* M229: the C ABI the stock C++ encoder calls for the ATTENTION OUTPUT HEAD TRANSPOSE - the
 * attend_all att scatter (src/vision/encoder_cpu.cpp:148): the per-head attention output oc [rows][D]
 * scattered to att [(q0+r)*E + hd*D .. +D] (the head concatenation into att [n][E], the strided
 * scatter at the head offset hd*D, stride E). This is the attention OUTPUT head orchestration (M227
 * did the qkv k/v INPUT split + transpose; this is the output head concatenation - not repeating the
 * qkv layout). M229 moves this to Blood. The q*k^T + *v gemm stay stock (the original library).
 *
 * The M195 thread-safe pattern: a `static __thread` request slot set by m229_head_scatter right before
 * the dispatch and cleared after; the C entry validates rows/D/E + the bound + the null pointers
 * (explicit error codes), m229hs_dispatch runs the Blood entry, and the host checks that Blood wrote
 * the full att scatter.
 *
 * Error codes (returned by m229_head_scatter): 0 ok; 1 a null pointer; 2 rows/D/E <= 0; 3 over the
 * bound; 4 rows*D overflows; 7 runtime failure; 5 Blood did not write the full att scatter.
 */
#include <stdint.h>
#include <stddef.h>

#define M229HS_MAX_ELEMS 1073741824ULL   /* 1 Gi elements */

static __thread const float* g_oc = NULL;
static __thread float* g_att = NULL;
static __thread int64_t g_q0 = 0;
static __thread int64_t g_hd = 0;
static __thread int64_t g_rows = 0;
static __thread int64_t g_D = 0;
static __thread int64_t g_E = 0;
static __thread int64_t g_err = 0;
static __thread int64_t g_att_written = 0;

uint64_t m229_read_oc(float* out, uint64_t outlen) {
    if (!g_oc || outlen == 0) return 0;
    uint64_t n = (uint64_t) g_rows * (uint64_t) g_D;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_oc[i];
    return n;
}
/* the strided scatter: g_att[(q0+r)*E + hd*D + i] = src[r*D + i] for r in 0..rows-1, i in 0..D-1 */
uint64_t m229_write_att(const float* src, uint64_t srclen) {
    if (!g_att || !src || srclen == 0) return 0;
    uint64_t need = (uint64_t) g_rows * (uint64_t) g_D;
    if (need > srclen) { g_att_written = 0; return 0; }  /* no partial scatter */
    uint64_t wrote = 0;
    for (int64_t r = 0; r < g_rows; ++r)
        for (int64_t i = 0; i < g_D; ++i) {
            g_att[((uint64_t) g_q0 + (uint64_t) r) * (uint64_t) g_E + (uint64_t) g_hd * (uint64_t) g_D + (uint64_t) i] = src[(uint64_t) r * (uint64_t) g_D + (uint64_t) i];
            ++wrote;
        }
    g_att_written = (int64_t) wrote;
    return wrote;
}
uint64_t m229_q0() { return (uint64_t) g_q0; }
uint64_t m229_hd() { return (uint64_t) g_hd; }
uint64_t m229_rows() { return (uint64_t) g_rows; }
uint64_t m229_D() { return (uint64_t) g_D; }
uint64_t m229_E() { return (uint64_t) g_E; }

/* Blood 0.0.30 generated header: stable dispatcher and foreign-thread lifecycle. */
extern uint8_t m229hs_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);
static void clear_request(void) {
    g_oc = NULL; g_att = NULL;
    g_q0 = 0; g_hd = 0; g_rows = 0; g_D = 0; g_E = 0; g_att_written = 0;
}

__declspec(dllexport)
int m229_head_scatter(const float* oc, float* att, int q0, int hd, int rows, int D, int E) {
    if (rows <= 0 || D <= 0 || E <= 0 || q0 < 0 || hd < 0) return 2;
    if (!oc || !att) return 1;
    // The caller owns the full tensor. Reject impossible head spans and address arithmetic before touching it.
    if (((uint64_t) hd + 1u) * (uint64_t) D > (uint64_t) E) return 3;
    const uint64_t stride = (uint64_t) E;
    if ((uint64_t) q0 + (uint64_t) rows > (SIZE_MAX / sizeof(float)) / stride) return 3;
    uint64_t nelem = (uint64_t) rows * (uint64_t) D;
    if (nelem > M229HS_MAX_ELEMS) return 3;
    g_oc = oc; g_att = att;
    g_q0 = q0; g_hd = hd; g_rows = rows; g_D = D; g_E = E;
    g_err = 0;
    g_att_written = 0;
    if (blood_thread_enter() != 0) { clear_request(); return 7; }
    const uint8_t dispatch_rc = m229hs_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    blood_thread_leave();
    int rc_local = (int) g_err;
    if (trap != 0 || (dispatch_rc != 0 && dispatch_rc != 200)) rc_local = 7;
    else if (rc_local == 0 && (g_att_written != (int64_t) nelem || dispatch_rc == 200)) rc_local = 5;
    clear_request();
    return rc_local;
}