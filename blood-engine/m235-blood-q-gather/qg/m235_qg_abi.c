/* M235: the C ABI the stock C++ encoder calls for the ATTENTION Q INPUT GATHER - the attend_all q
 * gather (src/vision/encoder_cpu.cpp:79): the per-(head, block) strided gather of the q block from
 * qkv [n][3E] (at the head offset hd*D, stride 3E) into qc [rows][D] (the q input for the q*k^T gemm).
 * This completes the attention I/O orchestration (M227 did the k/v INPUT split + transpose; M229 did
 * the att OUTPUT head concatenation; this is the q INPUT gather). M235 moves this to Blood. The q*k^T
 * + *v gemm stay stock (the original library).
 *
 * The M195 thread-safe pattern: a `static __thread` request slot set by m235_q_gather right before the
 * dispatch and cleared after; the C entry validates rows/D/E + the bound + the null pointers (explicit
 * error codes), m235qg_dispatch runs the Blood entry, and the host checks that Blood wrote the full qc.
 *
 * Error codes (returned by m235_q_gather): 0 ok; 1 a null pointer; 2 rows/D/E <= 0; 3 over the bound;
 * 4 rows*D overflows; 7 runtime failure; 5 Blood did not write the full qc.
 */
#include <stdint.h>
#include <stddef.h>

#define M235QG_MAX_ELEMS 1073741824ULL   /* 1 Gi elements */

static __thread const float* g_qkv = NULL;
static __thread float* g_qc = NULL;
static __thread int64_t g_q0 = 0;
static __thread int64_t g_hd = 0;
static __thread int64_t g_rows = 0;
static __thread int64_t g_D = 0;
static __thread int64_t g_E = 0;
static __thread int64_t g_err = 0;
static __thread int64_t g_qc_written = 0;

/* the strided read of the q block: out[r*D + i] = qkv[(q0+r)*3E + hd*D + i] for r in 0..rows-1,
 * i in 0..D-1 (the qkv stride is 3E, the head offset hd*D) */
uint64_t m235_read_qblock(float* out, uint64_t outlen) {
    if (!g_qkv || !out || outlen == 0) return 0;
    uint64_t need = (uint64_t) g_rows * (uint64_t) g_D;
    if (need > outlen) return 0;  /* no out-of-range gather */
    uint64_t wrote = 0;
    for (int64_t r = 0; r < g_rows; ++r)
        for (int64_t i = 0; i < g_D; ++i) {
            out[(uint64_t) r * (uint64_t) g_D + (uint64_t) i] = g_qkv[((uint64_t) g_q0 + (uint64_t) r) * (3u * (uint64_t) g_E) + (uint64_t) g_hd * (uint64_t) g_D + (uint64_t) i];
            ++wrote;
        }
    return wrote;
}
uint64_t m235_write_qc(const float* src, uint64_t srclen) {
    if (!g_qc || !src || srclen == 0) return 0;
    uint64_t need = (uint64_t) g_rows * (uint64_t) g_D;
    if (need > srclen) need = srclen;
    for (uint64_t i = 0; i < need; ++i) g_qc[i] = src[i];
    g_qc_written = (int64_t) need;
    return need;
}
uint64_t m235_q0() { return (uint64_t) g_q0; }
uint64_t m235_hd() { return (uint64_t) g_hd; }
uint64_t m235_rows() { return (uint64_t) g_rows; }
uint64_t m235_D() { return (uint64_t) g_D; }
uint64_t m235_E() { return (uint64_t) g_E; }

/* Blood 0.0.30 generated header: stable dispatcher and foreign-thread lifecycle. */
extern uint8_t m235qg_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);
static void clear_request(void) {
    g_qkv = NULL; g_qc = NULL;
    g_q0 = 0; g_hd = 0; g_rows = 0; g_D = 0; g_E = 0; g_qc_written = 0;
}

__declspec(dllexport)
int m235_q_gather(const float* qkv, float* qc, int q0, int hd, int rows, int D, int E) {
    if (rows <= 0 || D <= 0 || E <= 0 || q0 < 0 || hd < 0) return 2;
    if (!qkv || !qc) return 1;
    // The caller owns the full tensor. Reject impossible head spans and address arithmetic before touching it.
    if (((uint64_t) hd + 1u) * (uint64_t) D > (uint64_t) E) return 3;
    const uint64_t stride = 3u * (uint64_t) E;
    if ((uint64_t) q0 + (uint64_t) rows > (SIZE_MAX / sizeof(float)) / stride) return 3;
    uint64_t nelem = (uint64_t) rows * (uint64_t) D;
    if (nelem > M235QG_MAX_ELEMS) return 3;
    g_qkv = qkv; g_qc = qc;
    g_q0 = q0; g_hd = hd; g_rows = rows; g_D = D; g_E = E;
    g_err = 0;
    g_qc_written = 0;
    if (blood_thread_enter() != 0) { clear_request(); return 7; }
    const uint8_t dispatch_rc = m235qg_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    blood_thread_leave();
    int rc_local = (int) g_err;
    if (trap != 0 || (dispatch_rc != 0 && dispatch_rc != 200)) rc_local = 7;
    else if (rc_local == 0 && (g_qc_written != (int64_t) nelem || dispatch_rc == 200)) rc_local = 5;
    clear_request();
    return rc_local;
}