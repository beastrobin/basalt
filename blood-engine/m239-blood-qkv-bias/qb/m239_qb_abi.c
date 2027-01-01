/* M239: the C ABI the stock C++ encoder calls for the QKV BROADCAST BIAS ADD - the encoder's qkv bias
 * add (src/vision/encoder_cpu.cpp:405): r[i] += L.bqkv[i] for i in 0..3E-1, per token t (the qkv
 * projection bias, a broadcast add - the same bqkv [3E] added to every token's qkv row [3E]). This is
 * the LAST explicit encoder non-GEMM host step (the M235 eleven ops + this = TWELVE). M239 moves it to
 * Blood. The qkv gemm + the q*k^T + *v gemm stay stock (the original library).
 *
 * The M195 thread-safe pattern: a `static __thread` request slot set by m239_qkv_bias right before the
 * dispatch and cleared after; the C entry validates n/E + the bound + the null pointers (explicit error
 * codes), m239qb_dispatch runs the Blood entry, and the host checks that Blood wrote the full qkv.
 *
 * Error codes (returned by m239_qkv_bias): 0 ok; 1 a null pointer; 2 n/E <= 0; 3 over the bound;
 * 4 n*3E overflows; 7 runtime failure; 5 Blood did not write the full qkv.
 */
#include <stdint.h>
#include <stddef.h>

#define M239QB_MAX_ELEMS 1073741824ULL   /* 1 Gi elements */

static __thread float* g_qkv = NULL;
static __thread const float* g_bqkv = NULL;
static __thread int64_t g_n = 0;
static __thread int64_t g_E = 0;
static __thread int64_t g_err = 0;
static __thread int64_t g_qkv_written = 0;

/* the qkv bias add: qkv[t*3E + i] += bqkv[i] (the broadcast add, per token, 3E channels). Blood reads
 * the whole qkv [n*3E] + the bqkv [3E], does qbuf[idx] += bbuf[idx % 3E], writes the qkv back. */
uint64_t m239_read_qkv(float* out, uint64_t outlen) {
    if (!g_qkv || !out || outlen == 0) return 0;
    uint64_t need = (uint64_t) g_n * (3u * (uint64_t) g_E);
    if (need > outlen) need = outlen;
    for (uint64_t i = 0; i < need; ++i) out[i] = g_qkv[i];
    return need;
}
uint64_t m239_read_bqkv(float* out, uint64_t outlen) {
    if (!g_bqkv || !out || outlen == 0) return 0;
    uint64_t need = 3u * (uint64_t) g_E;
    if (need > outlen) need = outlen;
    for (uint64_t i = 0; i < need; ++i) out[i] = g_bqkv[i];
    return need;
}
uint64_t m239_write_qkv(const float* src, uint64_t srclen) {
    if (!g_qkv || !src || srclen == 0) return 0;
    uint64_t need = (uint64_t) g_n * (3u * (uint64_t) g_E);
    if (need > srclen) need = srclen;
    for (uint64_t i = 0; i < need; ++i) g_qkv[i] = src[i];
    g_qkv_written = (int64_t) need;
    return need;
}
uint64_t m239_n() { return (uint64_t) g_n; }
uint64_t m239_E() { return (uint64_t) g_E; }

/* Blood 0.0.30 generated header: stable dispatcher and foreign-thread lifecycle. */
extern uint8_t m239qb_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);
static void clear_request(void) {
    g_qkv = NULL; g_bqkv = NULL; g_n = 0; g_E = 0; g_qkv_written = 0;
}

__declspec(dllexport)
int m239_qkv_bias(float* qkv, const float* bqkv, int n, int E) {
    if (n <= 0 || E <= 0) return 2;
    if (!qkv || !bqkv) return 1;
    uint64_t nelem = (uint64_t) n * (3u * (uint64_t) E);
    if (nelem > M239QB_MAX_ELEMS) return 3;
    g_qkv = qkv; g_bqkv = bqkv;
    g_n = n; g_E = E;
    g_err = 0;
    g_qkv_written = 0;
    if (blood_thread_enter() != 0) { clear_request(); return 7; }
    const uint8_t dispatch_rc = m239qb_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    blood_thread_leave();
    int rc_local = (int) g_err;
    if (trap != 0 || (dispatch_rc != 0 && dispatch_rc != 200)) rc_local = 7;
    else if (rc_local == 0 && (g_qkv_written != (int64_t) nelem || dispatch_rc == 200)) rc_local = 5;
    clear_request();
    return rc_local;
}