/* M223: the C ABI the stock C++ encoder calls for the RESIDUAL ADD (the x += tmp + b, the attention
 * residual with bo + the ffn residual with bdown, src/vision/encoder_cpu.cpp:383-386 + :420-423). The
 * stock encoder, per layer, after the wo / wdown gemm: x[t*E+c] += tmp[t*E+c] + b[c] (the residual
 * add, the attention residual with L.bo + the ffn residual with L.bdown). M223 moves this to Blood
 * (in-place on x). The gemm stays stock (the original library).
 *
 * The M195 thread-safe pattern: a `static __thread` request slot set by m223_residual right before the
 * dispatch and cleared after; the C entry validates n/E + the bound + the null pointers (explicit
 * error codes), m223res_dispatch runs the Blood entry, and the host checks that Blood wrote the full
 * x.
 *
 * Error codes (returned by m223_residual): 0 ok; 1 a null pointer; 2 n/E <= 0; 3 over the bound;
 * 4 n*E overflows; 7 runtime failure; 5 Blood did not write the full x.
 */
#include <stdint.h>
#include <stddef.h>

#define M223RES_MAX_ELEMS 1073741824ULL   /* 1 Gi elements */

static __thread float* g_x = NULL;
static __thread const float* g_tmp = NULL;
static __thread const float* g_b = NULL;
static __thread int64_t g_n = 0;
static __thread int64_t g_E = 0;
static __thread int64_t g_err = 0;
static __thread int64_t g_y_written = 0;

uint64_t m223_read_x(float* out, uint64_t outlen) {
    if (!g_x || outlen == 0) return 0;
    uint64_t n = (uint64_t) g_n * (uint64_t) g_E;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_x[i];
    return n;
}
uint64_t m223_read_tmp(float* out, uint64_t outlen) {
    if (!g_tmp || outlen == 0) return 0;
    uint64_t n = (uint64_t) g_n * (uint64_t) g_E;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_tmp[i];
    return n;
}
uint64_t m223_read_b(float* out, uint64_t outlen) {
    if (!g_b || outlen == 0) return 0;
    uint64_t n = (uint64_t) g_E;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_b[i];
    return n;
}
uint64_t m223_write_y(const float* src, uint64_t srclen) {
    if (!g_x || !src || srclen == 0) return 0;
    uint64_t n = (uint64_t) g_n * (uint64_t) g_E;
    if (n > srclen) n = srclen;
    for (uint64_t i = 0; i < n; ++i) g_x[i] = src[i];
    g_y_written = (int64_t) n;
    return n;
}
uint64_t m223_n() { return (uint64_t) g_n; }
uint64_t m223_E() { return (uint64_t) g_E; }

/* Blood 0.0.30 generated header: stable dispatcher and foreign-thread lifecycle. */
extern uint8_t m223res_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);
static void clear_request(void) {
    g_x = NULL; g_tmp = NULL; g_b = NULL; g_n = 0; g_E = 0; g_y_written = 0;
}

__declspec(dllexport)
int m223_residual(float* x, const float* tmp, const float* b, int n, int E) {
    if (n <= 0 || E <= 0) return 2;
    if (!x || !tmp || !b) return 1;
    uint64_t nelem = (uint64_t) n * (uint64_t) E;
    if (nelem > M223RES_MAX_ELEMS) return 3;
    g_x = x; g_tmp = tmp; g_b = b;
    g_n = n; g_E = E;
    g_err = 0;
    g_y_written = 0;
    if (blood_thread_enter() != 0) { clear_request(); return 7; }
    const uint8_t dispatch_rc = m223res_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    blood_thread_leave();
    int rc_local = (int) g_err;
    if (trap != 0 || (dispatch_rc != 0 && dispatch_rc != 200)) rc_local = 7;
    else if (rc_local == 0 && (g_y_written != (int64_t) nelem || dispatch_rc == 200)) rc_local = 5;
    clear_request();
    return rc_local;
}