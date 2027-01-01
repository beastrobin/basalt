/* M212: the C ABI the stock C++ encoder calls for the POSITION INTERPOLATION (the bilinear position
 * embedding + the bpatch add, the embed step, src/vision/encoder_cpu.cpp:247-264). The stock encoder,
 * per token t: the position coordinates py/px (integer, from t and the grid gx/gy), the grid coordinate
 * src(gx, S, px) -> x0/x1/dx + src(gy, S, py) -> y0/y1/dy (the scale-factor grid interpolation), then
 * the bilinear position embedding pe over the pos_ grid (S*S*E) + the bpatch add:
 *   pe = a*(1-dx)*(1-dy) + b*dx*(1-dy) + cc*(1-dx)*dy + d*dx*dy   (a/b/cc/d = the pos_ corners)
 *   x[t*E+c] += bpatch[c] + pe
 * M212 moves this to Blood (the real pos_/bpatch_ weights). x is rotated in-place (x=y).
 *
 * The M195 thread-safe pattern (NOT a global lock-free slot): a `static __thread` request slot set by
 * m212_pos right before the dispatch and cleared after; the C entry validates n/E/gx/gy/S + the bound +
 * the null pointers (explicit error codes), m212pos_dispatch runs the Blood entry, and the host checks
 * that Blood wrote the full x.
 *
 * Error codes (returned by m212_pos): 0 ok; 1 a null pointer; 2 n/E/gx/gy/S <= 0; 3 over the bound;
 * 4 n*E overflows; 7 runtime failure; 5 Blood did not write the full x.
 */
#include <stdint.h>
#include <stddef.h>

#define M212POS_MAX_ELEMS 1073741824ULL   /* 1 Gi elements */

static __thread float* g_x = NULL;
static __thread const float* g_pos = NULL;
static __thread const float* g_bpatch = NULL;
static __thread int64_t g_n = 0;
static __thread int64_t g_E = 0;
static __thread int64_t g_gx = 0;
static __thread int64_t g_gy = 0;
static __thread int64_t g_S = 0;
static __thread int64_t g_err = 0;
static __thread int64_t g_y_written = 0;

uint64_t m212_read_x(float* out, uint64_t outlen) {
    if (!g_x || outlen == 0) return 0;
    uint64_t n = (uint64_t) g_n * (uint64_t) g_E;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_x[i];
    return n;
}
uint64_t m212_read_pos(float* out, uint64_t outlen) {
    if (!g_pos || outlen == 0) return 0;
    uint64_t n = (uint64_t) g_S * (uint64_t) g_S * (uint64_t) g_E;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_pos[i];
    return n;
}
uint64_t m212_read_bpatch(float* out, uint64_t outlen) {
    if (!g_bpatch || outlen == 0) return 0;
    uint64_t n = (uint64_t) g_E;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_bpatch[i];
    return n;
}
uint64_t m212_write_y(const float* src, uint64_t srclen) {
    if (!g_x || !src || srclen == 0) return 0;
    uint64_t n = (uint64_t) g_n * (uint64_t) g_E;
    if (n > srclen) n = srclen;
    for (uint64_t i = 0; i < n; ++i) g_x[i] = src[i];
    g_y_written = (int64_t) n;
    return n;
}
uint64_t m212_n() { return (uint64_t) g_n; }
uint64_t m212_E() { return (uint64_t) g_E; }
uint64_t m212_gx() { return (uint64_t) g_gx; }
uint64_t m212_gy() { return (uint64_t) g_gy; }
uint64_t m212_S() { return (uint64_t) g_S; }

/* Blood 0.0.30 generated header: stable dispatcher and foreign-thread lifecycle. */
extern uint8_t m212pos_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);
static void clear_request(void) {
    g_x = NULL; g_pos = NULL; g_bpatch = NULL;
    g_n = 0; g_E = 0; g_gx = 0; g_gy = 0; g_S = 0; g_y_written = 0;
}

__declspec(dllexport)
int m212_pos(float* x, const float* pos, const float* bpatch,
             int n, int E, int gx, int gy, int S) {
    if (n <= 0 || E <= 0 || gx < 2 || gy <= 0 || S <= 0) return 2;
    if (!x || !pos || !bpatch) return 1;
    uint64_t nelem_x = (uint64_t) n * (uint64_t) E;
    if ((uint64_t) S > M212POS_MAX_ELEMS / (uint64_t) E / (uint64_t) S) return 3;
    uint64_t nelem_pos = (uint64_t) S * (uint64_t) S * (uint64_t) E;
    if (nelem_x > M212POS_MAX_ELEMS || nelem_pos > M212POS_MAX_ELEMS) return 3;
    g_x = x; g_pos = pos; g_bpatch = bpatch;
    g_n = n; g_E = E; g_gx = gx; g_gy = gy; g_S = S;
    g_err = 0;
    g_y_written = 0;
    if (blood_thread_enter() != 0) { clear_request(); return 7; }
    const uint8_t dispatch_rc = m212pos_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    blood_thread_leave();
    int rc_local = (int) g_err;
    if (trap != 0 || (dispatch_rc != 0 && dispatch_rc != 200)) rc_local = 7;
    else if (rc_local == 0 && (g_y_written != (int64_t) nelem_x || dispatch_rc == 200)) rc_local = 5;
    clear_request();
    return rc_local;
}