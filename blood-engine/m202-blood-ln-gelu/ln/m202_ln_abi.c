// m202ln_abi.c - M202LN: the C ABI + thread_local slots for the Blood layer_norm, with the M192 review
// fixes:
//   - the slots are CLEARED after the dispatch (no stale x/w/b/y pointers linger in the TLS once
//     m202_ln returns - a later getter on this thread sees empty slots, not the last call's buffers);
//   - rows/n are checked positive and bounded BEFORE the u64 cast, and rows*n is checked for overflow
//     (a negative/zero/oversized rows or n is a named error, not a wrapped huge `need`);
//   - x/w/b/y are null-checked; eps must be finite;
//   - m202_ln returns an explicit error code (0 = ok); after the dispatch it checks the Blood side
//     wrote the FULL y (g_y_written == rows*n) - a partial copy is a named error (5), not silent.
//
// The slots stay thread_local (every thread/encode has its own request - no cross-thread state, no
// global lock-free slot). The data crosses via the m89-style mutable [f32] params (whole tensor, one
// call, no per-row round trips).
#include <stdint.h>
#include <math.h>

#define M202LN_MAX_ROWS  1048576ULL     // 2^20 rows
#define M202LN_MAX_N     1048576ULL     // 2^20 cols
#define M202LN_MAX_ELEMS 1073741824ULL  // 2^30 elements (the rows*n product bound)

// the request slots (thread_local: per thread/encode - no cross-thread state)
static __thread const float* g_x = 0;
static __thread const float* g_w = 0;
static __thread const float* g_b = 0;
static __thread float* g_y = 0;
static __thread uint64_t g_rows = 0;
static __thread uint64_t g_n = 0;
static __thread float g_eps = 0.0f;
static __thread int g_err = 0;            // the last error code (0 ok)
static __thread uint64_t g_y_written = 0;  // how much of y the Blood side wrote

// clear this thread's slots (no stale pointers/shape linger after a call)
static void m202ln_clear(void) {
    g_x = 0; g_w = 0; g_b = 0; g_y = 0; g_rows = 0; g_n = 0; g_eps = 0.0f; g_y_written = 0;
}

// the extern service: Blood passes its own buffer (ptr, len); C copies the whole tensor in one call.
// A null slot (no request set on this thread) or null buffer copies nothing (returns 0) - the Blood
// side's completeness check / the C side's g_y_written check catch it.
uint64_t m202ln_read_x(float* out, uint64_t outlen) {
    if (!g_x || !out) return 0;
    uint64_t need = g_rows * g_n;
    uint64_t c = outlen < need ? outlen : need;
    for (uint64_t i = 0; i < c; i++) out[i] = g_x[i];
    return c;
}
uint64_t m202ln_read_w(float* out, uint64_t outlen) {
    if (!g_w || !out) return 0;
    uint64_t need = g_n;
    uint64_t c = outlen < need ? outlen : need;
    for (uint64_t i = 0; i < c; i++) out[i] = g_w[i];
    return c;
}
uint64_t m202ln_read_b(float* out, uint64_t outlen) {
    if (!g_b || !out) return 0;
    uint64_t need = g_n;
    uint64_t c = outlen < need ? outlen : need;
    for (uint64_t i = 0; i < c; i++) out[i] = g_b[i];
    return c;
}
uint64_t m202ln_write_y(const float* src, uint64_t srclen) {
    if (!g_y || !src) return 0;
    uint64_t need = g_rows * g_n;
    uint64_t c = srclen < need ? srclen : need;
    for (uint64_t i = 0; i < c; i++) g_y[i] = src[i];
    g_y_written = c;
    return c;
}
uint64_t m202ln_rows(void) { return g_rows; }
uint64_t m202ln_n(void) { return g_n; }
float m202ln_eps(void) { return g_eps; }
int m202ln_last_error(void) { return g_err; }

// Stable C export declared by the Blood 0.0.30 generated header. Every
// foreign-thread call is bracketed, and traps are observed before leaving.
extern uint8_t m202ln_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);

// the C ABI callback the encoder calls (the whole tensor at once). Returns 0 ok, else a named error
// code (the C++ side fail-closes on non-zero, it does not silently fall back to stock):
//   1 null x/w/b/y; 2 rows/n <= 0; 3 rows/n over the bound; 4 the rows*n product overflows;
//   5 the Blood side did not write the full y (partial copy); 6 eps not finite;
//   7 runtime entry/dispatch failure or trap.
__declspec(dllexport)
int m202_ln(const float* x, const float* w, const float* b, float* y, int rows, int n, float eps) {
    g_err = 0;
    g_y_written = 0;
    if (!x || !w || !b || !y) { g_err = 1; m202ln_clear(); return g_err; }
    if (rows <= 0 || n <= 0) { g_err = 2; m202ln_clear(); return g_err; }
    uint64_t ur = (uint64_t)rows;
    uint64_t un = (uint64_t)n;
    if (ur > M202LN_MAX_ROWS || un > M202LN_MAX_N) { g_err = 3; m202ln_clear(); return g_err; }
    uint64_t need = ur * un;
    if (need > M202LN_MAX_ELEMS) { g_err = 4; m202ln_clear(); return g_err; }
    if (!isfinite(eps)) { g_err = 6; m202ln_clear(); return g_err; }
    // set this thread's slots, dispatch to the Blood entry (the same thread)
    g_x = x; g_w = w; g_b = b; g_y = y;
    g_rows = ur; g_n = un; g_eps = eps;
    if (blood_thread_enter() != 0) {
        g_err = 7; m202ln_clear(); return g_err;
    }
    const uint8_t rc = m202ln_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    blood_thread_leave();
    // Runtime failures take precedence over completeness, including a trap after writing output.
    if (rc != 0 || trap != 0) { g_err = 7; }
    else if (g_y_written != need) { g_err = 5; }
    // clear the TLS slots (no stale pointers linger after the return)
    m202ln_clear();
    return g_err;
}
