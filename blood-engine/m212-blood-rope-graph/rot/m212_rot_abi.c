/* M206: the C ABI the stock C++ encoder calls for the RoPE rotation (the q/k 2D rotary, per layer).
 * m212_rot rotates the qkv in-place: for each token, q (part 0) + k (part 1), per head, the head's
 * D dims split into D/2 pairs (j, j+D/2), each pair rotated by (rc[t*36+j], rs[t*36+j]) - the stock
 * `v[j] = a*c - b*s; v[j+36] = a*s + b*c`. The rotation TABLE (rc/rs, cosf/sinf) stays stock; the
 * rotation ARITHMETIC is the Blood code. x=y=qkv (rows*3*E), rc/rs (rows*36).
 *
 * The M195 thread-safe pattern (NOT a global lock-free slot): a `static __thread` request slot set by
 * m212_rot right before the dispatch and cleared after; the C entry validates rows/E/H/D + the bound
 * + the null pointers (explicit error codes), m212_dispatch runs the Blood entry, and the host checks
 * that Blood wrote the full output. The Blood side reads x/rc/rs through the [f32] service params
 * (the pointer + length pair) and writes y back through write_y.
 *
 * Error codes (returned by m212_rot): 0 ok; 1 a null pointer; 2 rows/E/H/D <= 0; 3 over the bound;
 * 4 rows*3*E overflows; 5 Blood did not write the full y.
 */
#include <stdint.h>
#include <stddef.h>

#define M212ROT_MAX_ELEMS 1073741824ULL   /* 1 Gi elements */

static __thread const float* g_x = NULL;
static __thread const float* g_rc = NULL;
static __thread const float* g_rs = NULL;
static __thread float* g_y = NULL;
static __thread int64_t g_rows = 0;
static __thread int64_t g_E = 0;
static __thread int64_t g_H = 0;
static __thread int64_t g_D = 0;
static __thread int64_t g_err = 0;
static __thread int64_t g_y_written = 0;

uint64_t m212_read_x(float* out, uint64_t outlen) {
    if (!g_x || outlen == 0) return 0;
    uint64_t n = (uint64_t)g_rows * 3u * (uint64_t)g_E;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_x[i];
    return n;
}
uint64_t m212_read_rc(float* out, uint64_t outlen) {
    if (!g_rc || outlen == 0) return 0;
    uint64_t n = (uint64_t)g_rows * 36u;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_rc[i];
    return n;
}
uint64_t m212_read_rs(float* out, uint64_t outlen) {
    if (!g_rs || outlen == 0) return 0;
    uint64_t n = (uint64_t)g_rows * 36u;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_rs[i];
    return n;
}
uint64_t m212_write_y(const float* src, uint64_t srclen) {
    if (!g_y || !src || srclen == 0) return 0;
    uint64_t n = (uint64_t)g_rows * 3u * (uint64_t)g_E;
    if (n > srclen) n = srclen;
    for (uint64_t i = 0; i < n; ++i) g_y[i] = src[i];
    g_y_written = (int64_t) n;
    return n;
}
uint64_t m212_rows(void) { return (uint64_t) g_rows; }
uint64_t m212_E(void) { return (uint64_t) g_E; }
uint64_t m212_H(void) { return (uint64_t) g_H; }
uint64_t m212_D(void) { return (uint64_t) g_D; }
uint64_t m212_last_error(void) { return (uint64_t) g_err; }

/* The Blood entry, built by the cdylib build. The name carries $ and . (invalid in C identifiers),
 * so it is reached through an asm-renamed alias. ENTRY_HASH is replaced by the two-pass build. */
void m212_dispatch(void) __asm__("blood$bbm212rot_bbm212rot.main$ENTRY_HASH");

__declspec(dllexport)
int m212_rot(const float* x, const float* rc, const float* rs, float* y,
              int rows, int E, int H, int D) {
    if (rows <= 0 || E <= 0 || H <= 0 || D <= 0) return 2;
    if (!x || !rc || !rs || !y) return 1;
    uint64_t nelem_x = (uint64_t) rows * 3u * (uint64_t) E;
    uint64_t nelem_rc = (uint64_t) rows * 36u;
    if (nelem_x > M212ROT_MAX_ELEMS || nelem_rc > M212ROT_MAX_ELEMS) return 3;
    g_x = x; g_rc = rc; g_rs = rs; g_y = y;
    g_rows = rows; g_E = E; g_H = H; g_D = D;
    g_err = 0;
    g_y_written = 0;
    m212_dispatch();
    int rc_local = (int) g_err;
    if (rc_local == 0 && g_y_written != (int64_t) nelem_x) rc_local = 5;
    /* clear the slot after the dispatch (the M195 review fix: no stale request after the call) */
    g_x = NULL; g_rc = NULL; g_rs = NULL; g_y = NULL;
    return rc_local;
}