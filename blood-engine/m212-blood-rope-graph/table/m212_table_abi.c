/* M209: the C ABI the host calls for the RoPE TABLE computation (the cos/sin rotation table + the
 * position coordinates). The stock encoder (src/vision/encoder_cpu.cpp:268-283) computes, per patch t:
 * the position coordinates py/px (integer, from t and the grid gx), then th = py, and for j in 0..36
 * (th = px at j==18) rc[t*36+j] = cosf(th), rs[t*36+j] = sinf(th), th *= ts (ts = powf(10000, -2/36)).
 * M209 moves this table computation to Blood: the position coordinates (integer, exact) + the cos/sin
 * (std.f32.cos/sin) + th *= ts. ts is passed in from C (the stock powf), so the direct diff is purely
 * the cos/sin accuracy (the position coordinates are integer-exact, ts identical).
 *
 * The M195 thread-safe pattern (NOT a global lock-free slot): a `static __thread` request slot set by
 * m212_table right before the dispatch and cleared after; the C entry validates n/gx + the bound + the
 * null pointers (explicit error codes), m212_dispatch runs the Blood entry, and the host checks that
 * Blood wrote the full rc/rs.
 *
 * Error codes (returned by m212_table): 0 ok; 1 a null pointer; 2 n/gx <= 0; 3 over the bound;
 * 4 n*36 overflows; 7 runtime failure; 5 Blood did not write the full rc/rs.
 */
#include <stdint.h>
#include <stddef.h>

#define M212TABLE_MAX_PATCHES 1048576ULL   /* 1M patches */

static __thread int64_t g_n = 0;
static __thread int64_t g_gx = 0;
static __thread float g_ts = 0.0f;
static __thread float* g_rc = NULL;
static __thread float* g_rs = NULL;
static __thread int64_t g_err = 0;
static __thread int64_t g_rc_written = 0;
static __thread int64_t g_rs_written = 0;

uint64_t m212_n(void) { return (uint64_t) g_n; }
uint64_t m212_gx(void) { return (uint64_t) g_gx; }
float m212_ts(void) { return g_ts; }
uint64_t m212_write_rc(const float* src, uint64_t srclen) {
    if (!g_rc || !src || srclen == 0) return 0;
    uint64_t n = (uint64_t) g_n * 36u;
    if (n > srclen) n = srclen;
    for (uint64_t i = 0; i < n; ++i) g_rc[i] = src[i];
    g_rc_written = (int64_t) n;
    return n;
}
uint64_t m212_write_rs(const float* src, uint64_t srclen) {
    if (!g_rs || !src || srclen == 0) return 0;
    uint64_t n = (uint64_t) g_n * 36u;
    if (n > srclen) n = srclen;
    for (uint64_t i = 0; i < n; ++i) g_rs[i] = src[i];
    g_rs_written = (int64_t) n;
    return n;
}

/* Blood 0.0.30 generated header: stable dispatcher and foreign-thread lifecycle. */
extern uint8_t m212table_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);
static void clear_request(void) {
    g_n = 0; g_gx = 0; g_ts = 0.0f; g_rc = NULL; g_rs = NULL;
    g_rc_written = 0; g_rs_written = 0;
}

__declspec(dllexport)
int m212_table(int n, int gx, float ts, float* rc, float* rs) {
    if (n <= 0 || gx < 2) return 2;
    if (!rc || !rs) return 1;
    uint64_t nelem = (uint64_t) n * 36u;
    if (nelem > M212TABLE_MAX_PATCHES * 36u) return 3;
    g_n = n; g_gx = gx; g_ts = ts; g_rc = rc; g_rs = rs;
    g_err = 0;
    g_rc_written = 0;
    g_rs_written = 0;
    if (blood_thread_enter() != 0) { clear_request(); return 7; }
    const uint8_t dispatch_rc = m212table_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    blood_thread_leave();
    int rc_local = (int) g_err;
    if (trap != 0 || (dispatch_rc != 0)) rc_local = 7;
    else if (rc_local == 0 && ((g_rc_written != (int64_t) nelem || g_rs_written != (int64_t) nelem))) rc_local = 5;
    clear_request();
    return rc_local;
}