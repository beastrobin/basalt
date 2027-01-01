/* M223: the C ABI the stock C++ encoder calls for the MERGE OUTPUT BIAS add (the out += bm2, the
 * final merge step's bias add, src/vision/encoder_cpu.cpp:460-463). The stock encoder, after the wm2
 * gemm: out[t*P+c] += bm2[c] (the merge output bias). M223 moves this to Blood (in-place on out). The
 * wm2 gemm stays stock (the original library).
 *
 * The M195 thread-safe pattern: a `static __thread` request slot set by m223_merge right before the
 * dispatch and cleared after; the C entry validates m/P + the bound + the null pointers (explicit
 * error codes), m223mrg_dispatch runs the Blood entry, and the host checks that Blood wrote the full
 * out.
 *
 * Error codes (returned by m223_merge): 0 ok; 1 a null pointer; 2 m/P <= 0; 3 over the bound;
 * 4 m*P overflows; 7 runtime failure; 5 Blood did not write the full out.
 */
#include <stdint.h>
#include <stddef.h>

#define M223MRG_MAX_ELEMS 1073741824ULL   /* 1 Gi elements */

static __thread float* g_out = NULL;
static __thread const float* g_bm2 = NULL;
static __thread int64_t g_m = 0;
static __thread int64_t g_P = 0;
static __thread int64_t g_err = 0;
static __thread int64_t g_y_written = 0;

uint64_t m223_read_out(float* out, uint64_t outlen) {
    if (!g_out || outlen == 0) return 0;
    uint64_t n = (uint64_t) g_m * (uint64_t) g_P;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_out[i];
    return n;
}
uint64_t m223_read_bm2(float* out, uint64_t outlen) {
    if (!g_bm2 || outlen == 0) return 0;
    uint64_t n = (uint64_t) g_P;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_bm2[i];
    return n;
}
uint64_t m223_write_y(const float* src, uint64_t srclen) {
    if (!g_out || !src || srclen == 0) return 0;
    uint64_t n = (uint64_t) g_m * (uint64_t) g_P;
    if (n > srclen) n = srclen;
    for (uint64_t i = 0; i < n; ++i) g_out[i] = src[i];
    g_y_written = (int64_t) n;
    return n;
}
uint64_t m223_m() { return (uint64_t) g_m; }
uint64_t m223_P() { return (uint64_t) g_P; }

/* Blood 0.0.30 generated header: stable dispatcher and foreign-thread lifecycle. */
extern uint8_t m223mrg_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);
static void clear_request(void) {
    g_out = NULL; g_bm2 = NULL; g_m = 0; g_P = 0; g_y_written = 0;
}

__declspec(dllexport)
int m223_merge(float* out, const float* bm2, int m, int P) {
    if (m <= 0 || P <= 0) return 2;
    if (!out || !bm2) return 1;
    uint64_t nelem = (uint64_t) m * (uint64_t) P;
    if (nelem > M223MRG_MAX_ELEMS) return 3;
    g_out = out; g_bm2 = bm2;
    g_m = m; g_P = P;
    g_err = 0;
    g_y_written = 0;
    if (blood_thread_enter() != 0) { clear_request(); return 7; }
    const uint8_t dispatch_rc = m223mrg_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    blood_thread_leave();
    int rc_local = (int) g_err;
    if (trap != 0 || (dispatch_rc != 0 && dispatch_rc != 200)) rc_local = 7;
    else if (rc_local == 0 && (g_y_written != (int64_t) nelem || dispatch_rc == 200)) rc_local = 5;
    clear_request();
    return rc_local;
}