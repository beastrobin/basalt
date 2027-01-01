/* M217: the C ABI the stock C++ encoder calls for the ATTENTION SOFTMAX (row normalization,
 * src/vision/encoder_cpu.cpp attend_all:81-89). The stock encoder, per (head, block) of QB=64 query
 * rows over all n keys: the q*k^T scores sc [rows][n] (the gemm above), then per query row the softmax
 * row normalization:
 *   s[u] *= kq;  mx = max(s);            // the scale (kq = 1/sqrt(D)) + the max (overflow guard)
 *   s[u] = expf(s[u] - mx); sum += s[u]; // the exp(s - max) + the sum
 *   inv = 1/sum;  s[u] *= inv;           // the normalize
 * M217 moves this to Blood (the sc block [rows][n] scores, in-place). The q*k^T + the *v gemms stay
 * stock.
 *
 * The M195 thread-safe pattern: a `static __thread` request slot set by m217_softmax right before the
 * dispatch and cleared after; the C entry validates rows/n + the bound + the null pointer (explicit
 * error codes), m217sm_dispatch runs the Blood entry, and the host checks that Blood wrote the full
 * block.
 *
 * Error codes (returned by m217_softmax): 0 ok; 1 a null pointer; 2 rows/n <= 0; 3 over the bound;
 * 4 rows*n overflows; 7 runtime failure; 5 Blood did not write the full block.
 */
#include <stdint.h>
#include <stddef.h>

#define M217SM_MAX_ELEMS 1073741824ULL   /* 1 Gi elements */

static __thread float* g_s = NULL;
static __thread int64_t g_rows = 0;
static __thread int64_t g_n = 0;
static __thread float g_kq = 0.0f;
static __thread int64_t g_err = 0;
static __thread int64_t g_y_written = 0;

uint64_t m217_read_s(float* out, uint64_t outlen) {
    if (!g_s || outlen == 0) return 0;
    uint64_t n = (uint64_t) g_rows * (uint64_t) g_n;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_s[i];
    return n;
}
uint64_t m217_write_y(const float* src, uint64_t srclen) {
    if (!g_s || !src || srclen == 0) return 0;
    uint64_t n = (uint64_t) g_rows * (uint64_t) g_n;
    if (n > srclen) n = srclen;
    for (uint64_t i = 0; i < n; ++i) g_s[i] = src[i];
    g_y_written = (int64_t) n;
    return n;
}
uint64_t m217_rows() { return (uint64_t) g_rows; }
uint64_t m217_n() { return (uint64_t) g_n; }
float m217_kq() { return g_kq; }

/* Blood 0.0.30 generated header: stable dispatcher and foreign-thread lifecycle. */
extern uint8_t m217sm_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);
static void clear_request(void) {
    g_s = NULL; g_rows = 0; g_n = 0; g_kq = 0.0f; g_y_written = 0;
}

__declspec(dllexport)
int m217_softmax(float* s, int rows, int n, float kq) {
    if (rows <= 0 || n <= 0) return 2;
    if (!s) return 1;
    uint64_t nelem = (uint64_t) rows * (uint64_t) n;
    if (nelem > M217SM_MAX_ELEMS) return 3;
    g_s = s; g_rows = rows; g_n = n; g_kq = kq;
    g_err = 0;
    g_y_written = 0;
    if (blood_thread_enter() != 0) { clear_request(); return 7; }
    const uint8_t dispatch_rc = m217sm_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    blood_thread_leave();
    int rc_local = (int) g_err;
    if (trap != 0 || (dispatch_rc != 0 && dispatch_rc != 200)) rc_local = 7;
    else if (rc_local == 0 && (g_y_written != (int64_t) nelem || dispatch_rc == 200)) rc_local = 5;
    clear_request();
    return rc_local;
}