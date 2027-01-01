/* M227: the C ABI the stock C++ encoder calls for the TENSOR LAYOUT (寮犻噺甯冨眬) - the attend_all qkv
 * [n][3E] -> k [H][n][D] + v [H][D][n] (transposed) split + transpose (the layout transformation that
 * prepares kh/vt for the attention gemm), src/vision/encoder_cpu.cpp:110-117. NOT a re-wrapped add -
 * it is the tensor layout orchestration (the split + the per-head reshape + the v transpose). M227
 * moves this to Blood. The q*k^T + *v gemm stay stock (the original library).
 *
 * The M195 thread-safe pattern: a `static __thread` request slot set by m227_layout right before the
 * dispatch and cleared after; the C entry validates n/E/H/D + the bound + the null pointers (explicit
 * error codes), m227lay_dispatch runs the Blood entry, and the host checks that Blood wrote the full
 * kh + vt.
 *
 * Error codes (returned by m227_layout): 0 ok; 1 a null pointer; 2 n/E/H/D <= 0; 3 over the bound;
 * 4 n*3E overflows; 7 runtime failure; 5 Blood did not write the full kh or vt.
 */
#include <stdint.h>
#include <stddef.h>

#define M227LAY_MAX_ELEMS 1073741824ULL   /* 1 Gi elements */

static __thread const float* g_qkv = NULL;
static __thread float* g_kh = NULL;
static __thread float* g_vt = NULL;
static __thread int64_t g_n = 0;
static __thread int64_t g_E = 0;
static __thread int64_t g_H = 0;
static __thread int64_t g_D = 0;
static __thread int64_t g_err = 0;
static __thread int64_t g_kh_written = 0;
static __thread int64_t g_vt_written = 0;

uint64_t m227_read_qkv(float* out, uint64_t outlen) {
    if (!g_qkv || outlen == 0) return 0;
    uint64_t n = (uint64_t) g_n * 3u * (uint64_t) g_E;
    if (n > outlen) n = outlen;
    for (uint64_t i = 0; i < n; ++i) out[i] = g_qkv[i];
    return n;
}
uint64_t m227_write_kh(const float* src, uint64_t srclen) {
    if (!g_kh || !src || srclen == 0) return 0;
    uint64_t n = (uint64_t) g_H * (uint64_t) g_n * (uint64_t) g_D;
    if (n > srclen) n = srclen;
    for (uint64_t i = 0; i < n; ++i) g_kh[i] = src[i];
    g_kh_written = (int64_t) n;
    return n;
}
uint64_t m227_write_vt(const float* src, uint64_t srclen) {
    if (!g_vt || !src || srclen == 0) return 0;
    uint64_t n = (uint64_t) g_H * (uint64_t) g_D * (uint64_t) g_n;
    if (n > srclen) n = srclen;
    for (uint64_t i = 0; i < n; ++i) g_vt[i] = src[i];
    g_vt_written = (int64_t) n;
    return n;
}
uint64_t m227_n() { return (uint64_t) g_n; }
uint64_t m227_E() { return (uint64_t) g_E; }
uint64_t m227_H() { return (uint64_t) g_H; }
uint64_t m227_D() { return (uint64_t) g_D; }

/* Blood 0.0.30 generated header: stable dispatcher and foreign-thread lifecycle. */
extern uint8_t m227lay_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);
static void clear_request(void) {
    g_qkv = NULL; g_kh = NULL; g_vt = NULL;
    g_n = 0; g_E = 0; g_H = 0; g_D = 0; g_kh_written = 0; g_vt_written = 0;
}

__declspec(dllexport)
int m227_layout(const float* qkv, float* kh, float* vt, int n, int E, int H, int D) {
    if (n <= 0 || E <= 0 || H <= 0 || D <= 0) return 2;
    if (!qkv || !kh || !vt) return 1;
    if ((uint64_t) H * (uint64_t) D > (uint64_t) E) return 3;
    uint64_t nelem = (uint64_t) n * 3u * (uint64_t) E;
    if (nelem > M227LAY_MAX_ELEMS) return 3;
    g_qkv = qkv; g_kh = kh; g_vt = vt;
    g_n = n; g_E = E; g_H = H; g_D = D;
    g_err = 0;
    g_kh_written = 0;
    g_vt_written = 0;
    if (blood_thread_enter() != 0) { clear_request(); return 7; }
    const uint8_t dispatch_rc = m227lay_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    blood_thread_leave();
    int rc_local = (int) g_err;
    uint64_t kh_need = (uint64_t) H * (uint64_t) n * (uint64_t) D;
    uint64_t vt_need = (uint64_t) H * (uint64_t) D * (uint64_t) n;
    if (trap != 0 || (dispatch_rc != 0 && dispatch_rc != 200)) rc_local = 7;
    else if (rc_local == 0 && ((g_kh_written != (int64_t) kh_need || g_vt_written != (int64_t) vt_need) || dispatch_rc == 200)) rc_local = 5;
    clear_request();
    return rc_local;
}