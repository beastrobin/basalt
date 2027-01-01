// m202gelu_abi.c - M202GELU: the C ABI + thread_local slots for the pure-Blood GELU (the M152 encoder's ffn
// activation), reusing the M195 thread-safe Blood ABI pattern (NOT a C mirror): the thread_local
// request slots + the m89-style mutable [f32] params (the whole tensor in one call, no per-row round
// trips). The encoder's ffn gelu site (ln-after-attn up-projection, per layer) calls
// m202_gelu(x, b, y, rows, C) with the WHOLE ffn tensor at once - it computes gelu(x + b) (the
// b broadcast per column, the stock gelu_exact(row[c] + L.bup[c])) and writes y.
//
// The slots are thread_local (every thread/encode has its own request - no cross-thread state, no
// global lock-free slot) and are CLEARED after the dispatch (no stale x/b/y pointers linger once
// m202_gelu returns). rows/C are checked positive + bounded BEFORE the u64 cast, rows*C overflow-
// checked; x/b/y null-checked; m202_gelu returns an explicit error code (0 ok) and checks
// g_y_written == rows*C after the dispatch (no silent partial copy).
//
// gelu_exact(v) = 0.5*v*(1 + tanh(0.79788456080286535587989211986876*v*(1 + 0.044715*v*v))) - the
// stock tanh approximation (src/vision/encoder_cpu.cpp:30-32). The Blood side computes it with
// std.f32.tanh; the ~1-2 ULP difference from the stock tanhf is measured, not assumed.
#include <stdint.h>

#define M202GELU_MAX_ROWS  1048576ULL     // 2^20 rows (tokens)
#define M202GELU_MAX_C     1048576ULL     // 2^20 cols (the ffn width)
#define M202GELU_MAX_ELEMS 1073741824ULL  // 2^30 elements (the rows*C product bound)

// the request slots (thread_local: per thread/encode - no cross-thread state)
static __thread const float* g_x = 0;
static __thread const float* g_b = 0;
static __thread float* g_y = 0;
static __thread uint64_t g_rows = 0;
static __thread uint64_t g_C = 0;
static __thread int g_err = 0;            // the last error code (0 ok)
static __thread uint64_t g_y_written = 0;  // how much of y the Blood side wrote

// clear this thread's slots (no stale pointers/shape linger after a call)
static void m202gelu_clear(void) {
    g_x = 0; g_b = 0; g_y = 0; g_rows = 0; g_C = 0; g_y_written = 0;
}

// the extern service: Blood passes its own buffer (ptr, len); C copies the whole tensor in one call.
uint64_t m202gelu_read_x(float* out, uint64_t outlen) {
    if (!g_x || !out) return 0;
    uint64_t need = g_rows * g_C;
    uint64_t c = outlen < need ? outlen : need;
    for (uint64_t i = 0; i < c; i++) out[i] = g_x[i];
    return c;
}
uint64_t m202gelu_read_b(float* out, uint64_t outlen) {
    if (!g_b || !out) return 0;
    uint64_t need = g_C;
    uint64_t c = outlen < need ? outlen : need;
    for (uint64_t i = 0; i < c; i++) out[i] = g_b[i];
    return c;
}
uint64_t m202gelu_write_y(const float* src, uint64_t srclen) {
    if (!g_y || !src) return 0;
    uint64_t need = g_rows * g_C;
    uint64_t c = srclen < need ? srclen : need;
    for (uint64_t i = 0; i < c; i++) g_y[i] = src[i];
    g_y_written = c;
    return c;
}
uint64_t m202gelu_rows(void) { return g_rows; }
uint64_t m202gelu_C(void) { return g_C; }
int m202gelu_last_error(void) { return g_err; }

// Stable C export declared by the generated Blood header.
extern uint8_t m202gelu_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);

// the C ABI callback the encoder calls (the whole ffn tensor at once, gelu(x + b)). Returns 0 ok,
// else a named error code (the C++ side fail-closes on non-zero, no silent stock fallback):
//   1 null x/b/y; 2 rows/C <= 0; 3 rows/C over the bound; 4 the rows*C product overflows;
//   5 the Blood side did not write the full y (partial copy).
// 7 runtime entry/dispatch failure or trap.
__declspec(dllexport)
int m202_gelu(const float* x, const float* b, float* y, int rows, int C) {
    g_err = 0;
    g_y_written = 0;
    if (!x || !b || !y) { g_err = 1; m202gelu_clear(); return g_err; }
    if (rows <= 0 || C <= 0) { g_err = 2; m202gelu_clear(); return g_err; }
    uint64_t ur = (uint64_t)rows;
    uint64_t uc = (uint64_t)C;
    if (ur > M202GELU_MAX_ROWS || uc > M202GELU_MAX_C) { g_err = 3; m202gelu_clear(); return g_err; }
    uint64_t need = ur * uc;
    if (need > M202GELU_MAX_ELEMS) { g_err = 4; m202gelu_clear(); return g_err; }
    // set this thread's slots, dispatch to the Blood entry (the same thread)
    g_x = x; g_b = b; g_y = y;
    g_rows = ur; g_C = uc;
    if (blood_thread_enter() != 0) {
        g_err = 7; m202gelu_clear(); return g_err;
    }
    const uint8_t rc = m202gelu_blood_dispatch();
    const int32_t trap = blood_last_trap_code();
    blood_thread_leave();
    if (rc != 0 || trap != 0) { g_err = 7; }
    // completeness: the Blood side must have written the FULL y (no silent partial copy)
    else if (g_y_written != need) { g_err = 5; }
    // clear the TLS slots (no stale pointers linger after the return)
    m202gelu_clear();
    return g_err;
}