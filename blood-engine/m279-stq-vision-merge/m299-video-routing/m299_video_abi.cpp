/* M299: the C ABI for the BLOOD-IFIED MUSE GLIMMER VIDEO ROUTING (the frame sampling + window order).
 * The Blood code (m299_video.blood, bbm299v) does the video routing logic:
 *   - window_order(gh, gw, window, order, windows): the spatial windowing (the gh x gw grid split into
 *     `window`-sized windows, each window's patch order y*gw+x + the per-window patch count),
 *   - sample_frames(total, src_fps, fps, max_frames, temporal): the temporal frame sampling (the
 *     torch.linspace-style frame indices, the first half from the start / the second half from the
 *     end).
 * The C++ keeps the order/windows/idx vectors + the raw pixel buffers + the resample (lanczos) + the
 * Rgb struct. The real consumers: the Muse Glimmer session_prompt.cpp (sample_frames) + the Muse
 * Glimmer encoder.cpp (window_order). CPU-only: no CUDA, no GPU.
 *
 * M299 thread-safety: the per-call state (the window_order gh/gw/window/order/windows + the
 * sample_frames total/src_fps/fps/max_frames/temporal/idx + the args/rc channel) is thread_local -
 * each thread's routing call owns its own state, so concurrent Muse Glimmer sessions never cross
 * frame indices / window orders. */
#include <stdint.h>
#include <string.h>
#include <vector>

/* the window_order state (thread_local) */
thread_local int64_t g_m299v_gh = 0, g_m299v_gw = 0, g_m299v_window = 0;
thread_local std::vector<int32_t> g_m299v_order;
thread_local std::vector<int>     g_m299v_windows;
/* the sample_frames state (thread_local) */
thread_local int64_t  g_m299v_total = 0, g_m299v_max_frames = 0, g_m299v_temporal = 0;
thread_local double   g_m299v_src_fps = 0, g_m299v_fps = 0;
thread_local std::vector<int64_t> g_m299v_idx;
/* the run-args channel + rc (thread_local) */
thread_local int64_t g_m299v_args[8] = {0, 0, 0, 0, 0, 0, 0, 0};
thread_local int64_t g_m299v_rc = 0;
thread_local bool g_m299v_active = false;

extern "C" {

#define M299V_EXPORT __declspec(dllexport)

/* ---- window_order ---- */
M299V_EXPORT void m299v_window_setup(int64_t gh, int64_t gw, int64_t window) {
    g_m299v_gh = gh; g_m299v_gw = gw; g_m299v_window = window;
    g_m299v_order.clear(); g_m299v_windows.clear();
}
M299V_EXPORT int64_t m299v_gh() { return g_m299v_gh; }
M299V_EXPORT int64_t m299v_gw() { return g_m299v_gw; }
M299V_EXPORT int64_t m299v_window() { return g_m299v_window; }
M299V_EXPORT void m299v_order_push(int64_t idx) { g_m299v_order.push_back((int32_t)idx); }
M299V_EXPORT void m299v_windows_push(int64_t count) { g_m299v_windows.push_back((int)count); }
M299V_EXPORT int64_t m299v_order_n() { return (int64_t)g_m299v_order.size(); }
M299V_EXPORT int64_t m299v_windows_n() { return (int64_t)g_m299v_windows.size(); }
/* copy the order + windows to the caller's buffers; returns the order count */
M299V_EXPORT int64_t m299v_window_order_out(int64_t order_ptr, int64_t order_cap, int64_t windows_ptr, int64_t windows_cap) {
    int64_t on = order_cap < (int64_t)g_m299v_order.size() ? order_cap : (int64_t)g_m299v_order.size();
    if (order_ptr && on > 0) memcpy((int32_t*)(uintptr_t)order_ptr, g_m299v_order.data(), (size_t)on * sizeof(int32_t));
    int64_t wn = windows_cap < (int64_t)g_m299v_windows.size() ? windows_cap : (int64_t)g_m299v_windows.size();
    if (windows_ptr && wn > 0) memcpy((int*)(uintptr_t)windows_ptr, g_m299v_windows.data(), (size_t)wn * sizeof(int));
    return (int64_t)g_m299v_order.size();
}

/* ---- sample_frames ---- */
M299V_EXPORT void m299v_sample_setup(int64_t total, double src_fps, double fps, int64_t max_frames, int64_t temporal) {
    g_m299v_total = total; g_m299v_src_fps = src_fps; g_m299v_fps = fps;
    g_m299v_max_frames = max_frames; g_m299v_temporal = temporal;
    g_m299v_idx.clear();
}
M299V_EXPORT int64_t m299v_total() { return g_m299v_total; }
M299V_EXPORT double m299v_src_fps() { return g_m299v_src_fps; }
M299V_EXPORT double m299v_fps() { return g_m299v_fps; }
M299V_EXPORT int64_t m299v_max_frames() { return g_m299v_max_frames; }
M299V_EXPORT int64_t m299v_temporal() { return g_m299v_temporal; }
M299V_EXPORT void m299v_idx_push(int64_t v) { g_m299v_idx.push_back(v); }
M299V_EXPORT int64_t m299v_idx_n() { return (int64_t)g_m299v_idx.size(); }
/* copy the idx to the caller's buffer; returns the idx count */
M299V_EXPORT int64_t m299v_sample_out(int64_t idx_ptr, int64_t idx_cap) {
    int64_t n = idx_cap < (int64_t)g_m299v_idx.size() ? idx_cap : (int64_t)g_m299v_idx.size();
    if (idx_ptr && n > 0) memcpy((int64_t*)(uintptr_t)idx_ptr, g_m299v_idx.data(), (size_t)n * sizeof(int64_t));
    return (int64_t)g_m299v_idx.size();
}

/* ---- the run-args channel + rc (thread_local) ---- */
M299V_EXPORT void m299v_set_args(int64_t cmd, int64_t a, int64_t b, int64_t c, int64_t d, int64_t e, int64_t f, int64_t g) {
    g_m299v_args[0] = cmd; g_m299v_args[1] = a; g_m299v_args[2] = b; g_m299v_args[3] = c;
    g_m299v_args[4] = d; g_m299v_args[5] = e; g_m299v_args[6] = f; g_m299v_args[7] = g;
}
M299V_EXPORT int64_t m299v_arg(int64_t i) { return g_m299v_active && i >= 0 && i < 8 ? g_m299v_args[i] : -1; }
M299V_EXPORT void m299v_set_rc(int64_t rc) { g_m299v_rc = rc; }
M299V_EXPORT int64_t m299v_rc() { return g_m299v_rc; }

/* Stable Blood owner entry. */
extern uint8_t m299v_blood_dispatch(void);
extern int32_t blood_thread_enter(void);
extern void blood_thread_leave(void);
extern int32_t blood_last_trap_code(void);

static bool m299v_run() {
    if(g_m299v_active || blood_thread_enter()!=0) {
        memset(g_m299v_args,0,sizeof(g_m299v_args)); return false;
    }
    g_m299v_active=true;
    g_m299v_rc=-1;
    const uint8_t rc=m299v_blood_dispatch();
    const int32_t trap=blood_last_trap_code();
    g_m299v_active=false;
    blood_thread_leave();
    memset(g_m299v_args,0,sizeof(g_m299v_args));
    return rc==0 && trap==0 && g_m299v_rc==0;
}

/* ---- the entries (the C++ wrappers the Muse Glimmer callers use) ---- */
/* window_order: sets up the state, runs the Blood entry (the command dispatch), copies the order +
 * windows out. Returns the order count; the windows count via m299v_windows_n(). */
M299V_EXPORT int64_t m299v_window_order_c(int64_t gh, int64_t gw, int64_t window,
                                          int64_t order_ptr, int64_t order_cap,
                                          int64_t windows_ptr, int64_t windows_cap) {
    if(g_m299v_active) return -1;
    m299v_window_setup(gh, gw, window);
    m299v_set_args(0, gh, gw, window, order_ptr, order_cap, windows_ptr, windows_cap);
    if(!m299v_run()) { g_m299v_order.clear(); g_m299v_windows.clear(); return -1; }
    return m299v_window_order_out(order_ptr, order_cap, windows_ptr, windows_cap);
}
/* sample_frames: sets up the state, runs the Blood entry, copies the idx out. Returns the idx count. */
M299V_EXPORT int64_t m299v_sample_frames_c(int64_t total, double src_fps, double fps, int64_t max_frames,
                                           int64_t temporal, int64_t idx_ptr, int64_t idx_cap) {
    if(g_m299v_active) return -1;
    m299v_sample_setup(total, src_fps, fps, max_frames, temporal);
    m299v_set_args(1, total, 0, 0, max_frames, temporal, 0, 0);
    if(!m299v_run()) { g_m299v_idx.clear(); return -1; }
    return m299v_sample_out(idx_ptr, idx_cap);
}

}  // extern "C"