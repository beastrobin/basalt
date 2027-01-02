/* M303: the C ABI wrapper for the Blood app's VIDEO route. The frame sampling connects to the real
 * m299 sample_frames (m299_video.dll, bbm299v): m303_sample_frames calls the m299v_sample_frames_c
 * + keeps the selected frame indices in a thread_local static buffer (the Blood code reads them via
 * m303_idx_n / m303_idx_get, so no raw buffer-pointer plumbing crosses the ffi). The two-frame
 * grouping + the timestamps are Blood (m303_video.blood). The video ENCODE reuses the real m161
 * image pipeline (M161Pipeline.encode per selected frame). CPU-only: no CUDA decode, no stb/media
 * decoder rewrite. Compiled as C++ (the .cpp): the extern "C" wrapper gives the m303_* functions C
 * linkage (the Blood ffi + the linker find the unmangled symbols) + the m299v_* declarations C
 * linkage (the m299_video.lib import lib resolves them). */
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <cmath>
#include <locale.h>

extern "C" {

/* the m299 video routing C ABI (m299_video.dll, bbm299v) */
int64_t m299v_sample_frames_c(int64_t total, double src_fps, double fps, int64_t max_frames,
                              int64_t temporal, int64_t idx_ptr, int64_t idx_cap);
int64_t m299v_window_order_c(int64_t gh, int64_t gw, int64_t window, int64_t order_ptr,
                             int64_t order_cap, int64_t windows_ptr, int64_t windows_cap);
int64_t m299v_windows_n();

/* the thread_local idx buffer (the m299 sample_frames output; M299 thread-safety: concurrent video
 * routes never cross frame indices) */
thread_local int64_t g_m303_idx[512];
thread_local int64_t g_m303_idx_n = 0;

#define M303_EXPORT __declspec(dllexport)

/* the frame sampling: calls the real m299 sample_frames (m299v_sample_frames_c), keeps the selected
 * frame indices in the thread_local buffer. Returns the count (or a negative error). The fps are
 * passed as f64 bits (u64) to keep the ffi integer-clean. */
static int64_t sample_checked(int64_t total,uint64_t src_fps_bits,uint64_t fps_bits,
                              int64_t max_frames,int64_t temporal,bool strict){
    g_m303_idx_n=0;
    if(total<1||total>256||max_frames<1||max_frames>512||temporal<1||temporal>max_frames||
       (strict&&(total<2||max_frames<2||max_frames>64||temporal!=2)))return -1;
    double src_fps,fps;memcpy(&src_fps,&src_fps_bits,8);memcpy(&fps,&fps_bits,8);
    if(!std::isfinite(src_fps)||!std::isfinite(fps)||src_fps<0.001||src_fps>1000.0||fps<0.001||fps>1000.0)return -1;
    const int64_t n=m299v_sample_frames_c(total,src_fps,fps,max_frames,temporal,
                                         (int64_t)(uintptr_t)g_m303_idx,max_frames);
    if(n<1||n>total||n>max_frames||(strict&&(n<2||n%2)))return -1;
    for(int64_t i=0;i<n;++i)
        if(g_m303_idx[i]<0||g_m303_idx[i]>=total||(i&&g_m303_idx[i]<=g_m303_idx[i-1]))return -1;
    g_m303_idx_n=n;
    return n;
}
M303_EXPORT int64_t m303_sample_frames(int64_t total,uint64_t src_fps_bits,uint64_t fps_bits,
                                      int64_t max_frames,int64_t temporal){
    return sample_checked(total,src_fps_bits,fps_bits,max_frames,temporal,false);
}
M303_EXPORT int64_t m303_qwen4_sample_frames(int64_t total,uint64_t src_fps_bits,uint64_t fps_bits,
                                            int64_t max_frames,int64_t temporal){
    return sample_checked(total,src_fps_bits,fps_bits,max_frames,temporal,true);
}
M303_EXPORT int64_t m303_idx_n() { return g_m303_idx_n; }
M303_EXPORT int64_t m303_idx_get(int64_t i) { return (i >= 0 && i < g_m303_idx_n) ? g_m303_idx[i] : -1; }

/* the f64 bits helper (the Blood code converts the request's fps to f64 bits for m303_sample_frames) */
M303_EXPORT uint64_t m303_f64_bits(double v) { uint64_t b; memcpy(&b, &v, 8); return b; }
M303_EXPORT double m303_bits_f64(uint64_t b) { double v; memcpy(&v, &b, 8); return v; }

/* the "Time: X.Xs" label (the Muse Glimmer group_label form, %.1f), formatted by C snprintf into the
 * caller's buffer; returns the length (the Blood code reads it back as a str). */
M303_EXPORT int64_t m303_time_label_c(double t_secs, uint8_t* out, int64_t cap) {
    if(!out||cap<8||cap>64||!std::isfinite(t_secs)||t_secs<0.0)return -1;
    out[0]=0;
    const int n=snprintf((char*)out,(size_t)cap,"Time: %.1fs",t_secs);
    if(n<=0||n>=cap){out[0]=0;return -1;}
    return n;
}

M303_EXPORT int64_t m303_mp4_label(double secs,uint8_t* out,int64_t cap) {
    if(!out||cap<24||cap>64||!std::isfinite(secs)||secs<0||secs>30)return -1;
    // Decimal formatting in a private C locale; never mutate the process locale.
    _locale_t loc=_create_locale(LC_NUMERIC,"C");
    if(!loc)return -1;
    const int n=_snprintf_l((char*)out,(size_t)cap,"<%.1f seconds>",loc,secs);
    _free_locale(loc);
    return n>0&&n<cap?n:-1;
}
}  // extern "C"