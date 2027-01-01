/* M294/M299: the C ABI for the BLOOD-IFIED M150 VISION-BRIDGE ROUTING (the vision input routing host).
 * Blood-friendly: the C++ holds the underlying image library (the stb decode: image_dimensions
 * header guard + decode_image) + the stock preprocessing (fit_size / to_canvas bicubic /
 * normalize_planar / patchify) + the slot/alignment storage (the vectors). The Blood code
 * (m294_m150.blood, bbm294m) does the ROUTING ORCHESTRATION (the slot management, the alignment
 * record, the format sniff, the geometry, the preprocess chain orchestration) purely with these
 * accessors. The m161_vision_encode stock route calls this Blood routing instead of the C++ m150
 * bridge. CPU-only: no CUDA, no GPU.
 *
 * M299 THREAD-SAFETY (the four-slot tb lane fires m161_vision_encode -> m294_m150_run_c from
 * multiple sessions concurrently):
 *  - the PER-CALL scratch + intermediate state (dec_rgb / src_rgb / canvas_rgb / planar / patches /
 *    last_w / last_h / canvas_w / canvas_h / args / run_rc) is thread_local: each thread's submit ->
 *    geometry -> preprocess chain owns its own buffers + its own header/canvas results + its own
 *    args/rc channel, so concurrent slots never cross images (no last_w from slot A leaking into
 *    slot B's geometry) and never overrun a shared buffer.
 *  - the HANDLE / SLOT / SEQ vector storage (g_m294_handles + each handle's slots/seq) is guarded by
 *    a global mutex g_m294_mtx: the concurrent submit's push_back can reallocate the slot vector
 *    while another thread reads slot[w/h/rgb], so every slot/seq/handle access takes the lock. The
 *    long bicubic resize runs OUTSIDE the lock on a thread-local copy of the slot's rgb (taken
 *    under the lock), so the lock is held only for the short vector copies. */
#include <stdint.h>
#include <string.h>
#include <vector>
#include <string>
#include <mutex>
#include "basalt/vision/preprocess.hpp"

struct M294Slot {
    int fmt = 0;                 // 1 png, 2 jpeg, 3 other (sniffed)
    int w = 0, h = 0;
    std::vector<uint8_t> comp;   // the compressed payload as submitted
    std::vector<uint8_t> rgb;    // the decoded RGB (w*h*3)
};
struct M294Handle {
    int64_t max_images = 0;
    int64_t max_image_bytes = 0;
    std::vector<M294Slot> slots;
    std::vector<int64_t> seq;    // alignment: >= 0 = a token run of that length; < 0 = -(slot+1)
};
static std::vector<M294Handle>* g_m294_handles = nullptr;
static std::mutex g_m294_mtx;    // guards g_m294_handles + each handle's slots/seq

/* the PER-CALL scratch + intermediate state: thread_local (M299). Each thread's routing chain owns
 * its own buffers + header/canvas results + args/rc channel. */
thread_local std::vector<uint8_t> g_m294_dec_rgb;     // the decoded RGB of the last decode
thread_local std::vector<uint8_t> g_m294_src_rgb;     // the to_canvas source (a copy of the slot rgb)
thread_local std::vector<uint8_t> g_m294_canvas_rgb;  // the to_canvas output (cw*ch*3)
thread_local std::vector<float>   g_m294_planar;      // the normalize_planar output (cw*ch*3 floats)
thread_local std::vector<float>   g_m294_patches;     // the patchify output (n_patches * 3 * patch * patch)
thread_local uint64_t g_m294_last_w = 0, g_m294_last_h = 0;     // the image_dimensions header result
thread_local uint64_t g_m294_canvas_w = 0, g_m294_canvas_h = 0; // the fit_size canvas result
thread_local int64_t  g_m294_args[6] = {0, 0, 0, 0, 0, 0};      // the run-args channel
thread_local int64_t  g_m294_run_rc = 0;                         // the run result

extern "C" {

#define M294_EXPORT __declspec(dllexport)

/* the handle management (the slot storage; the handle vector is mutex-guarded) */
M294_EXPORT int64_t m294_open(int64_t max_images, int64_t max_image_bytes) {
    if (max_images < 1 || max_images > 64 || max_image_bytes < 1024) return 0;
    std::lock_guard<std::mutex> lk(g_m294_mtx);
    if (!g_m294_handles) g_m294_handles = new std::vector<M294Handle>();
    g_m294_handles->push_back(M294Handle{max_images, max_image_bytes, {}, {}});
    return (int64_t)g_m294_handles->size();
}
M294_EXPORT int m294_close(int64_t h) {
    std::lock_guard<std::mutex> lk(g_m294_mtx);
    if (!g_m294_handles || h < 1 || (size_t)h > g_m294_handles->size()) return 1;
    (*g_m294_handles)[(size_t)h - 1] = M294Handle{};
    return 0;
}
M294_EXPORT int64_t m294_image_count(int64_t h) {
    std::lock_guard<std::mutex> lk(g_m294_mtx);
    if (!g_m294_handles || h < 1 || (size_t)h > g_m294_handles->size()) return -1;
    return (int64_t)(*g_m294_handles)[(size_t)h - 1].slots.size();
}
M294_EXPORT int64_t m294_max_images(int64_t h) {
    std::lock_guard<std::mutex> lk(g_m294_mtx);
    if (!g_m294_handles || h < 1 || (size_t)h > g_m294_handles->size()) return -1;
    return (*g_m294_handles)[(size_t)h - 1].max_images;
}
M294_EXPORT int64_t m294_max_image_bytes(int64_t h) {
    std::lock_guard<std::mutex> lk(g_m294_mtx);
    if (!g_m294_handles || h < 1 || (size_t)h > g_m294_handles->size()) return -1;
    return (*g_m294_handles)[(size_t)h - 1].max_image_bytes;
}

/* the stb decode + the header guard (the underlying image library, stays C++). The w/h land in the
 * thread-local g_m294_last_w/g_m294_last_h; the decoded RGB lands in the thread-local g_m294_dec_rgb. */
M294_EXPORT int m294_image_dimensions(const uint8_t* data, int64_t n) {
    if (!data || n < 1) return 1;
    basalt::vision::Size sz{};
    std::string err;
    if (!basalt::vision::image_dimensions(data, (size_t)n, sz, err)) return 4;
    g_m294_last_w = (uint64_t)sz.w;
    g_m294_last_h = (uint64_t)sz.h;
    return 0;
}
M294_EXPORT uint64_t m294_last_w() { return g_m294_last_w; }
M294_EXPORT uint64_t m294_last_h() { return g_m294_last_h; }
M294_EXPORT int64_t m294_decode_image(const uint8_t* data, int64_t n) {
    if (!data || n < 1) return -1;
    basalt::vision::Image img{};
    std::string err;
    if (!basalt::vision::decode_image(data, (size_t)n, img, err)) return -2;
    g_m294_dec_rgb.assign(img.rgb.begin(), img.rgb.end());
    return (int64_t)g_m294_dec_rgb.size();  // = w*h*3
}
M294_EXPORT uint64_t m294_dec_rgb_ptr() { return (uint64_t)g_m294_dec_rgb.data(); }

/* the slot storage (the Blood routing orchestrates, the C++ holds the vectors; mutex-guarded) */
M294_EXPORT int m294_slot_push(int64_t h, int64_t fmt, int64_t w, int64_t hh,
                               const uint8_t* comp, int64_t comp_n) {
    std::lock_guard<std::mutex> lk(g_m294_mtx);
    if (!g_m294_handles || h < 1 || (size_t)h > g_m294_handles->size()) return 1;
    auto& hd = (*g_m294_handles)[(size_t)h - 1];
    if ((int64_t)hd.slots.size() >= hd.max_images) return 2;
    M294Slot s;
    s.fmt = (int)fmt; s.w = (int)w; s.h = (int)hh;
    if (comp_n > 0 && comp) s.comp.assign(comp, comp + comp_n);
    s.rgb = g_m294_dec_rgb;  // the decoded RGB from this thread's last m294_decode_image
    hd.slots.push_back(std::move(s));
    return 0;
}
M294_EXPORT uint64_t m294_slot_field(int64_t h, int64_t slot, int64_t field) {
    std::lock_guard<std::mutex> lk(g_m294_mtx);
    if (!g_m294_handles || h < 1 || (size_t)h > g_m294_handles->size()) return 0;
    auto& hd = (*g_m294_handles)[(size_t)h - 1];
    if (slot < 0 || (size_t)slot >= hd.slots.size()) return 0;
    const auto& s = hd.slots[(size_t)slot];
    switch (field) {
        case 0: return (uint64_t)s.fmt;
        case 1: return (uint64_t)s.w;
        case 2: return (uint64_t)s.h;
        case 3: return (uint64_t)s.comp.size();
        case 4: return (uint64_t)s.rgb.size();
    }
    return 0;
}
M294_EXPORT int64_t m294_slot_rgb_ptr(int64_t h, int64_t slot) {
    std::lock_guard<std::mutex> lk(g_m294_mtx);
    if (!g_m294_handles || h < 1 || (size_t)h > g_m294_handles->size()) return 0;
    auto& hd = (*g_m294_handles)[(size_t)h - 1];
    if (slot < 0 || (size_t)slot >= hd.slots.size()) return 0;
    return (uint64_t)hd.slots[(size_t)slot].rgb.data();
}

/* the alignment record (the seq: token runs >= 0, image slots -(slot+1); mutex-guarded) */
M294_EXPORT void m294_seq_push_image(int64_t h, int64_t slot) {
    std::lock_guard<std::mutex> lk(g_m294_mtx);
    if (!g_m294_handles || h < 1 || (size_t)h > g_m294_handles->size()) return;
    (*g_m294_handles)[(size_t)h - 1].seq.push_back(-(slot + 1));
}
M294_EXPORT void m294_seq_push_tokens(int64_t h, int64_t n) {
    std::lock_guard<std::mutex> lk(g_m294_mtx);
    if (!g_m294_handles || h < 1 || (size_t)h > g_m294_handles->size()) return;
    (*g_m294_handles)[(size_t)h - 1].seq.push_back(n);
}
M294_EXPORT int64_t m294_seq_count(int64_t h) {
    std::lock_guard<std::mutex> lk(g_m294_mtx);
    if (!g_m294_handles || h < 1 || (size_t)h > g_m294_handles->size()) return -1;
    return (int64_t)(*g_m294_handles)[(size_t)h - 1].seq.size();
}
M294_EXPORT int64_t m294_seq_get(int64_t h, int64_t* out, int64_t cap) {
    std::lock_guard<std::mutex> lk(g_m294_mtx);
    if (!g_m294_handles || h < 1 || (size_t)h > g_m294_handles->size() || !out) return -1;
    auto& hd = (*g_m294_handles)[(size_t)h - 1];
    int64_t n = cap < (int64_t)hd.seq.size() ? cap : (int64_t)hd.seq.size();
    if (n > 0) memcpy(out, hd.seq.data(), (size_t)n * sizeof(int64_t));
    return n;
}

/* the stock preprocessing chain (the underlying image library, stays C++). The Blood code
 * orchestrates the chain; the intermediate results land in the thread-local scratch buffers. */
M294_EXPORT void m294_fit_size(int64_t w, int64_t h) {
    basalt::vision::Geometry g;  // patch 16, merge 2, min_tokens 64, max_tokens 4096 - stock defaults
    basalt::vision::Size canvas = basalt::vision::fit_size((int)w, (int)h, g);
    g_m294_canvas_w = (uint64_t)canvas.w;
    g_m294_canvas_h = (uint64_t)canvas.h;
}
M294_EXPORT uint64_t m294_canvas_w() { return g_m294_canvas_w; }
M294_EXPORT uint64_t m294_canvas_h() { return g_m294_canvas_h; }
/* to_canvas: the slot's decoded RGB -> the canvas RGB (bicubic), into the thread-local
 * g_m294_canvas_rgb. The slot's rgb + w/h are copied into thread-local scratch under the handle
 * mutex (the slot vector may reallocate from a concurrent submit), then the (long) bicubic resize
 * runs OUTSIDE the lock on the copy. */
M294_EXPORT int64_t m294_to_canvas(int64_t h, int64_t slot, int64_t cw, int64_t ch) {
    int sw = 0, sh = 0;
    {
        std::lock_guard<std::mutex> lk(g_m294_mtx);
        if (!g_m294_handles || h < 1 || (size_t)h > g_m294_handles->size()) return -1;
        auto& hd = (*g_m294_handles)[(size_t)h - 1];
        if (slot < 0 || (size_t)slot >= hd.slots.size()) return -1;
        const auto& s = hd.slots[(size_t)slot];
        g_m294_src_rgb = s.rgb;
        sw = s.w; sh = s.h;
    }
    basalt::vision::Image src{sw, sh, g_m294_src_rgb};
    basalt::vision::Size target{(int)cw, (int)ch};
    basalt::vision::Image cv = basalt::vision::to_canvas(std::move(src), target);
    g_m294_canvas_rgb.assign(cv.rgb.begin(), cv.rgb.end());
    return (int64_t)g_m294_canvas_rgb.size();  // = cw*ch*3
}
M294_EXPORT uint64_t m294_canvas_rgb_ptr() { return (uint64_t)g_m294_canvas_rgb.data(); }
/* normalize_planar: the canvas RGB (g_m294_canvas_rgb) -> the planar (cw*ch*3 floats) */
M294_EXPORT int64_t m294_normalize_planar(int64_t cw, int64_t ch) {
    basalt::vision::Image img{(int)cw, (int)ch, g_m294_canvas_rgb};
    basalt::vision::normalize_planar(img, g_m294_planar);
    return (int64_t)g_m294_planar.size();
}
M294_EXPORT uint64_t m294_planar_ptr() { return (uint64_t)g_m294_planar.data(); }
/* patchify: the planar -> the patches (n_patches * 3 * patch * patch), into the thread-local
 * g_m294_patches */
M294_EXPORT int64_t m294_patchify(int64_t cw, int64_t ch, int64_t patch, int64_t merge) {
    basalt::vision::Geometry g;
    g.patch = (int)patch; g.merge = (int)merge;
    basalt::vision::Size canvas{(int)cw, (int)ch};
    std::vector<float> planar_v = g_m294_planar;
    basalt::vision::patchify(planar_v, canvas, g, g_m294_patches);
    return (int64_t)g_m294_patches.size();
}
M294_EXPORT uint64_t m294_patches_ptr() { return (uint64_t)g_m294_patches.data(); }
M294_EXPORT int64_t m294_patch_count() { return (int64_t)g_m294_patches.size() / (3 * 16 * 16); }
/* copy the patches to the caller's buffer (the m161_vision_encode output) */
M294_EXPORT int64_t m294_copy_patches(float* out, int64_t cap) {
    if (!out) return -1;
    int64_t n = cap < (int64_t)g_m294_patches.size() ? cap : (int64_t)g_m294_patches.size();
    if (n > 0) memcpy(out, g_m294_patches.data(), (size_t)n * sizeof(float));
    return n;
}

/* the format sniff (PNG / JPEG / other) */
M294_EXPORT int64_t m294_sniff_fmt(const uint8_t* d, int64_t n) {
    if (n >= 8 && d[0] == 0x89 && d[1] == 'P' && d[2] == 'N' && d[3] == 'G') return 1;
    if (n >= 2 && d[0] == 0xFF && d[1] == 0xD8) return 2;
    return 3;
}

/* the out-param writers (the Blood routing writes the slot/meta/geo results to the caller's buffers) */
M294_EXPORT void m294_write_u64(uint64_t* ptr, int64_t index, uint64_t val) {
    if (ptr) ptr[index] = val;
}
M294_EXPORT uint64_t m294_read_u64(const uint64_t* ptr, int64_t index) {
    return ptr ? ptr[index] : 0;
}

/* the run-args channel (thread_local, M299): the Blood entry m294_m150_run_c passes cmd/h/slot/a/b/c
 * via these; the entry reads them with m294_arg(i) and writes the result with m294_set_run_rc. Each
 * thread owns its own channel, so concurrent m294_m150_run_c calls never cross args/rc. */
M294_EXPORT void m294_set_args(int64_t cmd, int64_t h, int64_t slot, int64_t a, int64_t b, int64_t c) {
    g_m294_args[0] = cmd; g_m294_args[1] = h; g_m294_args[2] = slot;
    g_m294_args[3] = a; g_m294_args[4] = b; g_m294_args[5] = c;
}
M294_EXPORT int64_t m294_arg(int64_t i) {
    return (i >= 0 && i < 6) ? g_m294_args[i] : 0;
}
M294_EXPORT void m294_set_run_rc(int64_t rc) { g_m294_run_rc = rc; }
M294_EXPORT int64_t m294_run_rc() { return g_m294_run_rc; }

/* the entry dispatch (the Blood entry symbol, aliased; ENTRY_HASH replaced by the build) */
void m294_m150_dispatch(void) __asm__("blood$bbm294m_bbm294m.main$ENTRY_HASH");

/* the C ABI wrapper the m161_vision_encode stock route calls: it passes cmd/h/slot/a/b/c via the
 * args channel, calls the Blood entry (the command dispatch), and returns the result. */
M294_EXPORT int64_t m294_m150_run_c(int64_t cmd, int64_t h, int64_t slot, int64_t a, int64_t b, int64_t c) {
    m294_set_args(cmd, h, slot, a, b, c);
    m294_m150_dispatch();
    return m294_run_rc();
}

}  // extern "C"