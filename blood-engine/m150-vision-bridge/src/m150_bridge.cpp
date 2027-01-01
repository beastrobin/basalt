// m150_bridge.cpp - the M150 vision-bridge candidate: a real C++ single TU over the STOCK Basalt
// vision preprocessing (src/vision/, read-only use, no mainline modification). The receive contract
// bb88 would adopt for images:
//
//   compressed bytes in (PNG/JPEG/BMP/GIF-first-frame via the stock decode_image, stb under the
//   hood, 64 MP header guard before any allocation) -> per-image slot holding BOTH the compressed
//   payload and the decoded RGB; the alignment record interleaves image slots with token runs in
//   submission order (the stock --image-at / image_pad_id contract: a picture's block goes before
//   token N, the pad token stands for the picture's rows - merged_tokens from the stock fit_size);
//   and the REAL CPU preprocessing runs per image: fit_size canvas -> to_canvas (bicubic) ->
//   normalize_planar ((v-127.5)/127.5) -> patchify (16x16 patches, 2x2 merge order) -> the
//   [n_patches][768] float rows the stock CpuEncoder::encode consumes.
//
// The encoder step (mmproj weights -> embeddings) is the documented next slot: CpuEncoder::init
// needs the Mmproj from the pack's vision/mmproj section; see README.md for the exact call.
// This TU is CPU-only: no CUDA, no GPU, no model service.
#include "stb_image.h"  // declarations only; STB_IMAGE_IMPLEMENTATION lives in the stock preprocess.cpp

#include "basalt/vision/preprocess.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct M150Slot {
    int fmt = 0;                 // 1 png, 2 jpeg, 3 other (stb-sniffed)
    int w = 0, h = 0;
    std::vector<uint8_t> comp;   // the compressed payload as submitted
    std::vector<uint8_t> rgb;    // the decoded RGB (w*h*3)
};

struct M150Handle {
    int64_t max_images = 0;
    int64_t max_image_bytes = 0;
    std::vector<M150Slot> slots;
    std::vector<int64_t> seq;    // alignment: >= 0 = a token run of that length; < 0 = -(slot+1)
};

std::vector<M150Handle>* g_handles = nullptr;

int64_t m150_handle_get(int64_t h) {
    if (!g_handles) return -1;
    if (h < 1 || (size_t)h > g_handles->size()) return -1;
    return h;
}

int sniff_fmt(const uint8_t* d, int64_t n) {
    if (n >= 8 && d[0] == 0x89 && d[1] == 'P' && d[2] == 'N' && d[3] == 'G') return 1;
    if (n >= 2 && d[0] == 0xFF && d[1] == 0xD8) return 2;
    return 3;
}

}  // namespace

extern "C" {

#define M150_EXPORT __declspec(dllexport)

M150_EXPORT int m150_abi_info(char* out, int64_t cap) {
    const char* s = "m150-vision-bridge 0.1.0 (stock decode_image/fit_size/to_canvas/normalize_planar/patchify; "
                    "bb88 image slot = the documented gap; encoder = the documented next slot)";
    int64_t len = (int64_t)strlen(s);
    int64_t n = len < cap ? len : (cap > 0 ? cap : 0);
    if (n > 0 && out) memcpy(out, s, (size_t)n);
    return (int)n;
}

M150_EXPORT int64_t m150_open(int64_t max_images, int64_t max_image_bytes) {
    if (max_images < 1 || max_images > 64 || max_image_bytes < 1024) return 0;
    if (!g_handles) g_handles = new std::vector<M150Handle>();
    g_handles->push_back(M150Handle{max_images, max_image_bytes, {}, {}});
    return (int64_t)g_handles->size();
}

M150_EXPORT int m150_close(int64_t h) {
    if (m150_handle_get(h) < 0) return 1;
    (*g_handles)[(size_t)h - 1] = M150Handle{};
    return 0;
}

M150_EXPORT int m150_image_count(int64_t h, uint64_t* n, uint64_t nlen) {
    if (m150_handle_get(h) < 0 || !n) return 1;  // nlen is capacity
    n[0] = (uint64_t)(*g_handles)[(size_t)h - 1].slots.size();
    return 0;
}

// Compressed bytes in -> a slot. The stock header guard (64 MP) runs before any pixel allocation;
// the stock decode_image (stb) does the real decode; both the compressed payload and the RGB are kept.
M150_EXPORT int m150_submit_image(int64_t h, const uint8_t* data, int64_t n, uint64_t* slot, uint64_t slotlen) {
    if (m150_handle_get(h) < 0 || !data || n < 1 || !slot) return 1;  // slotlen is capacity
    auto& hd = (*g_handles)[(size_t)h - 1];
    if ((int64_t)hd.slots.size() >= hd.max_images) return 2;
    if (n > hd.max_image_bytes) return 3;
    basalt::vision::Size sz{};
    std::string err;
    if (!basalt::vision::image_dimensions(data, (size_t)n, sz, err)) return 4;  // header guard / bad image
    basalt::vision::Image img{};
    if (!basalt::vision::decode_image(data, (size_t)n, img, err)) return 5;     // the real stb decode
    M150Slot s;
    s.fmt = sniff_fmt(data, n);
    s.w = img.w;
    s.h = img.h;
    s.comp.assign(data, data + n);
    s.rgb = std::move(img.rgb);
    hd.slots.push_back(std::move(s));
    hd.seq.push_back(-((int64_t)hd.slots.size()));  // -(slot+1): the image sits at this point in the stream
    slot[0] = (uint64_t)hd.slots.size() - 1;
    return 0;
}

M150_EXPORT int m150_image_meta(int64_t h, int64_t slot, uint64_t* out5, uint64_t len5) {
    if (m150_handle_get(h) < 0 || slot < 0 || !out5) return 1;  // len5 is capacity
    auto& hd = (*g_handles)[(size_t)h - 1];
    if ((size_t)slot >= hd.slots.size()) return 2;
    const auto& s = hd.slots[(size_t)slot];
    out5[0] = (uint64_t)s.fmt;
    out5[1] = (uint64_t)s.w;
    out5[2] = (uint64_t)s.h;
    out5[3] = (uint64_t)s.comp.size();
    out5[4] = (uint64_t)s.rgb.size();
    return 0;
}

// Byte-fidelity readback: the compressed payload, partial with an exact `got` (no leak past cap).
M150_EXPORT int m150_image_comp_bytes(int64_t h, int64_t slot, uint8_t* out, uint64_t out_len, int64_t cap,
                          uint64_t* got, uint64_t gotlen) {
    if (m150_handle_get(h) < 0 || slot < 0 || !got) return 1;  // gotlen is capacity
    auto& hd = (*g_handles)[(size_t)h - 1];
    if ((size_t)slot >= hd.slots.size()) return 2;
    const auto& s = hd.slots[(size_t)slot];
    int64_t lim = cap < (int64_t)out_len ? cap : (int64_t)out_len;
    int64_t n = lim < (int64_t)s.comp.size() ? lim : (int64_t)s.comp.size();
    if (n > 0 && out) memcpy(out, s.comp.data(), (size_t)n);
    got[0] = (uint64_t)n;
    return 0;
}

M150_EXPORT int m150_image_rgb(int64_t h, int64_t slot, uint8_t* out, uint64_t out_len, int64_t cap,
                   uint64_t* got, uint64_t gotlen) {
    if (m150_handle_get(h) < 0 || slot < 0 || !got) return 1;  // gotlen is capacity
    auto& hd = (*g_handles)[(size_t)h - 1];
    if ((size_t)slot >= hd.slots.size()) return 2;
    const auto& s = hd.slots[(size_t)slot];
    int64_t lim = cap < (int64_t)out_len ? cap : (int64_t)out_len;
    int64_t n = lim < (int64_t)s.rgb.size() ? lim : (int64_t)s.rgb.size();
    if (n > 0 && out) memcpy(out, s.rgb.data(), (size_t)n);
    got[0] = (uint64_t)n;
    return 0;
}

// The stock geometry: fit_size canvas (a multiple of 32 within [min_tokens, max_tokens] merged
// tokens), the merged-token count (the rows the image_pad placeholder stands for) and the patch count.
M150_EXPORT int m150_geometry(int64_t h, int64_t slot, uint64_t* out4, uint64_t len4) {
    if (m150_handle_get(h) < 0 || slot < 0 || !out4) return 1;  // len4 is capacity
    auto& hd = (*g_handles)[(size_t)h - 1];
    if ((size_t)slot >= hd.slots.size()) return 2;
    const auto& s = hd.slots[(size_t)slot];
    basalt::vision::Geometry g;  // patch 16, merge 2, min 64, max 4096 - the stock defaults
    basalt::vision::Size canvas = basalt::vision::fit_size(s.w, s.h, g);
    out4[0] = (uint64_t)canvas.w;
    out4[1] = (uint64_t)canvas.h;
    out4[2] = (uint64_t)((canvas.w / (g.patch * g.merge)) * (canvas.h / (g.patch * g.merge)));
    out4[3] = (uint64_t)((canvas.w / g.patch) * (canvas.h / g.patch));
    return 0;
}

// The REAL CPU preprocessing: to_canvas (bicubic) -> normalize_planar -> patchify (merge order).
// out = the [n_patches][768] float rows CpuEncoder::encode consumes; partial with an exact `got`
// (in floats).
M150_EXPORT int m150_preprocess(int64_t h, int64_t slot, float* out, uint64_t out_len, int64_t cap_f,
                    uint64_t* got, uint64_t gotlen) {
    if (m150_handle_get(h) < 0 || slot < 0 || !got) return 1;  // gotlen is capacity
    auto& hd = (*g_handles)[(size_t)h - 1];
    if ((size_t)slot >= hd.slots.size()) return 2;
    const auto& s = hd.slots[(size_t)slot];
    basalt::vision::Geometry g;
    basalt::vision::Size canvas = basalt::vision::fit_size(s.w, s.h, g);
    basalt::vision::Image cv = basalt::vision::to_canvas(basalt::vision::Image{s.w, s.h, s.rgb}, canvas);
    std::vector<float> planar;
    basalt::vision::normalize_planar(cv, planar);
    std::vector<float> patches;
    basalt::vision::patchify(planar, canvas, g, patches);
    int64_t total = (int64_t)patches.size();
    int64_t lim = cap_f < (int64_t)out_len ? cap_f : (int64_t)out_len;
    int64_t n = lim < total ? lim : total;
    if (n > 0 && out) memcpy(out, patches.data(), (size_t)n * sizeof(float));
    got[0] = (uint64_t)n;
    return 0;
}

// The alignment record: token runs (>= 0 = run length) and image slots (-(slot+1)) in submission
// order - the stock --image-at contract, recorded instead of assumed.
M150_EXPORT int m150_submit_tokens(int64_t h, const int32_t* toks, int64_t n) {
    if (m150_handle_get(h) < 0) return 1;
    auto& hd = (*g_handles)[(size_t)h - 1];
    hd.seq.push_back(n);
    (void)toks;  // the record keeps the run length; the token values ride the existing token path
    return 0;
}

M150_EXPORT int m150_align(int64_t h, int64_t* seq, uint64_t seq_len, int64_t cap, uint64_t* got, uint64_t gotlen) {
    if (m150_handle_get(h) < 0 || !got) return 1;  // gotlen is capacity
    auto& hd = (*g_handles)[(size_t)h - 1];
    int64_t lim = cap < (int64_t)seq_len ? cap : (int64_t)seq_len;
    int64_t n = lim < (int64_t)hd.seq.size() ? lim : (int64_t)hd.seq.size();
    if (n > 0 && seq) memcpy(seq, hd.seq.data(), (size_t)n * sizeof(int64_t));
    got[0] = (uint64_t)n;
    return 0;
}

}  // extern "C"