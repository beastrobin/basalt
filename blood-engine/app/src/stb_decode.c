// M169: the minimal stb decode FFI - the codec formats are not rewritten; this is the same
// stb_image.h the stock bridge uses (src/vision/stb_image.h), PNG + JPEG only, no stdio.
// bb_m169_decode: the stock decode_image form (RGB, 3 channels). The dimension guard runs in Blood
// (m169_png_dims/m169_jpeg_dims, the stock image_header form) before any pixel allocation.
// The Blood [u8]/[u64] params expand to (ptr, len) pairs - the C signature carries both (the
// M6t form: a missing len shifts every following argument).
#define _CRT_SECURE_NO_WARNINGS
#include <stdint.h>
#include <string.h>

#include <stdio.h>
#include <stdlib.h>

// Preserve stb's normal assert/NDEBUG behavior without embedding the
// developer's absolute source path in the binary's wide assert literal.
#ifndef STBI_ASSERT
#ifndef NDEBUG
static void bb_stbi_assert_failure(const char* expr, int line) {
    fprintf(stderr, "stb_image.h:%d: assertion failed: %s\n", line, expr);
    abort();
}
#define STBI_ASSERT(x) ((x) ? (void)0 : bb_stbi_assert_failure(#x, __LINE__))
#else
#define STBI_ASSERT(x) ((void)0)
#endif
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#include "stb_image.h"

int64_t bb_m169_decode(const uint8_t* data, int64_t n, uint8_t* out, int64_t out_len, int64_t cap,
                       uint64_t* got, int64_t got_len) {
    (void) out_len;
    if (!data || n < 1 || !out || !got || got_len < 1) return -1;
    int w = 0, h = 0, c = 0;
    unsigned char* px = stbi_load_from_memory(data, (int)(n > 0x7fffffff ? 0x7fffffff : n), &w, &h, &c, 3);
    if (!px) return -4;
    size_t need = (size_t)w * (size_t)h * 3;
    if ((int64_t)need > cap) { stbi_image_free(px); return -5; }
    memcpy(out, px, need);
    stbi_image_free(px);
    got[0] = (uint64_t)need;
    return (int64_t)need;
}