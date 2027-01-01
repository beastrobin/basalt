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

/* Header information and exact output extent are validated before pixel allocation.
 * The checked variant additionally confirms the geometry obtained by Blood. */
static int64_t decode_checked(const uint8_t* data,int64_t n,uint8_t* out,int64_t out_len,int64_t cap,
                               int64_t expected_w,int64_t expected_h,uint64_t* got,int64_t got_len){
    if(!data||n<1||n>8388608||!out||out_len<0||cap<0||cap>out_len||!got||got_len<1)return -1;
    got[0]=0;
    int w=0,h=0,c=0;
    if(!stbi_info_from_memory(data,(int)n,&w,&h,&c))return -4;
    if(w<=0||h<=0||w>1048576||h>1048576||(uint64_t)w*(uint64_t)h>1048576)return -5;
    if((expected_w>0&&w!=expected_w)||(expected_h>0&&h!=expected_h))return -5;
    const size_t need=(size_t)w*(size_t)h*3;
    if((uint64_t)need>(uint64_t)cap||((expected_w>0||expected_h>0)&&(uint64_t)need!=(uint64_t)cap))return -5;
    int dw=0,dh=0,dc=0;
    unsigned char* px=stbi_load_from_memory(data,(int)n,&dw,&dh,&dc,3);
    if(!px)return -4;
    if(dw!=w||dh!=h){stbi_image_free(px);return -5;}
    memcpy(out,px,need);stbi_image_free(px);got[0]=(uint64_t)need;return (int64_t)need;
}
int64_t bb_m169_decode(const uint8_t* data,int64_t n,uint8_t* out,int64_t out_len,int64_t cap,
                      uint64_t* got,int64_t got_len){
    return decode_checked(data,n,out,out_len,cap,0,0,got,got_len);
}
int64_t bb_m169_decode_checked(const uint8_t* data,int64_t n,uint8_t* out,int64_t out_len,int64_t cap,
                              int64_t expected_w,int64_t expected_h,uint64_t* got,int64_t got_len){
    if(expected_w<=0||expected_h<=0)return -1;
    return decode_checked(data,n,out,out_len,cap,expected_w,expected_h,got,got_len);
}
