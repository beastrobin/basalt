/* M161: the Blood-side shims over m161_pipeline.dll - the vision pipeline (the M152 chain:
 * the M150 decode/preprocess/geometry + the real CpuEncoder on the pack's own mmproj weights)
 * behind C exports. Loaded from the exe's directory, like bb88_bridge.dll. */
#include <windows.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include <stdio.h>

typedef int64_t (*fn_m161_open)(const char*, int);
typedef int (*fn_m161_encode)(int64_t, const uint8_t*, int64_t, uint8_t*, int64_t, int64_t*);
typedef int (*fn_m161_info)(int64_t, int*, int*);
typedef void (*fn_m161_close)(int64_t);
typedef int (*fn_m161_set_budget)(int64_t, int64_t, int64_t);
typedef int64_t (*fn_m161_align)(int64_t, int64_t*, int64_t);
typedef int64_t (*fn_m161_image_count)(int64_t);

static HMODULE g_m161_mod = NULL;
static fn_m161_open g_m161_open = NULL;
static fn_m161_encode g_m161_encode = NULL;
static fn_m161_info g_m161_info = NULL;
static fn_m161_close g_m161_close = NULL;
static fn_m161_set_budget g_m161_set_budget = NULL;
static fn_m161_align g_m161_align = NULL;
static fn_m161_image_count g_m161_image_count = NULL;

/* Every caller acquires this lock, including the fast path. A failed load
 * leaves all globals unpublished and retryable; a successful load is pinned
 * for the process so calls after releasing the lock hold valid functions. */
static SRWLOCK g_m161_load_lock = SRWLOCK_INIT;
static int m161_load_locked(void) {
    if (g_m161_mod) return 0;
    wchar_t file[MAX_PATH];
    DWORD len = GetModuleFileNameW(NULL, file, MAX_PATH);
    if (!len || len >= MAX_PATH) return -1;
    wchar_t* base = wcsrchr(file, L'\\');
    const wchar_t name[] = L"m161_pipeline.dll";
    const size_t name_bytes = sizeof(name);
    if (!base || (size_t)(base + 1 - file) + sizeof(name)/sizeof(wchar_t) > MAX_PATH) return -2;
    memcpy(base + 1, name, name_bytes);
    HMODULE mod = LoadLibraryExW(file, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                        LOAD_LIBRARY_SEARCH_USER_DIRS | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) return -3;
    fn_m161_open open = (fn_m161_open)GetProcAddress(mod, "m161_vision_open");
    fn_m161_encode encode = (fn_m161_encode)GetProcAddress(mod, "m161_vision_encode");
    fn_m161_info info = (fn_m161_info)GetProcAddress(mod, "m161_vision_info");
    fn_m161_close close = (fn_m161_close)GetProcAddress(mod, "m161_vision_close");
    fn_m161_set_budget set_budget = (fn_m161_set_budget)GetProcAddress(mod, "m161_vision_set_budget");
    fn_m161_align align = (fn_m161_align)GetProcAddress(mod, "m161_vision_align");
    fn_m161_image_count image_count = (fn_m161_image_count)GetProcAddress(mod, "m161_vision_image_count");
    if (!open || !encode || !info || !close || !set_budget || !align || !image_count) {
        FreeLibrary(mod); return -4;
    }
    g_m161_open = open;
    g_m161_encode = encode;
    g_m161_info = info;
    g_m161_close = close;
    g_m161_set_budget = set_budget;
    g_m161_align = align;
    g_m161_image_count = image_count;
    g_m161_mod = mod;
    return 0;
}

static int m161_load(void) {
    AcquireSRWLockExclusive(&g_m161_load_lock);
    const int rc = m161_load_locked();
    ReleaseSRWLockExclusive(&g_m161_load_lock);
    return rc;
}

int64_t bb_m161_open(const uint8_t* pack, uint64_t pack_len, uint64_t threads) {
    if (m161_load() != 0 || !pack || pack_len == 0 || pack_len >= 4096 || threads>INT_MAX || memchr(pack, 0, (size_t)pack_len)) return 0;
    char pack_buf[4096];
    memcpy(pack_buf, pack, (size_t)pack_len);
    pack_buf[pack_len] = 0;
    return g_m161_open(pack_buf, (int)threads);
}

/* Blood: encode(h, img: [u8], len, mut out: [u8], cap, mut got: [u64]) -> C receives
 * (h, img_ptr, img_len, len, out_ptr, out_cap, cap, got_ptr, got_len). */
int bb_m161_encode(int64_t h, const uint8_t* img, uint64_t img_len, uint64_t len, uint8_t* out, uint64_t out_cap, uint64_t cap, uint64_t* got, uint64_t got_len) {
    if (m161_load() != 0 || !img || len == 0 || len>img_len || len>INT64_MAX || !out || cap>out_cap || cap>INT64_MAX || !got || !got_len) return -1;
    *got=0;
    int64_t g = 0;
    int rc = g_m161_encode(h, img, (int64_t)len, out, (int64_t)cap, &g);
    if(g<0 || (uint64_t)g>cap)return -1;
    if(rc==0)*got = (uint64_t)g;
    return rc;
}

/* Blood: info(h, mut embd: [u64]) -> C (h, embd_ptr, embd_len). */
int bb_m161_info(int64_t h, uint64_t* embd, uint64_t embd_len) {
    if (m161_load() != 0 || !embd || !embd_len) return -1;
    *embd=0;
    int e = 0;
    int rc = g_m161_info(h, NULL, &e);
    if(e<0)return -1;
    if(rc==0)*embd = (uint64_t)e;
    return rc;
}

int bb_m161_close(int64_t h) {
    if (m161_load() != 0) return -1;
    g_m161_close(h);
    return 0;
}

/* M328: the per-request slot budget (the request's image/frame count). Blood:
 * set_budget(h, max_images, max_image_bytes). */
int bb_m161_set_budget(int64_t h, uint64_t max_images, uint64_t max_image_bytes) {
    if (m161_load() != 0 || max_images>INT64_MAX || max_image_bytes>INT64_MAX) return -1;
    return g_m161_set_budget(h, (int64_t)max_images, (int64_t)max_image_bytes);
}

/* M328: the alignment record readback. Blood: align(h, mut seq: [i64], cap). C receives
 * (h, seq_ptr, seq_len, cap). Returns the count written; -1 on a bad handle. */
int64_t bb_m161_align(int64_t h, int64_t* seq, uint64_t seq_len, uint64_t cap) {
    if (!seq || cap>seq_len || cap>INT64_MAX || m161_load() != 0) return -1;
    const int64_t n=g_m161_align(h, seq, (int64_t)cap);
    return n<0 || (uint64_t)n>cap ? -1 : n;
}

/* M328: the handle's live image-slot count. Blood: image_count(h) -> i64. */
int64_t bb_m161_image_count(int64_t h) {
    if (m161_load() != 0) return -1;
    return g_m161_image_count(h);
}