/* M161: the Blood-side shims over m161_pipeline.dll - the vision pipeline (the M152 chain:
 * the M150 decode/preprocess/geometry + the real CpuEncoder on the pack's own mmproj weights)
 * behind C exports. Loaded from the exe's directory, like bb88_bridge.dll. */
#include <windows.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

typedef int64_t (*fn_m161_open)(const char*, int);
typedef int (*fn_m161_encode)(int64_t, const uint8_t*, int64_t, uint8_t*, int64_t, int64_t*);
typedef int (*fn_m161_info)(int64_t, int*, int*);
typedef void (*fn_m161_close)(int64_t);

static HMODULE g_m161_mod = NULL;
static fn_m161_open g_m161_open = NULL;
static fn_m161_encode g_m161_encode = NULL;
static fn_m161_info g_m161_info = NULL;
static fn_m161_close g_m161_close = NULL;

static int m161_load(void) {
    if (g_m161_mod) return 0;
    wchar_t file[MAX_PATH];
    DWORD len = GetModuleFileNameW(NULL, file, MAX_PATH);
    if (!len || len >= MAX_PATH) return -1;
    wchar_t* base = wcsrchr(file, L'\\');
    const wchar_t name[] = L"m161_pipeline.dll";
    const size_t name_bytes = sizeof(name);
    if (!base || (size_t)(base + 1 - file) + name_bytes > MAX_PATH) return -2;
    memcpy(base + 1, name, name_bytes);
    HMODULE mod = LoadLibraryExW(file, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                        LOAD_LIBRARY_SEARCH_USER_DIRS | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) return -3;
    g_m161_open = (fn_m161_open)GetProcAddress(mod, "m161_vision_open");
    g_m161_encode = (fn_m161_encode)GetProcAddress(mod, "m161_vision_encode");
    g_m161_info = (fn_m161_info)GetProcAddress(mod, "m161_vision_info");
    g_m161_close = (fn_m161_close)GetProcAddress(mod, "m161_vision_close");
    if (!g_m161_open || !g_m161_encode || !g_m161_info || !g_m161_close) { FreeLibrary(mod); return -4; }
    g_m161_mod = mod;
    return 0;
}

int64_t bb_m161_open(const uint8_t* pack, uint64_t pack_len, uint64_t threads) {
    if (m161_load() != 0 || !pack || pack_len == 0 || pack_len >= 4096 || memchr(pack, 0, (size_t)pack_len)) return 0;
    char pack_buf[4096];
    memcpy(pack_buf, pack, (size_t)pack_len);
    pack_buf[pack_len] = 0;
    return g_m161_open(pack_buf, (int)threads);
}

/* Blood: encode(h, img: [u8], len, mut out: [u8], cap, mut got: [u64]) -> C receives
 * (h, img_ptr, img_len, len, out_ptr, out_cap, cap, got_ptr, got_len). */
int bb_m161_encode(int64_t h, const uint8_t* img, uint64_t img_len, uint64_t len, uint8_t* out, uint64_t out_cap, uint64_t cap, uint64_t* got, uint64_t got_len) {
    (void)img_len; (void)out_cap; (void)got_len;
    if (m161_load() != 0 || !img || len == 0 || !out || !got) return -1;
    int64_t g = 0;
    int rc = g_m161_encode(h, img, (int64_t)len, out, (int64_t)cap, &g);
    *got = (uint64_t)g;
    return rc;
}

/* Blood: info(h, mut embd: [u64]) -> C (h, embd_ptr, embd_len). */
int bb_m161_info(int64_t h, uint64_t* embd, uint64_t embd_len) {
    (void)embd_len;
    if (m161_load() != 0 || !embd) return -1;
    int e = 0;
    int rc = g_m161_info(h, NULL, &e);
    *embd = (uint64_t)e;
    return rc;
}

int bb_m161_close(int64_t h) {
    if (m161_load() != 0) return -1;
    g_m161_close(h);
    return 0;
}