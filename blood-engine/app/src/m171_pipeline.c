/* M171: the Blood-side shims over m171_pipeline.dll - the vision pipeline with the M169 Blood
 * preprocess entry. The dll exports m161_vision_open/info/close (the same pack open as the stock
 * path) + m171_vision_encode_patches (the patches [n][768] f32 + the canvas geometry in, the GENI
 * record out - the real CpuEncoder on the pack's own mmproj weights).
 *
 * Blood's [f32]/[u8]/[u64] params expand to (ptr, len) pairs - the C signatures carry both (the
 * M6t form). */
#include <windows.h>
#include <stdint.h>
#include <string.h>

typedef int64_t (*fn_m161_open)(const char*, int);
typedef int (*fn_m171_encode_patches)(int64_t, const float*, int64_t, int64_t, int64_t, uint8_t*, int64_t, int64_t*);
typedef int (*fn_m161_info)(int64_t, int*, int*);
typedef void (*fn_m161_close)(int64_t);

static HMODULE g_m171_mod = NULL;
static fn_m161_open g_m171_open = NULL;
static fn_m171_encode_patches g_m171_encode_patches = NULL;
static fn_m161_info g_m171_info = NULL;
static fn_m161_close g_m171_close = NULL;

/* M263: the M169 Blood-preprocess patchify count - the number of images whose patchify ran through the
 * M169 Blood chain (stb decode / fit_size / to_canvas / normalize_planar / patchify [n][768]), i.e. the
 * number of bb_m171_encode_patches calls. Independent of the encoder's twelve op counts + the graph
 * entry. Exposed via bb_m263_stats -> the /v1/m263/debug endpoint. */
int g_m263_prep_patchify_calls = 0;

static int m171_load(void) {
    if (g_m171_mod) return 0;
    wchar_t path[MAX_PATH];
    DWORD n = GetModuleFileNameW(NULL, path, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return -1;
    wchar_t* slash = wcsrchr(path, '\\');
    if (slash) slash[1] = 0;
    /* M263: load m161_pipeline.dll (NOT m171_pipeline.dll). The app stage copies m263_pipeline.dll to
     * BOTH m161_pipeline.dll and m171_pipeline.dll, but they are SEPARATE module instances when loaded
     * under different names, so each has its own copy of the encoder's global op counts
     * (g_m202_ln_calls etc.). The counts endpoint (bb_m263_stats -> m263_vision_stats) loads
     * m161_pipeline.dll, so the M171 Blood-preprocess path's encode (m171_vision_encode_patches) must
     * also run in m161_pipeline.dll for the counts to be the same globals. Loading m161_pipeline.dll
     * here makes LoadLibrary return the same HMODULE (same file) -> shared globals. */
    wcscat_s(path, MAX_PATH, L"m161_pipeline.dll");
    HMODULE mod = LoadLibraryExW(path, NULL, 0x100 | 0x800);
    if (!mod) return -2;
    g_m171_open = (fn_m161_open)GetProcAddress(mod, "m161_vision_open");
    g_m171_encode_patches = (fn_m171_encode_patches)GetProcAddress(mod, "m171_vision_encode_patches");
    g_m171_info = (fn_m161_info)GetProcAddress(mod, "m161_vision_info");
    g_m171_close = (fn_m161_close)GetProcAddress(mod, "m161_vision_close");
    if (!g_m171_open || !g_m171_encode_patches || !g_m171_info || !g_m171_close) { FreeLibrary(mod); return -4; }
    g_m171_mod = mod;
    return 0;
}

int64_t bb_m171_open(const uint8_t* pack, uint64_t pack_len, uint64_t threads) {
    if (m171_load() != 0 || !pack || pack_len == 0 || pack_len >= 4096 || memchr(pack, 0, (size_t)pack_len)) return 0;
    char pack_buf[4096];
    memcpy(pack_buf, pack, (size_t)pack_len);
    pack_buf[pack_len] = 0;
    return g_m171_open(pack_buf, (int)threads);
}

/* Blood: encode_patches(h, patches: [f32], n_floats, cw, ch, mut out: [u8], cap, mut got: [u64])
 * -> C receives (h, patches_ptr, patches_len, n_floats, cw, ch, out_ptr, out_cap, cap, got_ptr,
 * got_len). */
int bb_m171_encode_patches(int64_t h, const float* patches, uint64_t patches_len, int64_t n_floats,
                           int64_t cw, int64_t ch, uint8_t* out, uint64_t out_cap, uint64_t cap,
                           uint64_t* got, uint64_t got_len) {
    (void)patches_len; (void)out_cap; (void)got_len;
    if (m171_load() != 0 || !patches || n_floats <= 0 || !out || !got) return -1;
    int64_t g = 0;
    int rc = g_m171_encode_patches(h, patches, n_floats, cw, ch, out, (int64_t)cap, &g);
    *got = (uint64_t)g;
    if (rc == 0) ++g_m263_prep_patchify_calls;  // M263: the M169 Blood-preprocess patchify ran
    return rc;
}

/* Blood: info(h, mut embd: [u64]) -> C (h, embd_ptr, embd_len). */
int bb_m171_info(int64_t h, uint64_t* embd, uint64_t embd_len) {
    (void)embd_len;
    if (m171_load() != 0 || !embd) return -1;
    int e = 0;
    int rc = g_m171_info(h, NULL, &e);
    *embd = (uint64_t)e;
    return rc;
}

int bb_m171_close(int64_t h) {
    if (m171_load() != 0) return -1;
    g_m171_close(h);
    return 0;
}