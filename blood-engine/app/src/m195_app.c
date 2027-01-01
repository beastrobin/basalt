/* M195: the Blood-side shim over m195_vision_stats - reads the layer_norm callback count + the last
 * named callback error from the m195 pipeline dll. In the app-m195 stage the m195 pipeline dll IS
 * m161_pipeline.dll / m171_pipeline.dll (the hooked encoder), so this loads m161_pipeline.dll and
 * calls m195_vision_stats (the global callback count + error). */
#include <windows.h>
#include <stdint.h>

typedef int (*fn_m195_stats)(int64_t, int*, int*);
static HMODULE g_m195s_mod = NULL;
static fn_m195_stats g_m195s_stats = NULL;

static int m195s_load(void) {
    if (g_m195s_mod) return 0;
    wchar_t path[MAX_PATH];
    DWORD n = GetModuleFileNameW(NULL, path, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return -1;
    wchar_t* slash = wcsrchr(path, '\\');
    if (slash) slash[1] = 0;
    wcscat_s(path, MAX_PATH, L"m161_pipeline.dll");   // the app-m195 stage names the m195 pipeline dll this
    HMODULE mod = LoadLibraryExW(path, NULL, 0x100 | 0x800);
    if (!mod) return -2;
    g_m195s_stats = (fn_m195_stats)GetProcAddress(mod, "m195_vision_stats");
    if (!g_m195s_stats) { FreeLibrary(mod); return -4; }
    g_m195s_mod = mod;
    return 0;
}

/* Blood: stats(mut calls: [u64], mut err: [u64]) -> C receives (calls_ptr, calls_len, err_ptr,
 * err_len). The count is the cumulative layer_norm callback count since the opt-in load; the err is
 * the last named callback error (0 ok). */
int bb_m195_stats(uint64_t* calls, uint64_t calls_len, uint64_t* err, uint64_t err_len) {
    (void)calls_len; (void)err_len;
    if (m195s_load() != 0 || !calls || !err) return -1;
    int c = 0, e = 0;
    int rc = g_m195s_stats(0, &c, &e);
    *calls = (uint64_t)c;
    *err = (uint64_t)e;
    return rc;
}