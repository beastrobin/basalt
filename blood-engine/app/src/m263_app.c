/* M263: the Blood-side shim over m263_vision_stats + the M169 Blood-preprocess patchify count - reads
 * the graph entry count (the number of Blood graph encodes) + the twelve Blood op callback counts (the
 * LN + gelu + softmax + RoPE table + rotation + position interpolation + residual add + merge output
 * bias + tensor layout + attention output head transpose + attention q input gather + qkv broadcast
 * bias add) + the M169 Blood-preprocess patchify count (the number of images whose patchify ran through
 * the M169 Blood chain) + the last named callback error from the m263 pipeline dll. In the app-m263
 * stage the m263 pipeline dll IS m161_pipeline.dll / m171_pipeline.dll (the hooked M244 encoder with
 * the BLOOD_M244_GRAPH graph route), so this loads m161_pipeline.dll and calls m263_vision_stats (the
 * graph entry count + the global twelve callback counts + error). The twelve counts come from the graph
 * dll (the BLOOD_M244_GRAPH graph route) or the encoder (the all12 C++ control flow), per
 * m263_vision_stats. The M169 Blood-preprocess patchify count (g_m263_prep_patchify_calls, in
 * m171_pipeline.c / blood-basalt.exe) is read directly (the same module). */
#include <windows.h>
#include <stdint.h>

typedef int (*fn_m263_stats)(int64_t, int*, int*, int*, int*, int*, int*, int*, int*, int*, int*, int*, int*, int*, int*);
static HMODULE g_m263s_mod = NULL;
static fn_m263_stats g_m263s_stats = NULL;

/* M263: the M169 Blood-preprocess patchify count (m171_pipeline.c, blood-basalt.exe). */
extern volatile LONG g_m263_prep_patchify_calls;

static int m263s_load(void) {
    if (g_m263s_mod) return 0;
    wchar_t path[MAX_PATH];
    DWORD n = GetModuleFileNameW(NULL, path, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return -1;
    wchar_t* slash = wcsrchr(path, '\\');
    if (slash) slash[1] = 0;
    wcscat_s(path, MAX_PATH, L"m161_pipeline.dll");   // the app-m263 stage names the m263 pipeline dll this
    HMODULE mod = LoadLibraryExW(path, NULL, 0x100 | 0x800);
    if (!mod) return -2;
    g_m263s_stats = (fn_m263_stats)GetProcAddress(mod, "m263_vision_stats");
    if (!g_m263s_stats) { FreeLibrary(mod); return -4; }
    g_m263s_mod = mod;
    return 0;
}

/* Blood: stats(mut ln_calls, mut gelu_calls, mut sm_calls, mut table_calls, mut rot_calls, mut
 * pos_calls, mut residual_calls, mut merge_calls, mut layout_calls, mut head_scatter_calls, mut
 * q_gather_calls, mut qkv_bias_calls, mut graph_entry_calls, mut prep_patchify_calls, mut err) -> C
 * receives (ln_ptr, ln_len, gelu_ptr, gelu_len, sm_ptr, sm_len, table_ptr, table_len, rot_ptr, rot_len,
 * pos_ptr, pos_len, residual_ptr, residual_len, merge_ptr, merge_len, layout_ptr, layout_len,
 * head_scatter_ptr, head_scatter_len, q_gather_ptr, q_gather_len, qkv_bias_ptr, qkv_bias_len,
 * graph_entry_ptr, graph_entry_len, prep_patchify_ptr, prep_patchify_len, err_ptr, err_len). The graph
 * entry count is the number of Blood graph encodes; the twelve counts are the cumulative Blood op
 * callback counts since the opt-in load (from the graph dll for the BLOOD_M244_GRAPH graph route, else
 * from the encoder); the prep patchify count is the number of images whose patchify ran through the
 * M169 Blood chain; the err is the last named callback error (0 ok). */
int bb_m263_stats(uint64_t* ln_calls, uint64_t ln_len, uint64_t* gelu_calls, uint64_t gelu_len,
                  uint64_t* sm_calls, uint64_t sm_len, uint64_t* table_calls, uint64_t table_len,
                  uint64_t* rot_calls, uint64_t rot_len, uint64_t* pos_calls, uint64_t pos_len,
                  uint64_t* residual_calls, uint64_t residual_len, uint64_t* merge_calls, uint64_t merge_len,
                  uint64_t* layout_calls, uint64_t layout_len, uint64_t* head_scatter_calls, uint64_t head_scatter_len,
                  uint64_t* q_gather_calls, uint64_t q_gather_len, uint64_t* qkv_bias_calls, uint64_t qkv_bias_len,
                  uint64_t* graph_entry_calls, uint64_t graph_entry_len,
                  uint64_t* prep_patchify_calls, uint64_t prep_patchify_len,
                  uint64_t* err, uint64_t err_len) {
    (void)ln_len; (void)gelu_len; (void)sm_len; (void)table_len; (void)rot_len; (void)pos_len;
    (void)residual_len; (void)merge_len; (void)layout_len; (void)head_scatter_len; (void)q_gather_len; (void)qkv_bias_len; (void)graph_entry_len; (void)prep_patchify_len; (void)err_len;
    if (m263s_load() != 0 || !ln_calls || !gelu_calls || !sm_calls || !table_calls || !rot_calls ||
        !pos_calls || !residual_calls || !merge_calls || !layout_calls || !head_scatter_calls || !q_gather_calls || !qkv_bias_calls || !graph_entry_calls || !prep_patchify_calls || !err) return -1;
    int ln = 0, gelu = 0, sm = 0, table = 0, rot = 0, pos = 0, residual = 0, merge = 0, layout = 0, hs = 0, qg = 0, qb = 0, ge = 0, pp = 0, e = 0;
    int rc = g_m263s_stats(0, &ln, &gelu, &sm, &table, &rot, &pos, &residual, &merge, &layout, &hs, &qg, &qb, &ge, &e);
    *ln_calls = (uint64_t)ln;
    *gelu_calls = (uint64_t)gelu;
    *sm_calls = (uint64_t)sm;
    *table_calls = (uint64_t)table;
    *rot_calls = (uint64_t)rot;
    *pos_calls = (uint64_t)pos;
    *residual_calls = (uint64_t)residual;
    *merge_calls = (uint64_t)merge;
    *layout_calls = (uint64_t)layout;
    *head_scatter_calls = (uint64_t)hs;
    *q_gather_calls = (uint64_t)qg;
    *qkv_bias_calls = (uint64_t)qb;
    *graph_entry_calls = (uint64_t)ge;
    *prep_patchify_calls = (uint64_t)InterlockedCompareExchange(&g_m263_prep_patchify_calls,0,0);  // M263: the M169 Blood-preprocess patchify count
    *err = (uint64_t)e;
    return rc;
}
