/* M171: the Blood-side shims over m171_pipeline.dll - the vision pipeline with the M169 Blood
 * preprocess entry. The dll exports m161_vision_open/info/close (the same pack open as the stock
 * path) + m171_vision_encode_patches (the patches [n][768] f32 + the canvas geometry in, the GENI
 * record out - the real CpuEncoder on the pack's own mmproj weights).
 *
 * Blood's [f32]/[u8]/[u64] params expand to (ptr, len) pairs - the C signatures carry both (the
 * M6t form). */
#include <windows.h>
#include <stdint.h>
#include <limits.h>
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
volatile LONG g_m263_prep_patchify_calls = 0;

/* Publish a complete, pinned dispatch table once. A missing DLL/export is retryable. */
static SRWLOCK g_m171_lock=SRWLOCK_INIT;
static int m171_load_locked(void) {
    if(g_m171_mod)return 0;
    wchar_t file[MAX_PATH];
    DWORD n=GetModuleFileNameW(NULL,file,MAX_PATH);
    if(!n||n>=MAX_PATH)return -1;
    wchar_t* slash=wcsrchr(file,L'\\');
    const wchar_t name[]=L"m161_pipeline.dll";  // same module as default M161; no cross-alias claim
    if(!slash||(size_t)(slash+1-file)+sizeof(name)/sizeof(wchar_t)>MAX_PATH)return -2;
    memcpy(slash+1,name,sizeof(name));
    HMODULE mod=LoadLibraryExW(file,NULL,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|
                              LOAD_LIBRARY_SEARCH_USER_DIRS|LOAD_LIBRARY_SEARCH_SYSTEM32);
    if(!mod)return -3;
    fn_m161_open open=(fn_m161_open)GetProcAddress(mod,"m161_vision_open");
    fn_m171_encode_patches patches=(fn_m171_encode_patches)GetProcAddress(mod,"m171_vision_encode_patches");
    fn_m161_info info=(fn_m161_info)GetProcAddress(mod,"m161_vision_info");
    fn_m161_close close=(fn_m161_close)GetProcAddress(mod,"m161_vision_close");
    if(!open||!patches||!info||!close){FreeLibrary(mod);return -4;}
    g_m171_open=open;g_m171_encode_patches=patches;g_m171_info=info;g_m171_close=close;
    g_m171_mod=mod;return 0;
}
static int m171_load(void){
    AcquireSRWLockExclusive(&g_m171_lock);
    const int rc=m171_load_locked();
    ReleaseSRWLockExclusive(&g_m171_lock);
    return rc;
}

int64_t bb_m171_open(const uint8_t* pack, uint64_t pack_len, uint64_t threads) {
    if (!pack || pack_len == 0 || pack_len >= 4096 || threads>INT_MAX || memchr(pack, 0, (size_t)pack_len) || m171_load()!=0) return 0;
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
    if(!patches||n_floats<=0||(uint64_t)n_floats!=patches_len||cw<=0||ch<=0||
       !out||cap>out_cap||cap>INT64_MAX||!got||!got_len||m171_load()!=0)return -1;
    *got=0;int64_t g=0;
    int rc=g_m171_encode_patches(h,patches,n_floats,cw,ch,out,(int64_t)cap,&g);
    if(g<0||(uint64_t)g>cap)return -1;
    if(rc==0){*got=(uint64_t)g;InterlockedIncrement(&g_m263_prep_patchify_calls);}
    return rc;
}

/* Blood: info(h, mut embd: [u64]) -> C (h, embd_ptr, embd_len). */
int bb_m171_info(int64_t h, uint64_t* embd, uint64_t embd_len) {
    if(!embd||!embd_len||m171_load()!=0)return -1;
    *embd=0;int e=0;int rc=g_m171_info(h,NULL,&e);
    if(rc==0){if(e<=0)return -1;*embd=(uint64_t)e;}
    return rc;
}

int bb_m171_close(int64_t h) {
    if (m171_load() != 0) return -1;
    g_m171_close(h);
    return 0;
}