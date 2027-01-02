/* M89: the Blood-side shims over bb88_bridge.dll - the M88 persistent native bridge as a
 * standalone DLL (built by m86/build-v012.ps1; the explicit exports are bb88_abi_info,
 * bb88_open_mock, bb88_open_real, bb88_enqueue, bb88_poll, bb88_cancel, bb88_stats_of,
 * bb88_release).  Loaded in-process from the exe's directory (the bb_m76_bridge_init pattern):
 * blood-basalt.exe's m89 native-chat mode calls the SAME C ABI the contract runner calls - no external
 * CLI, no stock server, no fake buffer.  The mock arm is pure host (synthetic tokens); the real
 * arm is the GPU behind the external BLOOD_BB88_REAL_AUTH=*** pin (explicit GPU only, strict
 * no-occupancy) - the DLL's own gate, not this shim's.
 *
 * Blood FFI shapes: a [T] argument expands to (T* ptr, uint64_t len); handles are u64 (the
 * bb88_bridge* pointer).  bb_m89_poll packs (n + state * 1000000) into its return: n < 1000000
 * (the ring cap is 4096), state is the bridge state 0..5. */
#define WIN32_LEAN_AND_MEAN
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* The mirror of bb88_limits (m88/src/bb88_abi.hpp): field order and types must match the DLL's
 * ABI exactly. */
typedef struct bb88_limits_m89 {
    int64_t max_context;
    int64_t max_new_cap;
    int gpu_index;
    int idle_min_free_mib;
    int force;
    int spec;
    int64_t prefill_chunk;
    int expert_cache;
    const char* expert_profile;
    const char* gpu_uuid;
    const char* gpu_pci;
    const struct m91_proof_st* proof;   /* M91R: the bracket proof (see bb_m89_open_real) */
} bb88_limits_m89;

typedef struct bb88_bridge bb88_bridge;

typedef int (*fn_abi_info)(char*, int);
typedef int (*fn_open_mock)(int64_t, int64_t, bb88_bridge**);
typedef int (*fn_open_real)(const char*, const bb88_limits_m89*, bb88_bridge**);
typedef int (*fn_enqueue)(bb88_bridge*, const int32_t*, int, int);
typedef int (*fn_poll)(bb88_bridge*, int32_t*, int, int*, int*, char*, int);
typedef int (*fn_cancel)(bb88_bridge*);
typedef int (*fn_stats_of)(bb88_bridge*, uint64_t*);
typedef int (*fn_admit_probe)(bb88_bridge*, int*, int*, int64_t*, int*, int*);   /* P2: the optional read-only admission snapshot */
typedef int (*fn_spec_stats_of)(bb88_bridge*, int64_t*, int);   /* M99: the length-checked draft-counter getter */
typedef int (*fn_prefill_stats_of)(bb88_bridge*, int64_t*, int); /* M101: the length-checked prompt-read-plan getter */
typedef int (*fn_prefill_plan_submit)(bb88_bridge*, int64_t, int64_t, int); /* B27: the Blood plan submission (optional) */
typedef int (*fn_prefill_plan_of)(bb88_bridge*, int64_t*, int);               /* B27: the plan-consumption witness (optional) */
typedef int (*fn_spec_reply_of)(bb88_bridge*, int64_t*, int);   /* B27-SpecReplyOwner: the spec-reply decision witness (optional) */
typedef int (*fn_draft_width_of)(bb88_bridge*, int64_t*, int); /* B27-DraftWidthOwner: the adaptive width's window-pick witness (optional) */
typedef int (*fn_enqueue_with_plan)(bb88_bridge*, const int32_t*, int, int, int64_t, int64_t, int); /* B27-plan-bind: the typed enqueue-with-plan (optional) */
typedef int (*fn_image_submit_v1)(bb88_bridge*,uint64_t,const uint8_t*,uint64_t,uint64_t,uint64_t*);
typedef int (*fn_image_poll_v1)(bb88_bridge*,uint64_t,uint64_t,uint8_t*,uint64_t,uint64_t*);
typedef int (*fn_image_abandon_v1)(bb88_bridge*,uint64_t,uint64_t);
typedef int (*fn_encode_video_v1)(bb88_bridge*,uint64_t,const uint8_t*,uint64_t,uint32_t,uint32_t,double,uint64_t,int32_t(*)(uint64_t),uint8_t*,uint64_t,uint64_t*,double*,uint64_t,uint64_t*);
typedef int (*fn_vram_status_v1)(bb88_bridge*,uint64_t,uint64_t*,uint64_t);
typedef int (*fn_encode_image_v1)(bb88_bridge*,uint64_t,const uint8_t*,uint64_t,uint8_t*,uint64_t,uint64_t*);
 typedef int (*fn_enqueue_embeds)(bb88_bridge*, const int32_t*, int, int32_t, const uint8_t*, int64_t, int);   /* M173/M161: optional */
typedef int (*fn_embeds_of)(bb88_bridge*, uint8_t*, int64_t, int64_t*);             /* M173/M161: optional */
typedef int (*fn_geni_layout)(bb88_bridge*, int64_t*, int, int*);                    /* M173/M161: optional */
typedef int (*fn_generic_probe)(const char*, char*, int, int64_t*, int64_t*, int64_t*, int, char*, int); /* M104 */
typedef int (*fn_adapter_names)(char*, int);                                                     /* M104 */
typedef int (*fn_release)(bb88_bridge*);
typedef int (*fn_shared_attach_ex)(const char*, int64_t, uint64_t, int64_t*);   /* M139 */
typedef int (*fn_shared_detach)(int64_t*);                                       /* M139 */
typedef int (*fn_shared_teardown)(void);                                         /* M139 */
typedef int (*fn_shared_info)(char*, int);                                       /* M139 */
typedef int (*fn_shared_snapshot)(int64_t*);                                     /* M139 */
typedef int (*fn_m164_batch_n)(bb88_bridge*);                                      /* M164 */
typedef int (*fn_m164_enqueue)(bb88_bridge*, int, const int32_t*, int, int);       /* M164 */
typedef int (*fn_m164_poll)(bb88_bridge*, int, int32_t*, int, int*, int*);         /* M164 */
typedef int (*fn_m164_cancel)(bb88_bridge*, int);                                  /* M164 */
typedef int (*fn_m164_state)(bb88_bridge*, int);                                   /* M164 */
typedef int (*fn_m170tb_batch_n)(bb88_bridge*);                                    /* M170 */
typedef int (*fn_m170tb_enqueue)(bb88_bridge*, int, const int32_t*, int, int);     /* M170 */
typedef int (*fn_m170tb_enqueue_with_plan)(bb88_bridge*, int, const int32_t*, int, int, int64_t, int64_t, int); /* B27-M170: the typed tb enqueue-with-plan (optional) */
typedef int (*fn_m170tb_enqueue_embeds)(bb88_bridge*, int, const int32_t*, int, int32_t, const uint8_t*, int64_t, int);  /* M201/M195: per-slot GENI tb enqueue */
typedef int (*fn_m170tb_geni_layout)(bb88_bridge*, int, int64_t*, int, int*);      /* M205/M176: the slot's injection layout */
typedef int (*fn_blood_load_stats)(uint64_t*, uint64_t);   /* M219: the load-path Blood call counters (read-only) */
typedef int (*fn_m248_diag)(uint64_t*);                          /* M323: the per-call-site m248 admission diagnostics */
typedef int (*fn_m170tb_embeds_of)(bb88_bridge*, int, uint8_t*, int64_t, int64_t*); /* M205/M176: the slot's owned-blob readback */
typedef int (*fn_m170tb_poll)(bb88_bridge*, int, int32_t*, int, int*, int*);       /* M170 */
typedef int (*fn_m170tb_cancel)(bb88_bridge*, int);                                /* M170 */
typedef int (*fn_m170tb_state)(bb88_bridge*, int);                                 /* M170 */
typedef int (*fn_m170tb_stats)(bb88_bridge*, uint64_t*);                            /* M172 */
typedef int (*fn_m174tb_exec)(bb88_bridge*, const int*, const int32_t*, const int*, const int*, const int64_t*, const int64_t*, const int*, int32_t*, int);   /* M174/M177 phases */
typedef int (*fn_m174tb_begin)(bb88_bridge*, int);                                   /* M174 */
typedef int (*fn_m174tb_end_prompt)(bb88_bridge*, int);                              /* M174 */

static HMODULE g_m89_mod = NULL;
static fn_abi_info g_abi_info = NULL;
static fn_open_mock g_open_mock = NULL;
static fn_open_real g_open_real = NULL;
typedef int (*fn_open_lora_v1)(const char*,const bb88_limits_m89*,const char*,uint64_t,const char*,uint64_t,bb88_bridge**);
typedef int (*fn_enqueue_lora_v1)(bb88_bridge*,const int32_t*,int,int,int);
static fn_open_lora_v1 g_open_lora_v1=NULL;
static fn_enqueue_lora_v1 g_enqueue_lora_v1=NULL;
static fn_enqueue g_enqueue = NULL;
static fn_poll g_poll = NULL;
static fn_cancel g_cancel = NULL;
static fn_m164_batch_n g_m164_batch_n = NULL;
static fn_m164_enqueue g_m164_enqueue = NULL;
static fn_m164_poll g_m164_poll = NULL;
static fn_m164_cancel g_m164_cancel = NULL;
static fn_m164_state g_m164_state = NULL;
static fn_m170tb_batch_n g_m170tb_batch_n = NULL;
static fn_m170tb_enqueue g_m170tb_enqueue = NULL;
static fn_m170tb_enqueue_with_plan g_m170tb_enqueue_with_plan = NULL;   /* B27-M170: optional (an old DLL leaves it NULL) */
static fn_m170tb_enqueue_embeds g_m170tb_enqueue_embeds = NULL;   /* M201/M195 */
static fn_m170tb_geni_layout g_m170tb_geni_layout = NULL;         /* M205/M176 */
static fn_blood_load_stats g_blood_load_stats = NULL;             /* M219 */
static fn_m248_diag g_m248_diag = NULL;                          /* M323 */
static fn_m170tb_embeds_of g_m170tb_embeds_of = NULL;             /* M205/M176 */
static fn_m170tb_poll g_m170tb_poll = NULL;
static fn_m170tb_cancel g_m170tb_cancel = NULL;
static fn_m170tb_state g_m170tb_state = NULL;
static fn_encode_image_v1 g_encode_image_v1 = NULL;
static fn_image_submit_v1 g_image_submit_v1=NULL;
static fn_image_poll_v1 g_image_poll_v1=NULL;
static fn_image_abandon_v1 g_image_abandon_v1=NULL;
static fn_encode_video_v1 g_encode_video_v1 = NULL;
static fn_vram_status_v1 g_vram_status_v1 = NULL;
static fn_enqueue_embeds g_enqueue_embeds = NULL;   /* M173/M161: optional */
static fn_embeds_of g_embeds_of = NULL;             /* M173/M161: optional */
static fn_geni_layout g_geni_layout = NULL;          /* M173/M161: optional */
static fn_m170tb_stats g_m170tb_stats = NULL;
static fn_m174tb_exec g_m174tb_exec = NULL;
static fn_m174tb_begin g_m174tb_begin = NULL;
static fn_m174tb_end_prompt g_m174tb_end_prompt = NULL;
static fn_stats_of g_stats_of = NULL;
static fn_admit_probe g_admit_probe = NULL;   /* P2: optional (the probe-era DLL has it; an old DLL leaves it NULL) */
static fn_spec_stats_of g_spec_stats_of = NULL;   /* M99: the length-checked draft-counter getter */
static fn_prefill_stats_of g_prefill_stats_of = NULL;   /* M101: the length-checked prompt-read-plan getter */
static fn_prefill_plan_submit g_prefill_plan_submit = NULL;   /* B27: optional (an old DLL leaves it NULL) */
static fn_prefill_plan_of g_prefill_plan_of = NULL;             /* B27: optional (an old DLL leaves it NULL) */
static fn_spec_reply_of g_spec_reply_of = NULL;   /* B27-SpecReplyOwner: optional (an old DLL leaves it NULL) */
static fn_draft_width_of g_draft_width_of = NULL;   /* B27-DraftWidthOwner: optional (an old DLL leaves it NULL) */
static fn_enqueue_with_plan g_enqueue_with_plan = NULL;         /* B27-plan-bind: optional (an old DLL leaves it NULL) */
static fn_generic_probe g_generic_probe = NULL;   /* M104: the generic architecture probe (optional) */
static fn_adapter_names g_adapter_names = NULL;   /* M104: the registered adapter names (optional) */
static fn_release g_release = NULL;
static fn_shared_attach_ex g_shared_attach_ex = NULL;   /* M139: optional (the m139 DLL has them) */
static fn_shared_detach g_shared_detach = NULL;
static fn_shared_teardown g_shared_teardown = NULL;
static fn_shared_info g_shared_info = NULL;
static fn_shared_snapshot g_shared_snapshot = NULL;
static bb88_bridge* g_last = NULL;   /* M138: the LAST opened bridge (compat); ops route by the h
                                      * parameter - the handle IS the bb88_bridge* pointer, so N mock
                                      * handles coexist. bb_m89_open_* still track g_last for the old
                                      * single-handle callers. */
static bb88_bridge* m138_b(uint64_t h) { return (bb88_bridge*)(uintptr_t)h; }

/* M91R: the proof bundle mirror (field order/types must match bb88_guard_proof in
 * m88/src/bb88_abi.hpp exactly - the DLL reads it through bb88_limits.proof). The empty-list
 * exemption above the 32 MiB floor requires a valid bundle: pre-load (immediately before the
 * bb88_bridge.dll load) the pinned card idle - used <= 32 MiB, util 0, zero compute procs, every
 * NVML rc 0, external auth exactly "1", mask exactly the pinned UUID; post-load (immediately
 * after) used <= 2 GiB, zero foreign pids, own pid on no other card. Without it the guard fails
 * closed. The mock arm passes no proof (its limits carry none). */
#define M91_PROOF_VERSION 1
#define M91_PROOF_PIDS 16
typedef struct m91_proof_st {
    uint64_t version;
    uint32_t own_pid;
    int auth_one, mask_uuid;
    int pre_rc_all;
    uint64_t pre_used_mib, pre_free_mib, pre_total_mib;
    uint64_t pre_reserved_mib;   /* M93: driver reservation at pre-load (nvml v2 reserved; record) */
    int pre_util, pre_procs;
    int post_rc_all;
    uint64_t post_used_mib, post_free_mib, post_total_mib;
    uint64_t post_reserved_mib;  /* M93: driver reservation at post-load (record) */
    int post_util, post_procs;
    int post_foreign, post_own_other;
    uint64_t post_pids[M91_PROOF_PIDS];
} m91_proof;

/* One raw NVML capture of the pinned card (the DLL is not loaded yet at the pre point, so the
 * shim reads NVML itself - same structs as nvml.h v13.3: nvmlMemory_v2_t
 * {version,total,reserved,free,used}, nvmlProcessInfo_t/v2 {pid,usedGpuMemory,gpuInstanceId,
 * computeInstanceId}, nvmlUtilization_t {gpu,memory}). Under WDDM usedGpuMemory is always
 * NVML_VALUE_NOT_AVAILABLE - printed/stored raw, not interpreted. Fail-open as a diagnostic; the
 * rc's feed the proof's *_rc_all, and a failed read invalidates the bundle (the guard fails
 * closed). */
// External launch configuration is required for any NVML proof or real open.
static char g_pin_uuid[128], g_pin_pci[128];
static uint64_t g_pin_index;
/* M327: the first launch-env condition read_pin missed (0 = ok), in the order the checks run:
 * 1 auth unset, 2 auth != "1", 3 uuid unset, 4 uuid length != 40, 5 uuid prefix != "GPU-",
 * 6 pci unset, 7 pci length != 16, 8 idx unset/empty, 9 idx length > 4, 11 mask unset,
 * 12 mask != uuid, 10 idx not all digits. A -5 refusal names the miss, which separates a
 * stale or masked launch value from a CRT-snapshot vs Win32-block divergence in one run. */
static int g_pin_fail;
static int read_pin(void) {
    const char* uuid=getenv("BLOOD_GPU_UUID"), *pci=getenv("BLOOD_GPU_PCI"), *idx=getenv("BLOOD_GPU_INDEX");
    const char* auth=getenv("BLOOD_BB88_REAL_AUTH"), *mask=getenv("CUDA_VISIBLE_DEVICES");
    g_pin_fail = 0;
    if (!auth) g_pin_fail = 1;
    else if (strcmp(auth,"1")) g_pin_fail = 2;
    else if (!uuid) g_pin_fail = 3;
    else if (strlen(uuid)!=40) g_pin_fail = 4;
    else if (strncmp(uuid,"GPU-",4)) g_pin_fail = 5;
    else if (!pci) g_pin_fail = 6;
    else if (strlen(pci)!=16) g_pin_fail = 7;
    else if (!idx || !idx[0]) g_pin_fail = 8;
    else if (strlen(idx)>4) g_pin_fail = 9;
    else if (!mask) g_pin_fail = 11;
    else if (strcmp(mask,uuid)) g_pin_fail = 12;
    if (g_pin_fail) return 0;
    uint64_t n=0; for (const char* p=idx;*p;++p) { if (*p<'0'||*p>'9') { g_pin_fail = 10; return 0; } n=n*10+(uint64_t)(*p-'0'); }
    memcpy(g_pin_uuid,uuid,41); memcpy(g_pin_pci,pci,17); g_pin_index=n;
    return 1;
}
#define M91_PIN_UUID g_pin_uuid

typedef struct { unsigned int version; unsigned long long total, reserved, free_, used; } m91_mem_v2;
typedef struct { unsigned int pid; unsigned long long used; unsigned int gi, ci; } m91_proc;
typedef struct { unsigned int gpu, memory; } m91_util;

typedef struct {
    int rc_all;
    uint64_t used_mib, free_mib, total_mib;
    uint64_t reserved_mib;   /* M93: nvml v2 reserved (driver/firmware bookkeeping), separate from used (allocated) */
    int util, procs, nprocs;
    uint64_t pids[M91_PROOF_PIDS];
    int foreign;          /* pids on the pinned card other than own_pid */
    int own_other;        /* own_pid a compute app on a non-pinned card */
    uint32_t own_pid;
    int auth_one, mask_uuid;
} m91_shot;

static void m91_capture(const char* tag, m91_shot* s) {
    memset(s, 0, sizeof *s);
    if (!read_pin()) return;
    s->own_pid = (uint32_t)GetCurrentProcessId();
    char auth[16] = {0};
    GetEnvironmentVariableA("BLOOD_BB88_REAL_AUTH", auth, (DWORD)sizeof auth);
    s->auth_one = (strcmp(auth, "1") == 0) ? 1 : 0;
    char mask[160] = {0};
    GetEnvironmentVariableA("CUDA_VISIBLE_DEVICES", mask, (DWORD)sizeof mask);
    s->mask_uuid = (strcmp(mask, M91_PIN_UUID) == 0) ? 1 : 0;
    s->rc_all = 1;
    HMODULE nvml = LoadLibraryExW(L"nvml.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!nvml) {
        fprintf(stderr, "m91 nvml[%s]: nvml.dll load failed (%lu)\n", tag, GetLastError());
        s->rc_all = 0;
        return;
    }
    int (*init)(void) = (int (*)(void))(void *)GetProcAddress(nvml, "nvmlInit_v2");
    int (*shut)(void) = (int (*)(void))(void *)GetProcAddress(nvml, "nvmlShutdown");
    int (*cnt)(unsigned *) = (int (*)(unsigned *))(void *)GetProcAddress(nvml, "nvmlDeviceGetCount_v2");
    int (*byidx)(unsigned, void **) = (int (*)(unsigned, void **))(void *)GetProcAddress(nvml, "nvmlDeviceGetHandleByIndex_v2");
    int (*uuidf)(void *, char *, unsigned) = (int (*)(void *, char *, unsigned))(void *)GetProcAddress(nvml, "nvmlDeviceGetUUID");
    int (*memf)(void *, m91_mem_v2 *) = (int (*)(void *, m91_mem_v2 *))(void *)GetProcAddress(nvml, "nvmlDeviceGetMemoryInfo_v2");
    int (*utilf)(void *, m91_util *) = (int (*)(void *, m91_util *))(void *)GetProcAddress(nvml, "nvmlDeviceGetUtilizationRates");
    int (*procsf)(void *, unsigned *, m91_proc *) = (int (*)(void *, unsigned *, m91_proc *))(void *)GetProcAddress(nvml, "nvmlDeviceGetComputeRunningProcesses_v3");
    if (!init || !cnt || !byidx || init() != 0) {
        fprintf(stderr, "m91 nvml[%s]: nvmlInit/rc failed own_pid=%u\n", tag, s->own_pid);
        s->rc_all = 0;
        FreeLibrary(nvml);
        return;
    }
    unsigned n = 0;
    void* h = NULL;
    int cnt_rc = cnt(&n);
    if (cnt_rc != 0) s->rc_all = 0;
    if (cnt_rc == 0) {
        for (unsigned i = 0; i < n && !h; ++i) {
            void* hh = NULL;
            if (byidx(i, &hh) != 0) { s->rc_all = 0; continue; }
            char u[96] = {0};
            if (uuidf && uuidf(hh, u, (unsigned)sizeof u) == 0 && strcmp(u, M91_PIN_UUID) == 0) h = hh;
            else if (uuidf && uuidf(hh, u, (unsigned)sizeof u) == 0) {
                /* a non-pinned card: own pid on it = the mask-leak signal */
                m91_proc px[16];
                memset(px, 0, sizeof px);
                unsigned pxc = 16;
                if (procsf && procsf(hh, &pxc, px) == 0) {
                    for (unsigned j = 0; j < pxc && j < 16; ++j)
                        if (px[j].pid == s->own_pid) s->own_other = 1;
                }
            }
        }
    }
    if (!h) {
        fprintf(stderr, "m91 nvml[%s]: pinned uuid not enumerated (count_rc=%d n=%u) own_pid=%u\n",
                tag, cnt_rc, n, s->own_pid);
        s->rc_all = 0;
        if (shut) shut();
        FreeLibrary(nvml);
        return;
    }
    m91_mem_v2 mem;
    memset(&mem, 0, sizeof mem);
    mem.version = (2u << 24) | (unsigned)sizeof mem;
    int mem_rc = memf ? memf(h, &mem) : -99;
    m91_util ut;
    memset(&ut, 0, sizeof ut);
    int util_rc = utilf ? utilf(h, &ut) : -99;
    m91_proc pr[M91_PROOF_PIDS];
    memset(pr, 0, sizeof pr);
    unsigned np = M91_PROOF_PIDS;
    int procs_rc = procsf ? procsf(h, &np, pr) : -99;
    if (mem_rc != 0 || util_rc != 0 || procs_rc != 0) s->rc_all = 0;
    s->used_mib = mem.used >> 20;        /* M93: v2 used = ALLOCATED (v1's was reserved+allocated) */
    s->free_mib = mem.free_ >> 20;
    s->total_mib = mem.total >> 20;
    s->reserved_mib = mem.reserved >> 20;   /* M93: driver/firmware reservation, separate field */
    s->util = (int)ut.gpu;
    s->nprocs = (procs_rc == 0) ? (int)np : 0;
    s->procs = s->nprocs;
    for (int i = 0; i < s->nprocs && i < M91_PROOF_PIDS; ++i) {
        s->pids[i] = pr[i].pid;
        if (pr[i].pid != s->own_pid) s->foreign = 1;
    }
    fprintf(stderr, "m91 nvml[%s]: own_pid=%u used_alloc=%llu MiB reserved=%llu MiB free=%llu MiB total=%llu MiB "
                    "util=%u%%(rc=%d) mem_rc=%d procs_rc=%d rc_all=%d nprocs=%d pids=[",
            tag, s->own_pid,
            (unsigned long long)s->used_mib, (unsigned long long)s->reserved_mib,
            (unsigned long long)s->free_mib,
            (unsigned long long)s->total_mib, s->util, util_rc, mem_rc, procs_rc, s->rc_all, s->nprocs);
    for (int i = 0; i < s->nprocs && i < M91_PROOF_PIDS; ++i)
        fprintf(stderr, "%s%u:%llu", i ? "," : "", (unsigned)pr[i].pid, pr[i].used);
    fprintf(stderr, "]\n");
    if (shut) shut();
    FreeLibrary(nvml);
}

static m91_shot g_m91_pre, g_m91_post;   /* the bracket around the bb88_bridge.dll load */

int bb_m89_load(uint64_t real) {
    // Refuse before loading any CUDA-containing DLL, not merely before opening a session.
    // Host-only mode must have devices hidden before process startup.
    const char* mask = getenv("CUDA_VISIBLE_DEVICES");
    if ((real != 0 && !read_pin()) ||
        (real == 0 && (!mask || strcmp(mask,"-1") != 0))) {
        /* Release-candidate diagnostics: the stable condition code (pin_fail) plus
         * per-var equal/missing booleans and lengths only - no raw env bytes in the
         * log. Both views stay independent: the CRT snapshot (getenv) and the live
         * Win32 block (GetEnvironmentVariableA) are each reported as set/length, and
         * views_equal compares them in memory without printing the values. auth keeps
         * its explicit true-value check (auth_eq_1); the host arm names its mask state
         * (mask_eq_m1). The raw dual-value dump lives on at 58c1700be for local use. */
        static const char* nm[5] = { "BLOOD_BB88_REAL_AUTH", "BLOOD_GPU_UUID", "BLOOD_GPU_PCI",
                                     "BLOOD_GPU_INDEX", "CUDA_VISIBLE_DEVICES" };
        fprintf(stderr, "[m89] bb_m89_load -5 real=%llu %s\n", (unsigned long long)real,
                real ? "(real arm: launch-env pin)"
                     : "(host arm: CUDA_VISIBLE_DEVICES must be exactly \"-1\")");
        if (real) fprintf(stderr, "[m89]   pin_fail=%d\n", g_pin_fail);
        for (int i = 0; i < 5; i++) {
            const char* c = getenv(nm[i]);
            char w[320];
            DWORD wl = GetEnvironmentVariableA(nm[i], w, (DWORD)sizeof w);
            int w_set = wl > 0;
            int eq = (wl >= sizeof w) ? -1
                   : (!c ? (wl == 0 ? 1 : 0) : (w_set && strcmp(c, w) == 0 ? 1 : 0));
            fprintf(stderr, "[m89]   %s crt_set=%d crt_len=%d win32_set=%d win32_len=%lu views_equal=%d",
                    nm[i], c ? 1 : 0, c ? (int)strlen(c) : -1, w_set, (unsigned long)wl, eq);
            if (i == 0) fprintf(stderr, " auth_eq_1=%d", (c && strcmp(c, "1") == 0) ? 1 : 0);
            if (i == 4 && !real) fprintf(stderr, " mask_eq_m1=%d", (c && strcmp(c, "-1") == 0) ? 1 : 0);
            fprintf(stderr, "\n");
        }
        return -5;
    }
    if (g_m89_mod) return 0;
    wchar_t file[MAX_PATH];
    DWORD len = GetModuleFileNameW(NULL, file, MAX_PATH);
    if (!len || len >= MAX_PATH) return -1;
    wchar_t* base = wcsrchr(file, L'\\');
    const wchar_t name[] = L"bb88_bridge.dll";
    const size_t name_bytes = sizeof(name);
    if (!base || (size_t)(base + 1 - file) + name_bytes > MAX_PATH) return -2;
    memcpy(base + 1, name, name_bytes);
    if (real) m91_capture("pre-dll-load", &g_m91_pre);
    HMODULE mod = LoadLibraryExW(file, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                        LOAD_LIBRARY_SEARCH_USER_DIRS | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) {
        fprintf(stderr, "m89 bridge load error: %lu\n", (unsigned long)GetLastError());
        return -3;
    }
    if (real) m91_capture("post-dll-load", &g_m91_post);
    g_abi_info = (fn_abi_info)GetProcAddress(mod, "bb88_abi_info");
    g_open_mock = (fn_open_mock)GetProcAddress(mod, "bb88_open_mock");
    g_open_real = (fn_open_real)GetProcAddress(mod, "bb88_open_real");
    g_open_lora_v1=(fn_open_lora_v1)GetProcAddress(mod,"bb88_open_real_lora_v1");
    g_enqueue_lora_v1=(fn_enqueue_lora_v1)GetProcAddress(mod,"bb88_enqueue_lora_v1");
    g_enqueue = (fn_enqueue)GetProcAddress(mod, "bb88_enqueue");
    g_poll = (fn_poll)GetProcAddress(mod, "bb88_poll");
    g_cancel = (fn_cancel)GetProcAddress(mod, "bb88_cancel");
    g_m164_batch_n = (fn_m164_batch_n)GetProcAddress(mod, "bb88_m164_batch_n");
    g_m164_enqueue = (fn_m164_enqueue)GetProcAddress(mod, "bb88_m164_enqueue");
    g_m164_poll = (fn_m164_poll)GetProcAddress(mod, "bb88_m164_poll");
    g_m164_cancel = (fn_m164_cancel)GetProcAddress(mod, "bb88_m164_cancel");
    g_m164_state = (fn_m164_state)GetProcAddress(mod, "bb88_m164_state");
    g_m170tb_batch_n = (fn_m170tb_batch_n)GetProcAddress(mod, "bb88_tb_batch_n");
    g_m170tb_enqueue = (fn_m170tb_enqueue)GetProcAddress(mod, "bb88_tb_enqueue");
    g_m170tb_enqueue_with_plan = (fn_m170tb_enqueue_with_plan)GetProcAddress(mod, "bb88_tb_enqueue_with_plan");   /* B27-M170: optional */
    g_m170tb_enqueue_embeds = (fn_m170tb_enqueue_embeds)GetProcAddress(mod, "bb88_tb_enqueue_embeds");
    g_m170tb_geni_layout = (fn_m170tb_geni_layout)GetProcAddress(mod, "bb88_tb_geni_layout");
    g_blood_load_stats = (fn_blood_load_stats)GetProcAddress(mod, "bb88_blood_load_stats");   /* M219 */
    g_m248_diag = (fn_m248_diag)GetProcAddress(mod, "bb88_m248_diag");   /* M323 */
    g_m170tb_embeds_of = (fn_m170tb_embeds_of)GetProcAddress(mod, "bb88_tb_embeds_of");
    g_m170tb_poll = (fn_m170tb_poll)GetProcAddress(mod, "bb88_tb_poll");
    g_m170tb_cancel = (fn_m170tb_cancel)GetProcAddress(mod, "bb88_tb_cancel");
    g_m170tb_state = (fn_m170tb_state)GetProcAddress(mod, "bb88_tb_state");
    g_encode_image_v1 = (fn_encode_image_v1)GetProcAddress(mod,"bb88_encode_image_v1");
    g_image_submit_v1=(fn_image_submit_v1)GetProcAddress(mod,"bb88_image_submit_v1");
    g_image_poll_v1=(fn_image_poll_v1)GetProcAddress(mod,"bb88_image_poll_v1");
    g_image_abandon_v1=(fn_image_abandon_v1)GetProcAddress(mod,"bb88_image_abandon_v1");
    g_encode_video_v1 = (fn_encode_video_v1)GetProcAddress(mod,"bb88_encode_video_v1");
    g_vram_status_v1 = (fn_vram_status_v1)GetProcAddress(mod,"bb88_vram_status_v1");
    g_enqueue_embeds = (fn_enqueue_embeds)GetProcAddress(mod, "bb88_enqueue_embeds");   /* M173/M161: optional */
    g_embeds_of = (fn_embeds_of)GetProcAddress(mod, "bb88_embeds_of");                   /* M173/M161: optional */
    g_geni_layout = (fn_geni_layout)GetProcAddress(mod, "bb88_geni_layout");          /* M173/M161: optional */
    g_m170tb_stats = (fn_m170tb_stats)GetProcAddress(mod, "bb88_tb_stats");
    g_m174tb_exec = (fn_m174tb_exec)GetProcAddress(mod, "bb88_tb_exec");
    g_m174tb_begin = (fn_m174tb_begin)GetProcAddress(mod, "bb88_tb_begin");
    g_m174tb_end_prompt = (fn_m174tb_end_prompt)GetProcAddress(mod, "bb88_tb_end_prompt");
    g_stats_of = (fn_stats_of)GetProcAddress(mod, "bb88_stats_of");
    g_admit_probe = (fn_admit_probe)GetProcAddress(mod, "bb88_admit_probe");   /* P2: optional */
    g_spec_stats_of = (fn_spec_stats_of)GetProcAddress(mod, "bb88_spec_stats_of");
    g_prefill_stats_of = (fn_prefill_stats_of)GetProcAddress(mod, "bb88_prefill_stats_of");
    g_prefill_plan_submit = (fn_prefill_plan_submit)GetProcAddress(mod, "bb88_prefill_plan_submit");   /* B27: optional */
    g_prefill_plan_of = (fn_prefill_plan_of)GetProcAddress(mod, "bb88_prefill_plan_of");               /* B27: optional */
    g_spec_reply_of = (fn_spec_reply_of)GetProcAddress(mod, "bb88_spec_reply_of");   /* B27-SpecReplyOwner: optional */
    g_draft_width_of = (fn_draft_width_of)GetProcAddress(mod, "bb88_draft_width_of");   /* B27-DraftWidthOwner: optional */
    g_enqueue_with_plan = (fn_enqueue_with_plan)GetProcAddress(mod, "bb88_enqueue_with_plan");         /* B27-plan-bind: optional */
    g_generic_probe = (fn_generic_probe)GetProcAddress(mod, "bb88_generic_probe");       /* M104: optional */
    g_adapter_names = (fn_adapter_names)GetProcAddress(mod, "bb88_adapter_names");       /* M104: optional */
    g_release = (fn_release)GetProcAddress(mod, "bb88_release");
    g_shared_attach_ex = (fn_shared_attach_ex)GetProcAddress(mod, "bb88_shared_attach_ex");   /* M139: optional */
    g_shared_detach = (fn_shared_detach)GetProcAddress(mod, "bb88_shared_detach");
    g_shared_teardown = (fn_shared_teardown)GetProcAddress(mod, "bb88_shared_teardown");
    g_shared_info = (fn_shared_info)GetProcAddress(mod, "bb88_shared_info");
    g_shared_snapshot = (fn_shared_snapshot)GetProcAddress(mod, "bb88_shared_snapshot");
    if (!g_abi_info || !g_open_mock || !g_open_real || !g_enqueue || !g_poll || !g_cancel ||
        !g_stats_of || !g_spec_stats_of || !g_prefill_stats_of || !g_release) {
        FreeLibrary(mod);
        return -4;
    }
    g_m89_mod = mod;
    return 0;
}

/* The boundary's identity string (the DLL's own). */
int bb_m89_abi_info(char* out, uint64_t cap) {
    if (!g_abi_info) return -1;
    return g_abi_info(out, (int)cap);
}

/* The MOCK entry (pure host): no pack read, no GPU parameter, no CUDA call. */
int bb_m89_open_mock(int64_t max_context, int64_t max_new_cap) {
    if (!g_open_mock) return -1;
    bb88_bridge* b = NULL;
    const int rc = g_open_mock(max_context, max_new_cap, &b);
    g_last = (rc == 0) ? b : NULL;
    return rc;
}

/* The REAL entry (the GPU arm): the DLL's own gate runs (external BLOOD_BB88_REAL_AUTH=***
 * exact, the explicitly configured GPU uuid/pci, no force, strict no-occupancy, the CUDA identity before the
 * weights).  force is 0 here by construction. */
static int bb_m89_open_real_impl(const uint8_t* pack,uint64_t pack_len,int64_t max_context,int64_t max_new_cap,
                     uint64_t idle_min_free_mib,uint64_t spec,int64_t prefill_chunk,uint64_t expert_cache,
                     const uint8_t* name,uint64_t name_n,const uint8_t* path,uint64_t path_n) {
    if (!g_open_real || !pack || pack_len == 0 || pack_len >= 4096 ||
        memchr(pack, 0, (size_t)pack_len) || !read_pin()) return -1;
    char pack_buf[4096];
    memcpy(pack_buf, pack, (size_t)pack_len);
    pack_buf[pack_len] = 0;
    bb88_limits_m89 lim;
    memset(&lim, 0, sizeof lim);
    lim.max_context = max_context;
    lim.max_new_cap = max_new_cap;
    lim.gpu_index = (int)g_pin_index;
    lim.idle_min_free_mib = (int)idle_min_free_mib;
    lim.force = 0;
    lim.spec = (int)spec;
    lim.prefill_chunk = prefill_chunk;
    lim.expert_cache = (int)expert_cache;
    /* M90: the expert-cache launch strategy is resolved on the Blood side (m89_expert_cache in
     * m89_chat.blood - the single interpretation point for BLOOD_M89_EXPERT_CACHE and every
     * caller's default). The shim passes the resolved value through unchanged: 0 is the upstream
     * adaptive sizing from free memory, a positive n a fixed total VRAM expert-slot count. */
    lim.expert_profile = NULL;   /* resolved by the pack's own key under the install roots */
    lim.gpu_uuid = g_pin_uuid;
    lim.gpu_pci = g_pin_pci;
    /* M91R: assemble the bracket proof from the two captures around the bb88_bridge.dll load -
     * the pre half from the pre-load capture, the post half from the post-load capture (own_pid/
     * auth/mask are process/env constants, taken from the pre capture). A failed pre capture
     * leaves rc_all = 0 -> the bundle is invalid -> the native guard fails closed above the
     * 32 MiB floor (the empty-list exemption needs a valid bundle). The DLL deep-copies it. */
    static m91_proof proof;
    memset(&proof, 0, sizeof proof);
    proof.version = M91_PROOF_VERSION;
    proof.own_pid = g_m91_pre.own_pid;
    proof.auth_one = g_m91_pre.auth_one;
    proof.mask_uuid = g_m91_pre.mask_uuid;
    proof.pre_rc_all = g_m91_pre.rc_all;
    proof.pre_used_mib = g_m91_pre.used_mib;
    proof.pre_free_mib = g_m91_pre.free_mib;
    proof.pre_total_mib = g_m91_pre.total_mib;
    proof.pre_reserved_mib = g_m91_pre.reserved_mib;   /* M93: driver reservation, record */
    proof.pre_util = g_m91_pre.util;
    proof.pre_procs = g_m91_pre.procs;
    proof.post_rc_all = g_m91_post.rc_all;
    proof.post_used_mib = g_m91_post.used_mib;
    proof.post_free_mib = g_m91_post.free_mib;
    proof.post_total_mib = g_m91_post.total_mib;
    proof.post_reserved_mib = g_m91_post.reserved_mib;   /* M93: driver reservation, record */
    proof.post_util = g_m91_post.util;
    proof.post_procs = g_m91_post.procs;
    proof.post_foreign = g_m91_post.foreign;
    proof.post_own_other = g_m91_post.own_other;
    for (int i = 0; i < g_m91_post.nprocs && i < M91_PROOF_PIDS; ++i)
        proof.post_pids[i] = g_m91_post.pids[i];
    lim.proof = &proof;
    bb88_bridge* b = NULL;
    const int rc = name ? g_open_lora_v1(pack_buf,&lim,(const char*)name,name_n,(const char*)path,path_n,&b) : g_open_real(pack_buf, &lim, &b);
    g_last = (rc == 0) ? b : NULL;
    return rc;
}
int bb_m89_open_real(const uint8_t* pack,uint64_t pack_len,int64_t context,int64_t max_new,uint64_t idle,uint64_t spec,int64_t prefill,uint64_t cache){return bb_m89_open_real_impl(pack,pack_len,context,max_new,idle,spec,prefill,cache,NULL,0,NULL,0);}
int bb_m89_open_lora_v1(const uint8_t* pack,uint64_t pack_n,int64_t context,int64_t max_new,const uint8_t* name,uint64_t name_n,const uint8_t* path,uint64_t path_n){
    if(!g_open_lora_v1||!g_enqueue_lora_v1||!name||!path||!name_n||name_n>64||!path_n||path_n>2047)return -1;
    return bb_m89_open_real_impl(pack,pack_n,context,max_new,22000,0,1024,0,name,name_n,path,path_n);
}
int bb_m89_enqueue_lora_v1(uint64_t h,const uint32_t* tokens,uint64_t n,uint64_t max_new,uint64_t choice){
    bb88_bridge* b=m138_b(h);if(!g_enqueue_lora_v1||!b||!tokens||n<1||n>66661||max_new>INT32_MAX||choice>1)return -1;
    int32_t buf[66661];for(uint64_t i=0;i<n;++i){if(tokens[i]>INT32_MAX)return -1;buf[i]=(int32_t)tokens[i];}
    return g_enqueue_lora_v1(b,buf,(int)n,(int)max_new,(int)choice);
}


uint64_t bb_m89_handle(void) {
    return (uint64_t)(uintptr_t)g_last;
}

/* A request: the prompt PRE-TOKENIZED + its budget. n comes from the array length. */
int bb_m89_enqueue(uint64_t h, const uint32_t* tokens, uint64_t n, uint64_t max_new) {
    // M96: the raw fixture arm enqueues the whole official prompt in one call - the 64k prefill is
    // 66617 tokens (before + 4 nonces + body*4 + after), under the bridge's 66661 fixture context
    // cap. The stack buffer and the n ceiling follow that cap (was 65536, which refused the 64k).
    bb88_bridge* b = m138_b(h);
    if (!g_enqueue || !b || !tokens || n < 1 || n > 66661) return -1;
    int32_t buf[66661];
    for (uint64_t i = 0; i < n; ++i) buf[i] = (int32_t)tokens[i];
    return g_enqueue(b, buf, (int)n, (int)max_new);
}

/* B27-plan-bind: the typed enqueue - the Blood plan (calls, chunk, large) is bound to THIS request
 * inside the DLL's own admission critical section (bb88_enqueue_with_plan): no global pending slot
 * between submit and enqueue, no cross-request pickup, no residue after a refused admission. An old
 * DLL without the symbol -> -1: the caller falls back to the round-1 submit-then-enqueue sequence
 * (or, with no submit symbol either, the plain native enqueue - the plan simply is not submitted). */
int bb_m89_enqueue_with_plan(uint64_t h, const uint32_t* tokens, uint64_t n, uint64_t max_new,
                             int64_t calls, int64_t chunk, int64_t large) {
    bb88_bridge* b = m138_b(h);
    if (!g_enqueue_with_plan || !b || !tokens || n < 1 || n > 66661) return -1;
    int32_t buf[66661];
    for (uint64_t i = 0; i < n; ++i) buf[i] = (int32_t)tokens[i];
    return g_enqueue_with_plan(b, buf, (int)n, (int)max_new, calls, chunk, (int)large);
}

/* B27-plan-bind: 1 when the DLL exported the typed enqueue-with-plan (the atomic bind), 0 when an
 * old DLL leaves the caller on the round-1 submit-then-enqueue sequence. Pure symbol query. */
int bb_m89_plan_abi(uint64_t h) {
    bb88_bridge* b = m138_b(h);
    if (!g_enqueue_with_plan || !b) return 0;
    return 1;
}

/* Drain up to cap token events (non-blocking). Returns n + state * 1000000 (n < 1000000). */
int bb_m89_poll(uint64_t h, uint32_t* out, uint64_t cap) {
    bb88_bridge* b = m138_b(h);
    if (!g_poll || !b || !out || cap < 1 || cap > 65536) return -1;
    int32_t buf[65536];
    int n = 0, state = -1;
    const int rc = g_poll(b, buf, (int)cap, &n, &state, NULL, 0);
    if (rc != 0) return rc < 0 ? rc : -rc;
    if (n < 0 || (uint64_t)n > cap || state < 0 || state > 5) return -1;
    for (int i = 0; i < n; ++i) out[i] = (uint32_t)buf[i];
    return n + state * 1000000;
}

/* Read owner state without draining a single token; the exact existing
 * poll(0) contract is also used by bb_m89_err. */
int bb_m89_state(uint64_t h) {
    bb88_bridge* b=m138_b(h);
    if(!g_poll||!b)return -1;
    int32_t scratch[1]={0};int n=0,state=-1;
    if(g_poll(b,scratch,0,&n,&state,NULL,0)!=0||n!=0||state<0||state>5)return -1;
    return state;
}
/* The bridge's failure reason (empty when none), truncated to the buffer. */
int bb_m89_err(uint64_t h, char* out, uint64_t cap) {
    bb88_bridge* b = m138_b(h);
    if (!g_poll || !b || !out || cap < 1) return -1;
    char buf[512] = {0};
    int32_t scratch[1] = {0};
    int n = 0, state = -1;
    /* cap 0: the drain takes nothing (the ring stays intact); only the reason is read. */
    const int rc = g_poll(b, scratch, 0, &n, &state, buf, (int)sizeof buf);
    if (rc != 0) return rc;
    const int copy = (int)strlen(buf);
    const uint64_t lim = copy < cap - 1 ? (uint64_t)copy : cap - 1;
    memcpy(out, buf, (size_t)lim);
    out[lim] = 0;
    return (int)lim;
}

int bb_m89_cancel(uint64_t h) {
    bb88_bridge* b = m138_b(h);
    if (!g_cancel || !b) return -1;
    return g_cancel(b);
}

/* M164: the continuous-batching (cb) slot-aware shims over the ONE bridge's N sessions. */
int bb_m164_batch_n(uint64_t h) {
    bb88_bridge* b = m138_b(h);
    if (!g_m164_batch_n || !b) return -1;
    return g_m164_batch_n(b);
}
int bb_m164_enqueue(uint64_t h, uint64_t slot, const uint32_t* tokens, uint64_t n, uint64_t max_new) {
    bb88_bridge* b = m138_b(h);
    if (!g_m164_enqueue || !b || !tokens || n < 1 || n > 66661) return -1;
    int32_t buf[66661];
    for (uint64_t i = 0; i < n; ++i) buf[i] = (int32_t)tokens[i];
    return g_m164_enqueue(b, (int)slot, buf, (int)n, (int)max_new);
}
int bb_m164_poll(uint64_t h, uint64_t slot, uint32_t* out, uint64_t cap) {
    bb88_bridge* b = m138_b(h);
    if (!g_m164_poll || !b || !out || cap < 1 || cap > 65536) return -1;
    int32_t buf[65536];
    int n = 0, state = -1;
    const int rc = g_m164_poll(b, (int)slot, buf, (int)cap, &n, &state);
    if (rc != 0) return rc;
    for (int i = 0; i < n; ++i) out[i] = (uint32_t)buf[i];
    return n + state * 1000000;
}
int bb_m164_cancel(uint64_t h, uint64_t slot) {
    bb88_bridge* b = m138_b(h);
    if (!g_m164_cancel || !b) return -1;
    return g_m164_cancel(b, (int)slot);
}
int bb_m164_state(uint64_t h, uint64_t slot) {
    bb88_bridge* b = m138_b(h);
    if (!g_m164_state || !b) return -1;
    return g_m164_state(b, (int)slot);
}

/* M170: the tensor-level batched (tb) slot-aware shims - the same N-slot ABI as M164's cb shims,
 * over the DLL's bb88_tb_* exports (the REAL arm's decode pass is ONE stock decode_batch + ONE
 * decode_kept across every decode-ready slot per round). */
int bb_m170tb_batch_n(uint64_t h) {
    bb88_bridge* b = m138_b(h);
    if (!g_m170tb_batch_n || !b) return -1;
    return g_m170tb_batch_n(b);
}
int bb_m170tb_enqueue(uint64_t h, uint64_t slot, const uint32_t* tokens, uint64_t n, uint64_t max_new) {
    bb88_bridge* b = m138_b(h);
    if (!g_m170tb_enqueue || !b || !tokens || n < 1 || n > 66661) return -1;
    int32_t buf[66661];
    for (uint64_t i = 0; i < n; ++i) buf[i] = (int32_t)tokens[i];
    return g_m170tb_enqueue(b, (int)slot, buf, (int)n, (int)max_new);
}
/* B27-M170: the typed tb enqueue - the Blood owner's prompt-read plan (calls, chunk, large) is bound
 * to THIS slot's request inside the DLL's own admission critical section (bb88_tb_enqueue_with_plan):
 * no global pending slot, no cross-request pickup, no residue after a refused admission. An old DLL
 * without the symbol -> -1: the caller rides the plain enqueue (the native plan computation stands,
 * the same fallback shape as the serial lane's plan_abi). */
int bb_m170tb_enqueue_with_plan(uint64_t h, uint64_t slot, const uint32_t* tokens, uint64_t n, uint64_t max_new,
                                int64_t calls, int64_t chunk, int64_t large) {
    bb88_bridge* b = m138_b(h);
    if (!g_m170tb_enqueue_with_plan || !b || !tokens || n < 1 || n > 66661) return -1;
    int32_t buf[66661];
    for (uint64_t i = 0; i < n; ++i) buf[i] = (int32_t)tokens[i];
    return g_m170tb_enqueue_with_plan(b, (int)slot, buf, (int)n, (int)max_new, calls, chunk, (int)large);
}
/* B27-M170: 1 when the DLL exported the typed tb enqueue-with-plan, 0 when an old DLL leaves the
 * caller on the plain native enqueue. Pure symbol query. */
int bb_m170tb_plan_abi(uint64_t h) {
    bb88_bridge* b = m138_b(h);
    if (!g_m170tb_enqueue_with_plan || !b) return 0;
    return 1;
}
/* M201/M195: the per-slot GENI tb enqueue - binds the slot to its prompt AND sets the bridge-level
 * GENI inbox (the tb mode readback). pad_id + the owned GENI blob ride along. */
/* Additive optional worker-owned dynamic image route; lengths come from Blood slices. */
int bb_m89_image_submit_v1(uint64_t h,const uint8_t* img,uint64_t n,uint64_t cap,uint64_t* ticket,uint64_t tn){
    bb88_bridge* b=m138_b(h);if(!ticket||tn!=1)return 1;*ticket=0;
    if(!g_image_submit_v1||!g_image_poll_v1||!g_image_abandon_v1||!b||!img||n>337500||cap>33554452)return 1;
    return g_image_submit_v1(b,1,img,n,cap,ticket);
}
int bb_m89_image_poll_v1(uint64_t h,uint64_t ticket,uint8_t* out,uint64_t cap,uint64_t* got,uint64_t gn){
    bb88_bridge* b=m138_b(h);if(!got||gn!=1)return 1;*got=0;
    if(!g_image_poll_v1||!b||!out||cap>33554452)return 1;
    return g_image_poll_v1(b,1,ticket,out,cap,got);
}
int bb_m89_image_abandon_v1(uint64_t h,uint64_t ticket){
    bb88_bridge* b=m138_b(h);return g_image_abandon_v1&&b?g_image_abandon_v1(b,1,ticket):1;
}
/* B.28: bounded inline MP4 -> temporal GENI records. client/nt_connected let the
 * native worker notice a gone client mid-decode. rc 5 = bounded-input refusal. */
extern int32_t nt_connected(uint64_t client);
int bb_m89_encode_video_v1(uint64_t h,uint64_t client,const uint8_t* data,uint64_t n,
 uint64_t frames,uint64_t rows,uint64_t fps_bits,uint8_t* out,uint64_t cap,uint64_t* got,uint64_t got_n,
 uint64_t* times,uint64_t times_n,uint64_t* groups,uint64_t groups_n) {
    if(!got||got_n!=1||!groups||groups_n!=1)return 1;*got=0;*groups=0;
    bb88_bridge* b=m138_b(h);
    if(!g_encode_video_v1||!b||!data||n>337500||!out||cap>8388768||!times||times_n!=8||
       frames<4||frames>16||rows<1||rows>1024)return 5;
    double fps,tt[8];memcpy(&fps,&fps_bits,8);
    int rc=g_encode_video_v1(b,1,data,n,(uint32_t)frames,(uint32_t)rows,fps,client,nt_connected,
                              out,cap,got,tt,8,groups);
    if(rc!=0||*groups<1||*groups>8||!*got||*got>cap){*got=0;*groups=0;return rc?rc:1;}
    memcpy(times,tt,(size_t)*groups*8);return 0;
}
/* Read-only NVML v2 getter; optional in the DLL (older DLLs simply lack the export). */
int bb_m89_vram_status_v1(uint64_t h,uint64_t* out,uint64_t cap) {
    if(!h||!out||cap!=6)return 5;
    if(!g_vram_status_v1)return 4; // optional new native getter; an older DLL is unavailable
    return g_vram_status_v1(m138_b(h),1,out,cap);
}
int bb_m89_encode_image_v1(uint64_t h,const uint8_t* img,uint64_t n,uint8_t* out,uint64_t cap,uint64_t* got,uint64_t got_n) {
    bb88_bridge* b=m138_b(h);
    if(!got||got_n!=1)return 1;*got=0;
    if(!g_encode_image_v1||!b||!img||n>337500||!out||cap>33554452)return 1;
    return g_encode_image_v1(b,1,img,n,out,cap,got);
}
int bb_m170tb_enqueue_embeds(uint64_t h, uint64_t slot, const uint32_t* tokens, uint64_t n, uint64_t pad_id,
                             const uint8_t* geni_blob, uint64_t blob_len, uint64_t max_new) {
    bb88_bridge* b = m138_b(h);
    if (!g_m170tb_enqueue_embeds || !b || !tokens || !geni_blob || n < 1 || n > 66661) return -1;
    int32_t buf[66661];
    for (uint64_t i = 0; i < n; ++i) buf[i] = (int32_t)tokens[i];
    return g_m170tb_enqueue_embeds(b, (int)slot, buf, (int)n, (int32_t)pad_id, geni_blob, (int64_t)blob_len, (int)max_new);
}
/* M205/M176: the slot's GENI injection layout readback. Blood: m170tb_geni_layout(h, slot,
 * mut out: [u64], cap, mut n: [u64]) -> C (h, slot, out_ptr, out_cap, cap, n_ptr, n_len). Per
 * record 7 int64 {run_start, run_len, rows, nx, ny, embd, offset}; an empty inbox = zero records. */
int bb_m170tb_geni_layout(uint64_t h, uint64_t slot, int64_t* out, uint64_t out_cap, uint64_t cap,
                          uint64_t* n, uint64_t n_len) {
    (void)cap; (void)n_len;
    bb88_bridge* b = m138_b(h);
    if (!g_m170tb_geni_layout || !b || !out || !n) return -1;
    int nn = 0;
    int rc = g_m170tb_geni_layout(b, (int)slot, out, (int)out_cap, &nn);
    *n = (uint64_t)nn;
    return rc;
}
/* M205/M176: the slot's owned GENI blob readback (byte-exact, partial with an exact *got; an empty
 * inbox = rc ERR, got 0). Blood: m170tb_embeds_of(h, slot, mut out: [u8], cap, mut got: [u64]). */
int bb_m170tb_embeds_of(uint64_t h, uint64_t slot, uint8_t* out, uint64_t out_cap, uint64_t cap,
                        uint64_t* got, uint64_t got_len) {
    (void)cap; (void)got_len;
    bb88_bridge* b = m138_b(h);
    if (!g_m170tb_embeds_of || !b || !got) return -1;
    int64_t g = 0;
    int rc = g_m170tb_embeds_of(b, (int)slot, out, (int64_t)out_cap, &g);
    *got = (uint64_t)g;
    return rc;
}
/* M219: the load-path Blood call counters (read-only runtime debug - the ACTUAL invocations, not a
 * deterministic expectation). Blood: blood_load_stats(h, mut out: [u64], cap) -> C (h, out_ptr,
 * cap). The counters are DLL-wide statics, so h is accepted for the BB88Bridge method shape and
 * ignored. Layout (9 u64): [m204, m203, m193, m197, m200, m210, m213_blood, m213_stock, m216]. */
int bb_m89_blood_load_stats(uint64_t h, uint64_t* out, uint64_t cap) {
    (void)h;
    if (!g_blood_load_stats || !out) return -1;
    return g_blood_load_stats(out, cap);
}
/* M323: the per-call-site m248 admission diagnostics - out[0..7] = {floor_calls, preempt_calls,
 * shortfall_calls, skip_not_segmented, skip_kv_floor0, skip_no_room_pressure, call_count,
 * last_status}. DLL-wide statics, so h is accepted for the BB88Bridge method shape and ignored. */
int bb_m89_m248_diag(uint64_t h, uint64_t* out) {
    (void)h;
    if (!g_m248_diag || !out) return -1;
    return g_m248_diag(out);
}
int bb_m170tb_poll(uint64_t h, uint64_t slot, uint32_t* out, uint64_t cap) {
    bb88_bridge* b = m138_b(h);
    if (!g_m170tb_poll || !b || !out || cap < 1 || cap > 65536) return -1;
    int32_t buf[65536];
    int n = 0, state = -1;
    const int rc = g_m170tb_poll(b, (int)slot, buf, (int)cap, &n, &state);
    if (rc != 0) return rc < 0 ? rc : -rc;
    if (n < 0 || (uint64_t)n > cap || state < 0 || state > 5) return -1;
    for (int i = 0; i < n; ++i) out[i] = (uint32_t)buf[i];
    return n + state * 1000000;
}
int bb_m170tb_cancel(uint64_t h, uint64_t slot) {
    bb88_bridge* b = m138_b(h);
    if (!g_m170tb_cancel || !b) return -1;
    return g_m170tb_cancel(b, (int)slot);
}
int bb_m170tb_state(uint64_t h, uint64_t slot) {
    bb88_bridge* b = m138_b(h);
    if (!g_m170tb_state || !b) return -1;
    return g_m170tb_state(b, (int)slot);
}

/* M172: the tensor-batch instrumentation - out[0]=passes, out[1]=width_sum, out[2]=width_max. */
int bb_m170tb_stats(uint64_t h, uint64_t* out) {
    bb88_bridge* b = m138_b(h);
    if (!g_m170tb_stats || !b || !out) return -1;
    return g_m170tb_stats(b, out);
}

/* M174: the blood-scheduler primitives. bb_m174tb_exec runs ONE tensor-level batch pass across the
 * n windows Blood formed (each [u32] arg is a fat slice: ptr + len). */
int bb_m174tb_exec(uint64_t h, uint32_t* slots, uint64_t slots_n, uint32_t* flat, uint64_t flat_n,
                   uint32_t* offs, uint64_t offs_n, uint32_t* lens, uint64_t lens_n,
                   uint32_t* pos, uint64_t pos_n, uint32_t* seeds, uint64_t seeds_n,
                   uint32_t* phases, uint64_t phases_n, uint32_t* out, uint64_t out_n, uint64_t n) {
    bb88_bridge* b = m138_b(h);
    if (!g_m174tb_exec || !b || n < 1 || n > 64) return -1;
    if (slots_n < n || offs_n < n || lens_n < n || pos_n < n || seeds_n < n || phases_n < n || out_n < n) return -1;
    int sl[64], of[64], le[64], ph[64]; int64_t po[64], se[64]; int32_t o[64];
    int32_t fl[65536];
    for (uint64_t i = 0; i < n; ++i) { sl[i] = (int)slots[i]; of[i] = (int)offs[i]; le[i] = (int)lens[i]; po[i] = (int64_t)pos[i]; se[i] = (int64_t)seeds[i]; ph[i] = (int)phases[i]; }
    uint64_t fmax = flat_n < 65536u ? flat_n : 65536u;
    for (uint64_t i = 0; i < fmax; ++i) fl[i] = (int32_t)flat[i];
    const int rc = g_m174tb_exec(b, sl, fl, of, le, po, se, ph, o, (int)n);
    for (uint64_t i = 0; i < n; ++i) out[i] = (uint32_t)o[i];
    return rc;
}
int bb_m174tb_begin(uint64_t h, uint64_t slot) {
    bb88_bridge* b = m138_b(h);
    if (!g_m174tb_begin || !b) return -1;
    return g_m174tb_begin(b, (int)slot);
}
int bb_m174tb_end_prompt(uint64_t h, uint64_t slot) {
    bb88_bridge* b = m138_b(h);
    if (!g_m174tb_end_prompt || !b) return -1;
    return g_m174tb_end_prompt(b, (int)slot);
}

/* The six counters (requests, resets, prompt_tokens, emitted, cancelled, ring_drops). The DLL writes
 * EXACTLY 48 bytes (the old 6-int64 ABI); Blood's 6-u64 buffer is never overrun. */
int bb_m89_stats(uint64_t h, uint64_t* out) {
    bb88_bridge* b = m138_b(h);
    if (!g_stats_of || !b || !out) return -1;
    return g_stats_of(b, out);
}

/* P2: the read-only admission snapshot - [version, state, ring_count, vocab, pending_ready, cancel],
 * ONE in-lock sample in the DLL (bb88_admit_probe). out = 6 int64 slots; cap < 6 refuses
 * (BB88_RC_LIMIT=5, writes NOTHING - a short/old buffer is never overrun). out[0] = 1 is the
 * snapshot layout version. An old DLL without bb88_admit_probe leaves the symbol NULL -> -1: the
 * Blood serial owner falls back to its mirror path, byte-identical. rc 0 = trusted snapshot. */
int bb_m89_admit_probe(uint64_t h, int64_t* out, uint64_t cap) {
    bb88_bridge* b = m138_b(h);
    if (!g_admit_probe || !b || !out) return -1;
    if (cap < 6u) return 5;   /* BB88_RC_LIMIT */
    int state = -1, ring_count = -1, pending_ready = -1, cancel = -1;
    int64_t vocab = -1;
    const int rc = g_admit_probe(b, &state, &ring_count, &vocab, &pending_ready, &cancel);
    if (rc != 0) return rc;
    out[0] = 1;   /* the snapshot layout version */
    out[1] = state;
    out[2] = ring_count;
    out[3] = vocab;
    out[4] = pending_ready;
    out[5] = cancel;
    return 0;
}

/* M99: the speculative draft counters (draft_offered, draft_accepted, spec_windows, draft_width_sum), length-checked.
 * cap = the caller's out buffer's int64 slots (Blood's [u64] len). The DLL refuses (BB88_RC_LIMIT=5,
 * writing nothing) when cap < 4, so a short/old buffer is never overrun. Cumulative over the bridge's
 * lifetime; 0 when the speculative mode is off. */
int bb_m89_spec_stats(uint64_t h, int64_t* out, uint64_t cap) {
    bb88_bridge* b = m138_b(h);
    if (!g_spec_stats_of || !b || !out) return -1;
    if (cap > 1000000u) cap = 1000000u;   /* bound the cast; the DLL only needs >= 4 */
    return g_spec_stats_of(b, out, (int)cap);
}

/* M101: the prompt-read plan's counters (prefill_calls cumulative, prefill_chunk the last request's
 * plan chunk size), length-checked. cap = the caller's out buffer's int64 slots (Blood's [u64] len).
 * The DLL refuses (BB88_RC_LIMIT=5, writing nothing) when cap < 2, so a short/old buffer is never
 * overrun. prefill_calls = 1 per request for the large read, ceil((n-1)/prefill_chunk) for the fixed. */
int bb_m89_prefill_stats(uint64_t h, int64_t* out, uint64_t cap) {
    bb88_bridge* b = m138_b(h);
    if (!g_prefill_stats_of || !b || !out) return -1;
    if (cap > 1000000u) cap = 1000000u;   /* bound the cast; the DLL only needs >= 2 */
    return g_prefill_stats_of(b, out, (int)cap);
}

/* B27-PrefillOwner: the Blood owner submits its prompt-read plan for the NEXT serial enqueue (the
 * M101 shape computed Blood-side: calls, chunk, large_read). The DLL stores it under its lock; the
 * mailbox loop adopts it at dequeue and validates it against the bridge's own config. bb88_enqueue
 * stays the authoritative admission gate. An old DLL without the symbol -> -1: the Blood owner keeps
 * its native-plan path (the submission is simply not made). */
int bb_m89_prefill_plan_submit(uint64_t h, int64_t calls, int64_t chunk, int64_t large_read) {
    bb88_bridge* b = m138_b(h);
    if (!g_prefill_plan_submit || !b) return -1;
    return g_prefill_plan_submit(b, calls, chunk, (int)large_read);
}

/* B27-PrefillOwner: the plan-consumption witness, length-checked. out = 6 int64 slots
 * [version=1, calls_last, chunk_last, last_source, blood_consumed, prefill_large]; last_source:
 * 0 = the native plan, 1 = a Blood-submitted plan consumed, 2 = the native fallback. The DLL refuses
 * (rc 5, writing nothing) when cap < 6. An old DLL without the symbol -> -1. */
int bb_m89_prefill_plan_of(uint64_t h, int64_t* out, uint64_t cap) {
    bb88_bridge* b = m138_b(h);
    if (!g_prefill_plan_of || !b || !out) return -1;
    if (cap > 1000000u) cap = 1000000u;   /* bound the cast; the DLL only needs >= 6 */
    return g_prefill_plan_of(b, out, (int)cap);
}

/* B27-SpecReplyOwner: the spec-reply decision witness, length-checked. out = 3 int64 slots
 * [version=1, last_source, blood_windows]; last_source: 0 = the native decision, 1 = the Blood m330
 * decision consumed, 2 = the native fallback (opt-in on, Blood unavailable or mismatched). The DLL
 * refuses (rc 5, writing nothing) when cap < 3. An old DLL without the symbol -> -1. */
int bb_m89_spec_reply_of(uint64_t h, int64_t* out, uint64_t cap) {
    bb88_bridge* b = m138_b(h);
    if (!g_spec_reply_of || !b || !out) return -1;
    if (cap > 1000000u) cap = 1000000u;   /* bound the cast; the DLL only needs >= 3 */
    return g_spec_reply_of(b, out, (int)cap);
}

/* B27-DraftWidthOwner: the adaptive verify width's window-pick witness, length-checked. out = 3 int64 slots
 * [version=1, last_source, blood_windows]; last_source: 0 = the native DraftPolicy pick, 1 = the Blood m193
 * sol_common_spec_v1 Window decision consumed (exactly equal to the native pick), 2 = the native fallback
 * (opt-in on, Blood unavailable or mismatched). The DLL refuses (rc 5, writing nothing) when cap < 3.
 * An old DLL without the symbol -> -1. */
int bb_m89_draft_width_of(uint64_t h, int64_t* out, uint64_t cap) {
    bb88_bridge* b = m138_b(h);
    if (!g_draft_width_of || !b || !out) return -1;
    if (cap > 1000000u) cap = 1000000u;   /* bound the cast; the DLL only needs >= 3 */
    return g_draft_width_of(b, out, (int)cap);
}

/* M104: the generic architecture probe - the pack's own general.architecture -> the registered adapter's
 * REAL n_vocab + context + the stop-token IDs resolved from the pack's vocabulary. pack comes in as Blood's
 * [u8] (ptr + len). out is Blood's [u64]: out[0] = n_vocab, out[1] = context, out[2..] = the resolved eos
 * IDs (-1 when the pack named none). arch and err are Blood's [u8] NUL-terminated buffers. Returns the DLL's
 * rc (0 = ok, 1 = refused with the reason in err). Pure host: no CUDA, no session - the probe reads the pack
 * metadata and the adapter registry only. */
int bb_m89_generic_probe(const uint8_t* pack, uint64_t pack_len, uint64_t* out, uint64_t out_cap,
                         char* arch, uint64_t arch_cap, char* err, uint64_t err_cap) {
    if (!g_generic_probe || !pack || pack_len == 0 || pack_len >= 4096 ||
        memchr(pack, 0, (size_t)pack_len) || !out || out_cap < 3) return -1;
    char pack_buf[4096];
    memcpy(pack_buf, pack, (size_t)pack_len);
    pack_buf[pack_len] = 0;
    int64_t nv = 0, ctx = 0;
    int64_t eos[16];
    int eos_cap = (int)(out_cap - 2);
    if (eos_cap > 16) eos_cap = 16;
    char a[128];
    char er[512];
    a[0] = 0;
    er[0] = 0;
    const int rc = g_generic_probe(pack_buf, a, (int)sizeof a, &nv, &ctx, eos, eos_cap, er, (int)sizeof er);
    if (rc == 0) {
        out[0] = (uint64_t)nv;
        out[1] = (uint64_t)ctx;
        for (int i = 0; i < eos_cap; ++i) out[2 + (size_t)i] = (uint64_t)eos[i];
    }
    if (arch && arch_cap > 0) {
        const size_t al = strlen(a);
        const uint64_t c = al < arch_cap - 1 ? al : arch_cap - 1;
        memcpy(arch, a, (size_t)c);
        arch[c] = 0;
    }
    if (err && err_cap > 0) {
        const size_t el = strlen(er);
        const uint64_t c = el < err_cap - 1 ? el : err_cap - 1;
        memcpy(err, er, (size_t)c);
        err[c] = 0;
    }
    return rc;
}

/* M104: the registered adapter names, comma-separated (the generic architecture dispatch's registry). */
int bb_m89_adapter_names(char* out, uint64_t cap) {
    if (!g_adapter_names || !out || cap == 0) return -1;
    return g_adapter_names(out, (int)cap);
}

int bb_m89_release(uint64_t h) {
    bb88_bridge* b = m138_b(h);
    if (!g_release || !b) return -1;
    const int rc = g_release(b);
    if (g_last == b) g_last = NULL;   /* only drop the compat slot when it IS this bridge */
    return rc;
}

/* M139: the shared-engine lifecycle - Blood owns the pack identity/refcount/slot state; the DLL
 * keeps the CUDA engine objects. attach: forced_size < 0 = stat the real file; server_handle = the
 * bridge being attached (miss: it becomes the keep-alive server; hit: it becomes a proxy to the
 * existing server). rc: 0 = ok, 5 = pack identity mismatch (BB88_RC_LIMIT), 1 = err. */
int bb_m89_shared_attach(const uint8_t* path, uint64_t path_len, int64_t forced_size, uint64_t server_handle, int64_t* out_refcount) {
    if (!g_shared_attach_ex || !path || path_len == 0 || path_len >= 1024 ||
        memchr(path, 0, (size_t)path_len) || !out_refcount) return -1;
    char pbuf[1024];
    memcpy(pbuf, path, (size_t)path_len);
    pbuf[path_len] = 0;
    return g_shared_attach_ex(pbuf, forced_size, server_handle, out_refcount);
}

int bb_m89_shared_detach(int64_t* out_refcount) {
    if (!g_shared_detach || !out_refcount) return -1;
    return g_shared_detach(out_refcount);
}

int bb_m89_shared_teardown(void) {
    if (!g_shared_teardown) return -1;
    return g_shared_teardown();
}

/* the human-readable state; returns the json length, or the DLL's rc when negative */
int bb_m89_shared_info(uint8_t* out, uint64_t cap) {
    if (!g_shared_info || !out || cap < 160) return -1;
    char buf[512];
    const int rc = g_shared_info(buf, (int)sizeof buf);
    if (rc != 0) return rc;
    const uint64_t l = strlen(buf);
    const uint64_t c = l < cap - 1 ? l : cap - 1;
    memcpy(out, buf, (size_t)c);
    out[c] = 0;
    return (int)c;
}

/* the numeric snapshot: [present, refcount, built, hits, teardowns, key_size, server_alive, 0] */
int bb_m89_shared_snapshot(int64_t* out) {
    if (!g_shared_snapshot || !out) return -1;
    return g_shared_snapshot(out);
}

/* the opt-in gate: BLOOD_M139_SHARED_ENGINE=*** EXACTLY; anything else (including unset) = 0. */
int bb_m89_shared_optin(void) {
    const char* v = getenv("BLOOD_M139_SHARED_ENGINE");
    return (v && strcmp(v, "1") == 0) ? 1 : 0;
}

/* M105: today's date as YYYY-MM-DD - the stock serve's session_date, which the Muse template writes
 * as "Current date: <today>." in the system message. Local time, the same day the stock server writes. */
int bb_m89_today(char* out, uint64_t cap) {
    if (!out || cap < 11) return -1;
    const time_t t = time(NULL);
    struct tm tm_buf;
    localtime_s(&tm_buf, &t);
    strftime(out, (size_t) cap, "%Y-%m-%d", &tm_buf);
    return 0;
}

/* M173/M161: the GENI embeddings enqueue - the token prompt plus the owned blob (the GENI records in
 * prompt order) into the bridge's mailbox. The DLL's own strict validation (magic, nx*ny == rows,
 * run/rows pairing, finite floats, exact consumption) runs first; a refusal leaves the mailbox
 * untouched and names the reason in the bridge's err. */
/* Blood's [T] arguments expand to (pointer, length) in declaration order: the Blood side is
 * enqueue_embeds(h, tokens: [u32], max_new, pad_id, blob: [u8], blob_len) -> C receives
 * (h, tokens_ptr, tokens_len, max_new, pad_id, blob_ptr, blob_len, blob_len2). */
int bb_m89_enqueue_embeds(uint64_t h, const uint32_t* tokens, uint64_t n, uint64_t max_new, uint64_t pad_id,
                          const uint8_t* blob, uint64_t blob_len, uint64_t blob_len2) {
    (void)h; (void)blob_len2;
    if (!g_enqueue_embeds || !g_last || !tokens || !blob || n < 1 || n > 66661 || blob_len < 20) return -1;
    int32_t buf[66661];
    for (uint64_t i = 0; i < n; ++i) buf[i] = (int32_t)tokens[i];
    return g_enqueue_embeds(g_last, buf, (int)n, (int32_t)pad_id, blob, (int64_t)blob_len, (int)max_new);
}

/* The current request's owned blob, byte-exact, partial with an exact *got. */
/* Blood: embeds_of(h, mut out: [u8], cap, mut got: [u64]) -> C (h, out_ptr, out_cap, cap, got_ptr, got_len). */
int bb_m89_embeds_of(uint64_t h, uint8_t* out, uint64_t out_cap, uint64_t cap, uint64_t* got, uint64_t got_len) {
    (void)h; (void)cap; (void)got_len;
    if (!g_embeds_of || !g_last || !got) return -1;
    int64_t g = 0;
    int rc = g_embeds_of(g_last, out, (int64_t)out_cap, &g);
    *got = (uint64_t)g;
    return rc;
}

/* The inbox's injection layout: per record 7 int64 {run_start, run_len, rows, nx, ny, embd, offset}. */
/* Blood: geni_layout(h, mut out: [u64], cap, mut n: [u64]) -> C (h, out_ptr, out_cap, cap, n_ptr, n_len). */
int bb_m89_geni_layout(uint64_t h, int64_t* out, uint64_t out_cap, uint64_t cap, uint64_t* n, uint64_t n_len) {
    (void)h; (void)cap; (void)n_len;
    if (!g_geni_layout || !g_last || !out || !n) return -1;
    int nn = 0;
    int rc = g_geni_layout(g_last, out, (int)out_cap, &nn);
    *n = (uint64_t)nn;
    return rc;
}