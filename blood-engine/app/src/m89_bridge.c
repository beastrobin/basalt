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
typedef int (*fn_spec_stats_of)(bb88_bridge*, int64_t*, int);   /* M99: the length-checked draft-counter getter */
typedef int (*fn_prefill_stats_of)(bb88_bridge*, int64_t*, int); /* M101: the length-checked prompt-read-plan getter */
typedef int (*fn_generic_probe)(const char*, char*, int, int64_t*, int64_t*, int64_t*, int, char*, int); /* M104 */
typedef int (*fn_adapter_names)(char*, int);                                                     /* M104 */
typedef int (*fn_release)(bb88_bridge*);

static HMODULE g_m89_mod = NULL;
static fn_abi_info g_abi_info = NULL;
static fn_open_mock g_open_mock = NULL;
static fn_open_real g_open_real = NULL;
static fn_enqueue g_enqueue = NULL;
static fn_poll g_poll = NULL;
static fn_cancel g_cancel = NULL;
static fn_stats_of g_stats_of = NULL;
static fn_spec_stats_of g_spec_stats_of = NULL;   /* M99: the length-checked draft-counter getter */
static fn_prefill_stats_of g_prefill_stats_of = NULL;   /* M101: the length-checked prompt-read-plan getter */
static fn_generic_probe g_generic_probe = NULL;   /* M104: the generic architecture probe (optional) */
static fn_adapter_names g_adapter_names = NULL;   /* M104: the registered adapter names (optional) */
static fn_release g_release = NULL;
static bb88_bridge* g_last = NULL;   /* the serial single-bridge handle (the DLL itself enforces one) */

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
static int read_pin(void) {
    const char* uuid=getenv("BLOOD_GPU_UUID"), *pci=getenv("BLOOD_GPU_PCI"), *idx=getenv("BLOOD_GPU_INDEX");
    const char* auth=getenv("BLOOD_BB88_REAL_AUTH"), *mask=getenv("CUDA_VISIBLE_DEVICES");
    if (!auth || strcmp(auth,"1") || !uuid || strlen(uuid)!=40 || strncmp(uuid,"GPU-",4) ||
        !pci || strlen(pci)!=16 || !idx || !idx[0] || strlen(idx)>4 || !mask || strcmp(mask,uuid)) return 0;
    uint64_t n=0; for (const char* p=idx;*p;++p) { if (*p<'0'||*p>'9') return 0; n=n*10+(uint64_t)(*p-'0'); }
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
        (real == 0 && (!mask || strcmp(mask,"-1") != 0))) return -5;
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
    g_enqueue = (fn_enqueue)GetProcAddress(mod, "bb88_enqueue");
    g_poll = (fn_poll)GetProcAddress(mod, "bb88_poll");
    g_cancel = (fn_cancel)GetProcAddress(mod, "bb88_cancel");
    g_stats_of = (fn_stats_of)GetProcAddress(mod, "bb88_stats_of");
    g_spec_stats_of = (fn_spec_stats_of)GetProcAddress(mod, "bb88_spec_stats_of");
    g_prefill_stats_of = (fn_prefill_stats_of)GetProcAddress(mod, "bb88_prefill_stats_of");
    g_generic_probe = (fn_generic_probe)GetProcAddress(mod, "bb88_generic_probe");       /* M104: optional */
    g_adapter_names = (fn_adapter_names)GetProcAddress(mod, "bb88_adapter_names");       /* M104: optional */
    g_release = (fn_release)GetProcAddress(mod, "bb88_release");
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
int bb_m89_open_real(const uint8_t* pack, uint64_t pack_len, int64_t max_context, int64_t max_new_cap,
                     uint64_t idle_min_free_mib, uint64_t spec, int64_t prefill_chunk, uint64_t expert_cache) {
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
    /* M90: the explicit expert-cache override. Upstream semantics (verified in the pinned source,
     * adapter.hpp:104 + expert_tier.cpp:161): expert_cache is the TOTAL VRAM expert-slot count over
     * all layers; 0 (the default Blood passes) = the upstream adaptive sizing from free memory.
     * BLOOD_M89_EXPERT_CACHE=<n> (n > 0) replaces the 0 with a fixed slot count.
     * Unset or non-positive preserves the upstream adaptive default. */
    {
        const char* ec = getenv("BLOOD_M89_EXPERT_CACHE");
        if (ec && ec[0]) {
            char* end = NULL;
            const long v = strtol(ec, &end, 10);
            if (end && end != ec && *end == 0 && v > 0 && v <= 1000000) lim.expert_cache = (int)v;
        }
    }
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
    const int rc = g_open_real(pack_buf, &lim, &b);
    g_last = (rc == 0) ? b : NULL;
    return rc;
}

uint64_t bb_m89_handle(void) {
    return (uint64_t)(uintptr_t)g_last;
}

/* A request: the prompt PRE-TOKENIZED + its budget. n comes from the array length. */
int bb_m89_enqueue(uint64_t h, const uint32_t* tokens, uint64_t n, uint64_t max_new) {
    // M96: the raw fixture arm enqueues the whole official prompt in one call - the 64k prefill is
    // 66617 tokens (before + 4 nonces + body*4 + after), under the bridge's 66661 fixture context
    // cap. The stack buffer and the n ceiling follow that cap (was 65536, which refused the 64k).
    if (!g_enqueue || !g_last || !tokens || n < 1 || n > 66661) return -1;
    int32_t buf[66661];
    for (uint64_t i = 0; i < n; ++i) buf[i] = (int32_t)tokens[i];
    return g_enqueue(g_last, buf, (int)n, (int)max_new);
}

/* Drain up to cap token events (non-blocking). Returns n + state * 1000000 (n < 1000000). */
int bb_m89_poll(uint64_t h, uint32_t* out, uint64_t cap) {
    if (!g_poll || !g_last || !out || cap < 1 || cap > 65536) return -1;
    int32_t buf[65536];
    int n = 0, state = -1;
    const int rc = g_poll(g_last, buf, (int)cap, &n, &state, NULL, 0);
    if (rc != 0) return rc;
    for (int i = 0; i < n; ++i) out[i] = (uint32_t)buf[i];
    return n + state * 1000000;
}

/* The bridge's failure reason (empty when none), truncated to the buffer. */
int bb_m89_err(uint64_t h, char* out, uint64_t cap) {
    if (!g_poll || !g_last || !out || cap < 1) return -1;
    char buf[512] = {0};
    int32_t scratch[1] = {0};
    int n = 0, state = -1;
    /* cap 0: the drain takes nothing (the ring stays intact); only the reason is read. */
    const int rc = g_poll(g_last, scratch, 0, &n, &state, buf, (int)sizeof buf);
    if (rc != 0) return rc;
    const int copy = (int)strlen(buf);
    const uint64_t lim = copy < cap - 1 ? (uint64_t)copy : cap - 1;
    memcpy(out, buf, (size_t)lim);
    out[lim] = 0;
    return (int)lim;
}

int bb_m89_cancel(uint64_t h) {
    if (!g_cancel || !g_last) return -1;
    return g_cancel(g_last);
}

/* The six counters (requests, resets, prompt_tokens, emitted, cancelled, ring_drops). The DLL writes
 * EXACTLY 48 bytes (the old 6-int64 ABI); Blood's 6-u64 buffer is never overrun. */
int bb_m89_stats(uint64_t h, uint64_t* out) {
    if (!g_stats_of || !g_last || !out) return -1;
    return g_stats_of(g_last, out);
}

/* M99: the speculative draft counters (draft_offered, draft_accepted, spec_windows, draft_width_sum), length-checked.
 * cap = the caller's out buffer's int64 slots (Blood's [u64] len). The DLL refuses (BB88_RC_LIMIT=5,
 * writing nothing) when cap < 4, so a short/old buffer is never overrun. Cumulative over the bridge's
 * lifetime; 0 when the speculative mode is off. */
int bb_m89_spec_stats(uint64_t h, int64_t* out, uint64_t cap) {
    if (!g_spec_stats_of || !g_last || !out) return -1;
    if (cap > 1000000u) cap = 1000000u;   /* bound the cast; the DLL only needs >= 4 */
    return g_spec_stats_of(g_last, out, (int)cap);
}

/* M101: the prompt-read plan's counters (prefill_calls cumulative, prefill_chunk the last request's
 * plan chunk size), length-checked. cap = the caller's out buffer's int64 slots (Blood's [u64] len).
 * The DLL refuses (BB88_RC_LIMIT=5, writing nothing) when cap < 2, so a short/old buffer is never
 * overrun. prefill_calls = 1 per request for the large read, ceil((n-1)/prefill_chunk) for the fixed. */
int bb_m89_prefill_stats(uint64_t h, int64_t* out, uint64_t cap) {
    if (!g_prefill_stats_of || !g_last || !out) return -1;
    if (cap > 1000000u) cap = 1000000u;   /* bound the cast; the DLL only needs >= 2 */
    return g_prefill_stats_of(g_last, out, (int)cap);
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
    if (!g_release || !g_last) return -1;
    const int rc = g_release(g_last);
    g_last = NULL;
    return rc;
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