/* Native Basalt v0.12 session bridge C ABI. Mock mode emits deterministic host-only
 * tokens, not actual inference. Real mode requires explicitly configured device
 * UUID, PCI and host index, exact external authorization and mask, idle
 * checks, and a single resident engine session. The bounded mailbox supports
 * one request, cooperative cancellation, token polling and joined release.
 * This native boundary is not a Blood memory-safety sandbox.
 */
#ifndef BB88_ABI_HPP
#define BB88_ABI_HPP

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BB88_ABI_VERSION 1

enum {
    BB88_RC_OK = 0,
    BB88_RC_ERR = 1,          /* a real failure: the engine's exit code, or a setup failure named in err */
    BB88_RC_BUSY = 2,         /* the serial session already has a request in flight (or is still loading) */
    BB88_RC_LIMIT = 5,        /* limits refused: max_context > 4096, bad prompt/budget, missing/mismatched device identity */
    BB88_RC_GPU_BUSY = 3,     /* guard: the card is not idle (free < idle_min_free_mib) and force was not given */
    BB88_RC_GUARD = 4,        /* guard: the card is not the one named (uuid/PCI mismatch, or index not present) */
};

enum {
    BB88_MODE_CPU_MOCK = 0,   /* host-only: real dispatch/hook/Engine/Session/reset, synthetic prefill+decode */
    BB88_MODE_REAL = 1,       /* the GPU: the bb87 chain with o.serve = true, the real session loop */
};

enum {
    BB88_STATE_LOADING = 0,   /* the worker is loading (the pack's weights in REAL mode) */
    BB88_STATE_IDLE = 1,      /* the session is ready; enqueue accepted */
    BB88_STATE_RUNNING = 2,   /* a request is in flight */
    BB88_STATE_DONE = 3,      /* the last request finished (length or eos) */
    BB88_STATE_CANCELLED = 4, /* the last request was cancelled */
    BB88_STATE_FAILED = 5,    /* the bridge or the engine failed; err names it */
};

/* M91R: the guard proof bundle. WDDM can omit the caller's OWN compute context from
 * nvmlDeviceGetComputeRunningProcesses (and per-pid usedGpuMemory is always
 * NVML_VALUE_NOT_AVAILABLE under WDDM - nvml.h documents it), so an empty process list with
 * used memory over the floor is NOT standalone proof of ownership: WDDM might omit a foreign
 * owner too. The empty-list exemption above the floor therefore requires this bundle, captured
 * by the shim (m5e/src/m89_bridge.c, bb_m89_load) around the LoadLibraryExW of bb88_bridge.dll
 * and handed to the DLL through bb88_limits.proof:
 *   pre  (immediately BEFORE the DLL load): the pinned card idle - used <= 32 MiB, utilization 0,
 *        zero compute processes, every NVML read's rc == 0, the external auth exactly "1",
 *        CUDA_VISIBLE_DEVICES exactly the pinned UUID;
 *   post (immediately AFTER the DLL load): used <= 2 GiB (the startup-context cap), zero foreign
 *        pids on the pinned card, the own pid on no other card, every rc == 0.
 * The native guard re-validates the bundle against its own fresh guard-time reads (own pid,
 * auth, mask, rc's) before the exemption fires; without a valid proof, used > 32 MiB fails
 * closed. An explicit owner (WDDM listing our own pid) needs no bundle. */
#define BB88_GUARD_PROOF_VERSION 1
#define BB88_GUARD_PROOF_PIDS 16
typedef struct bb88_guard_proof {
    uint64_t version;             /* BB88_GUARD_PROOF_VERSION */
    uint32_t own_pid;             /* GetCurrentProcessId at capture */
    int auth_one;                 /* external BLOOD_BB88_REAL_AUTH was exactly "1" at capture */
    int mask_uuid;                /* CUDA_VISIBLE_DEVICES was exactly the pinned UUID at capture */
    int pre_rc_all;               /* 1: every pre-load NVML read succeeded (rc == 0) */
    uint64_t pre_used_mib, pre_free_mib, pre_total_mib;
    uint64_t pre_reserved_mib;    /* M93: driver/firmware-reserved memory at pre-load (nvml v2 reserved;
                                   * v1's `used` is reserved+allocated, so the M91R guard's ~1262 MiB at
                                   * idle was this reservation, not a CUDA context). Carried for the
                                   * record; the floor gates pre_used_mib (allocated) only. */
    int pre_util;                 /* must be 0 for a valid proof */
    int pre_procs;                /* must be 0 for a valid proof */
    int post_rc_all;              /* 1: every post-load NVML read succeeded (rc == 0) */
    uint64_t post_used_mib, post_free_mib, post_total_mib;
    uint64_t post_reserved_mib;   /* M93: driver-reserved memory at post-load (record only) */
    int post_util;
    int post_procs;               /* the number of entries in post_pids */
    int post_foreign;             /* pids on the pinned card other than own_pid */
    int post_own_other;           /* own_pid appeared as a compute app on a non-pinned card */
    uint64_t post_pids[BB88_GUARD_PROOF_PIDS];   /* the exact post-load pid list (verbatim) */
} bb88_guard_proof;

/* The bridge's limits (bb88_open_real). Zero/NULL fields take the defaults noted. */
typedef struct bb88_limits {
    int64_t max_context;        /* default 4096; refused above 4096 (the ticket's ceiling) */
    int64_t max_new_cap;        /* per-request budget ceiling; default 64 */
    int gpu_index;              /* nvidia-smi/PCI order; explicit launch-configured host index; no default */
    int idle_min_free_mib;      /* default 22000: the card must hold at least this many free MiB unless force */
    int force;                  /* 1: skip the idle check only; uuid/PCI identity is still checked */
    int spec;                   /* the verify window; default 5; must be >= 2 */
    int64_t prefill_chunk;      /* default 1024 */
    int expert_cache;           /* VRAM expert-tier slots; default 0 */
    const char* expert_profile; /* .prof path; NULL: resolved by the pack's own key under the install roots */
    const char* gpu_uuid;       /* "GPU-...": the card must match it exactly */
    const char* gpu_pci;        /* "0000:XX:00.0": the card's PCI bus id must match (case-insensitive) */
    const bb88_guard_proof* proof; /* M91R: the pre/post-DLL-load bracket proof; NULL = none - the
                                    * empty-list exemption then fails closed (used > the 32 MiB
                                    * floor refuses). See bb88_guard_proof. */
} bb88_limits;
/* The bridge's counters (bb88_stats_of): requests served, session resets (one per request, the real
 * Session::reset), prompt tokens read, tokens emitted, cancels. */
typedef struct bb88_stats {
    int64_t requests;
    int64_t resets;
    int64_t prompt_tokens;
    int64_t emitted;
    int64_t cancelled;
    int64_t ring_drops;         /* always 0: the ring is bounded, the worker waits, never drops */
} bb88_stats;

typedef struct bb88_bridge bb88_bridge;

/* The boundary's identity. */
int bb88_abi_info(char* out, int cap);

/* The MOCK entry (separate from the REAL one): pure host - no pack read, no GPU parameter, no CUDA
 * call, no upstream qwen4exp symbol. The worker is the mailbox + bounded ring + synthetic tokens +
 * its own reset counter; the dispatch hook stays uninstalled. One bridge at a time (concurrent:
 * BB88_RC_BUSY). */
int bb88_open_mock(int64_t max_context, int64_t max_new_cap, bb88_bridge** out);

/* The REAL entry: the GPU arm. Requires the explicit environment authorization BLOOD_BB88_REAL_AUTH=
 * *** (BB88_RC_LIMIT without it) and BOTH gpu_uuid and gpu_pci in the limits - they must name the
 * same card. The card gate runs on the worker BEFORE any CUDA call: uuid/PCI identity (both checked),
 * UUID and PCI must match explicit launch config, idle floor (default 22000 MiB) unless force,
 * CUDA_VISIBLE_DEVICES narrowed to the chosen card via the process environment block and read back
 * (no mask = refused; apply_gpus overwriting it to another card = restored or refused), then the
 * actual CUDA device identity verified (cudaGetDeviceProperties: pci bus:dev.func + name) BEFORE the
 * actual weights load. The dispatch hook is installed only here, and the hook itself re-checks that
 * the bridge is REAL and gate-passed. */
int bb88_open_real(const char* pack_path, const bb88_limits* lim, bb88_bridge** out);

/* A request: the prompt PRE-TOKENIZED (>= 1 token, ids < 248320) + its budget (1..max_new_cap).
 * Serial: BB88_RC_BUSY while a request is in flight or the bridge is still loading.
 * n + max_new <= max_context. */
int bb88_enqueue(bb88_bridge* b, const int32_t* tokens, int n, int max_new);

/* Drain up to cap token events (non-blocking). *out_n: how many were copied; *state: the bridge state
 * after the drain; err (when err_cap > 0): the failure reason, empty when none. */
int bb88_poll(bb88_bridge* b, int32_t* out, int cap, int* out_n, int* state, char* err, int err_cap);

/* Cooperative cancel: the loop ends the request between tokens / between prefill chunks. */
int bb88_cancel(bb88_bridge* b);

/* The counters. */
int bb88_stats_of(bb88_bridge* b, bb88_stats* out);

/* Quit + join the worker (the load chain unwinds, the Engine/Session die), free the handle. */
int bb88_release(bb88_bridge* b);

/* M91R: collect a fresh NVML bracket snapshot of the pinned card into *out. Fills own_pid, the
 * external auth/mask flags, and BOTH the pre_ and post_ halves from this single read (the shim
 * calls this twice - once before and once after the DLL load - and keeps the pre half from its
 * first call, the post half from its second). Every NVML read's rc feeds *_rc_all. Returns
 * BB88_RC_OK on a complete read, BB88_RC_GUARD if NVML is unavailable. No CUDA call. */
int bb88_guard_proof_collect(bb88_guard_proof* out);

/* M91R: pure validation of a proof bundle for own_pid - 1 when the bundle is a valid empty-list
 * exemption proof (version, own pid, auth, mask, all rc's, pre-load idle, post-load self-only
 * under the 2 GiB cap), 0 otherwise. No NVML, no CUDA, no side effects. */
int bb88_guard_proof_validate(const bb88_guard_proof* p, uint32_t own_pid);

#ifdef __cplusplus
}
#endif

#endif /* BB88_ABI_HPP */