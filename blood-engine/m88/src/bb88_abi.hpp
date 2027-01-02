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
    int spec;                   /* native M170: 0 = stock no drafts; legacy default 5; positive >= 2 */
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
 * Session::reset), prompt tokens read, tokens emitted, cancels.
 *
 * M99 ABI VERSIONING: this is the OLD 6-int64 (48-byte) layout, verbatim - every frontend
 * (Blood's m89_bridge.c bb_m89_stats, the contract runner) allocates exactly these 6 u64 and
 * bb88_stats_of writes exactly 48 bytes, no more. The M99 draft counters are NOT here: they live
 * in the separate bb88_spec_stats / bb88_spec_stats_of (a length-checked getter), so an old
 * frontend's 48-byte buffer is never overrun even when the bridge runs in speculative mode. */
#define BB88_STATS_VERSION 1
typedef struct bb88_stats {
    int64_t requests;
    int64_t resets;
    int64_t prompt_tokens;
    int64_t emitted;
    int64_t cancelled;
    int64_t ring_drops;         /* always 0: the ring is bounded, the worker waits, never drops */
} bb88_stats;   /* 6 x int64 = 48 bytes: the stable old ABI */

/* M99: the native speculative mode's real draft counters (the decode_loop's own arithmetic,
 * accumulated per request across the bridge's lifetime). Read with bb88_spec_stats_of, which takes
 * the caller's buffer capacity in int64 slots and refuses (BB88_RC_LIMIT, writing nothing) when the
 * buffer holds fewer than the 4 fields - so a short/old buffer is never written past. Zero when the
 * mode is off (the default one-row greedy path). draft_offered = the sum of (window rows - 1) over
 * the spec windows (the drafts dflash2 actually proposed); draft_accepted = the sum of the accepted
 * drafts (tree_accepted, or the match count when the session did not verify a tree); spec_windows =
 * the total decode windows run (the first one-row window included, which offers/accepts 0);
 * spec_width_sum = the sum of the actual window rows (Tw) over every window, so the mean real width
 * is spec_width_sum / spec_windows and draft_offered == spec_width_sum - spec_windows exactly. */
#define BB88_SPEC_STATS_VERSION 2
#define BB88_SPEC_STATS_FIELDS 4
typedef struct bb88_spec_stats {
    int64_t draft_offered;
    int64_t draft_accepted;
    int64_t spec_windows;
    int64_t spec_width_sum;   // M100: the sum of the real window rows (Tw); mean width = / spec_windows
} bb88_spec_stats;   /* 4 x int64 = 32 bytes */

/* M101: the prompt-read plan's real counters. prefill_calls = the cumulative number of
 * Session::prefill_chunk calls over the bridge's lifetime (the plan's call count per request:
 * 1 for the opt-in large read, ceil((n-1)/prefill_chunk) for the default fixed split).
 * prefill_chunk = the chunk size (tokens per prefill_chunk call) of the LAST request's plan:
 * the whole span (n-1) for the large read, the fixed prefill_chunk otherwise. Read with
 * bb88_prefill_stats_of (length-checked, cap < 2 refuses writing nothing). */
#define BB88_PREFILL_STATS_VERSION 1
#define BB88_PREFILL_STATS_FIELDS 2
typedef struct bb88_prefill_stats {
    int64_t prefill_calls;     /* cumulative prefill_chunk calls */
    int64_t prefill_chunk;     /* the last request's plan chunk size (tokens per call) */
} bb88_prefill_stats;   /* 2 x int64 = 16 bytes */

typedef struct bb88_bridge bb88_bridge;
/* Optional Qwen4 device-worker dynamic image encode, ABI v1; synchronous,
 * idle-only native serial/TB, never mixed M164/M174/shared. Accepted calls
 * are tracked through return, even on quit; as with other opaque-handle
 * operations, the caller must not begin a new/unaccepted call during release. */
int bb88_encode_image_v1(bb88_bridge*,uint64_t version,const uint8_t* input,uint64_t n,uint8_t* out,uint64_t cap,uint64_t* got);
/* Optional opt-in native TB async image ticket. BUSY poll means pending; one
 * copied payload and one ticket only. Abandon never frees a running worker's
 * reservation before actual stock cleanup. No Session call from host. */
int bb88_image_submit_v1(bb88_bridge*,uint64_t version,const uint8_t*,uint64_t n,uint64_t cap,uint64_t* ticket);
int bb88_image_poll_v1(bb88_bridge*,uint64_t version,uint64_t ticket,uint8_t*,uint64_t cap,uint64_t* got);
int bb88_image_abandon_v1(bb88_bridge*,uint64_t version,uint64_t ticket);
/* B.28: bounded inline MP4 decode+sample owner. One video stream only; audio
 * excluded; corrupted/unsupported input refused with rc!=0. */
// Video-only result: owned device job abandoned but still running; caller must settle/reopen its own bridge.
enum { BB88_RC_VIDEO_CANCEL_PENDING=6 };
int bb88_encode_video_v1(bb88_bridge*,uint64_t,const uint8_t*,uint64_t,uint32_t,uint32_t,double,uint64_t,int32_t(*)(uint64_t),uint8_t*,uint64_t,uint64_t*,double*,uint64_t,uint64_t*);
/* Read-only NVML v2 on this bridge's verified device only. Version 1, exactly
 * six u64: total, free, used (includes reserved), driver reserved (bytes,
 * subset of used), GPU percent,
 * observed compute process count. Failure writes nothing. No resize or IDs. */
int bb88_vram_status_v1(bb88_bridge*,uint64_t version,uint64_t* out,uint64_t cap);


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
/* Optional serial Qwen4 local GGUF LoRA extension. Existing v1 limits and
 * open/enqueue ABI unchanged. UTF-8 name/path lengths explicit, copied at
 * open; no remote path, adapter options or model-generated path. */
int bb88_open_real_lora_v1(const char* pack_path,const bb88_limits* lim,const char* name,uint64_t name_n,const char* path,uint64_t path_n,bb88_bridge** out);
int bb88_enqueue_lora_v1(bb88_bridge* b,const int32_t* tokens,int n,int max_new,int choice); /* 0 base / 1 configured name */


/* A request: the prompt PRE-TOKENIZED (>= 1 token, ids < 248320) + its budget (1..max_new_cap).
 * Serial: BB88_RC_BUSY while a request is in flight or the bridge is still loading.
 * n + max_new <= max_context. */
int bb88_enqueue(bb88_bridge* b, const int32_t* tokens, int n, int max_new);

/* Drain up to cap token events (non-blocking). *out_n: how many were copied; *state: the bridge state
 * after the drain; err (when err_cap > 0): the failure reason, empty when none. */
int bb88_poll(bb88_bridge* b, int32_t* out, int cap, int* out_n, int* state, char* err, int err_cap);

/* Cooperative cancel: the loop ends the request between tokens / between prefill chunks. */
int bb88_cancel(bb88_bridge* b);

/* The counters. Writes EXACTLY the 6 int64 (48 bytes) of bb88_stats - the stable old ABI; the
 * M99 draft counters are NOT here (see bb88_spec_stats_of). */
int bb88_stats_of(bb88_bridge* b, bb88_stats* out);

/* M99/M100: the speculative draft counters, length-checked. cap = the number of int64 slots the caller's
 * out buffer holds. cap < BB88_SPEC_STATS_FIELDS (4): BB88_RC_LIMIT, writes NOTHING (an old/short
 * buffer is never overrun). cap >= 4: writes the 4 fields (32 bytes), BB88_RC_OK. Cumulative over
 * the bridge's lifetime (0 when the mode is off). */
int bb88_spec_stats_of(bb88_bridge* b, bb88_spec_stats* out, int cap);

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

/* M99: the native speculative window's reply arithmetic over the C ABI - the decode_loop's
 * accept_drafts + reply_rows + draft counters, pure (no engine state). window[0] is the anchor,
 * window[1..Tw-1] the drafts; outv[i] the pick after row i; tree_acc the session-verified accepted
 * -draft count (-1 to fall back to the leading-match count). Writes emit/eos/ends/keep/accepted.
 *
 * Input validation (BB88_RC_ERR on a bad input, writing the zero defaults, never reading past a
 * buffer): window/outv non-NULL; Tw in [1, 1+kVerifyMaxT] (257); tree_acc in [-1, Tw-1];
 * max_new >= 0; produced >= 0; eos_n >= 0; eos_ids non-NULL when eos_n > 0. The output pointers
 * are optional (NULL ones are skipped). Returns BB88_RC_OK on a computed window.
 * The CPU-side contract exercises one window's decision (including the eos and max_new boundaries)
 * and the refusals without a GPU or a Session. */
int bb88_spec_reply(const int32_t* window, const int32_t* outv, int Tw, int tree_acc,
                    int64_t produced, int64_t max_new, const int64_t* eos_ids, int eos_n,
                    int* emit_out, int* eos_out, int* ends_out, int* keep_out, int* accepted_out);

/* B27-SpecReplyOwner: the spec-reply decision witness, length-checked. cap = the caller's out
 * buffer's int64 slots. cap < 3: BB88_RC_LIMIT, writes NOTHING. cap >= 3: writes
 * [version=1, last_src, blood_windows] - last_src = the LAST request's last window's decision
 * source (0 = the native default, 1 = the Blood m330 export's decision consumed, 2 = the native
 * fallback: the opt-in BLOOD_M330_SPEC_REPLY=1 is on but the Blood decision was unavailable or not
 * exactly the M99 arithmetic), blood_windows = the cumulative count of windows whose decision came
 * from the Blood export. */
int bb88_spec_reply_of(bb88_bridge* b, int64_t* out, int cap);

/* M101: the prompt-read plan, pure. A prompt of n tokens reads the span [0, n-1) (the last token
 * feeds the first decode window). large_read (the opt-in BLOOD_BB88_PREFILL_MODE=*** one
 * Session::prefill_chunk call for the whole span - the stock solo read's shape, read_to with
 * gridded=false -> grid=0 -> end=text_end; prefill_chunk internally splits it into the prompt
 * path's own GPU sub-chunks with one setup/loan): *calls_out = 1, *chunk_out = n-1. Otherwise the
 * default fixed split: *calls_out = ceil((n-1)/chunk), *chunk_out = chunk. n <= 1 (no span):
 * *calls_out = 0. BB88_RC_ERR on n < 0 or (fixed mode and chunk <= 0). The mailbox loop drives its
 * prefill from this plan; the CPU contract checks the old-vs-new split, the long inputs and the
 * error cases without a GPU. */
int bb88_prefill_plan(int64_t n, int64_t chunk, int large_read,
                      int64_t* calls_out, int64_t* chunk_out);

/* M104: the generic architecture dispatch + metadata probe. bb88_adapter_names writes the registered
 * adapter names comma-separated (cap = the out buffer's bytes; BB88_RC_ERR when they do not fit, never
 * truncated); returns the count when out is null. bb88_generic_probe reads a pack's own
 * general.architecture, finds + validates + describes its registered adapter, and resolves the
 * adapter's stop-token names to IDs from the pack's vocabulary. Writes *arch_out (the arch), *n_vocab_out
 * and *context_out (the model's REAL geometry), and up to eos_cap resolved stop-token IDs into eos_out
 * (-1-filled). BB88_RC_ERR on a missing/unparseable pack, an unregistered architecture, a failed
 * validation, or a vocabulary that does not name the stop tokens (the reason in err_out). Pure host:
 * no CUDA, no session. */
int bb88_adapter_names(char* out, int cap);
int bb88_generic_probe(const char* pack_path, char* arch_out, int arch_cap,
                       int64_t* n_vocab_out, int64_t* context_out,
                       int64_t* eos_out, int eos_cap, char* err_out, int err_cap);

/* M101: the prompt-read counters, length-checked. cap = the caller's out buffer's int64 slots.
 * cap < BB88_PREFILL_STATS_FIELDS (2): BB88_RC_LIMIT, writes NOTHING. cap >= 2: writes the 2 fields
 * (16 bytes), BB88_RC_OK. prefill_calls is cumulative over the bridge's lifetime; prefill_chunk is
 * the last request's plan chunk size. */
int bb88_prefill_stats_of(bb88_bridge* b, bb88_prefill_stats* out, int cap);

#ifdef __cplusplus
}
#endif

#endif /* BB88_ABI_HPP */