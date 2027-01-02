// m88/src/bb88_bridge.cpp - the persistent native bridge: the model loads once, requests flow through a
// mailbox, the session lives on the worker (device-owning) thread inside the run_engine call.
//
// The M88 hook (m86/patch_v012.py) adds to the pinned dispatch.cpp (load/dispatch.cpp):
// after upstream built the serve::Context (lines 154-230), under the explicit Blood opt-in (the hook
// pointer installed below), it calls this module's serve_dispatch INSTEAD of serve::run(context). The
// fallback (hook unset) is upstream's, byte for byte. The hook makes the real serve::Engine
// (serve/engine.hpp:155) + serve::Session (serve/session.cpp:28) over that context - the context's
// members reference the startup objects the load phase owns, which outlive the call (runtime_figures.hpp:
// "All engine objects belong to startup and outlive run()") - and runs the mailbox loop on this thread.
//
// Two modes, two separate entries (the mock never touches the real path):
//   bb88_open_mock -> BB88_MODE_CPU_MOCK (0) - PURE HOST: no pack read, no GPU parameter, no CUDA
//     call, no upstream qwen4exp symbol. bb88_worker_mock: the mailbox, the bounded ring, its own
//     reset counter and the synthetic tokens (tok = (1000 + prompt[0]*131 + step*17) % 240000, paced
//     5 ms/token so the cancel test has tokens in flight). The dispatch hook stays uninstalled;
//     generate::dispatch is never called.
//   bb88_open_real -> BB88_MODE_REAL (1) - the GPU arm. The card gate runs on the worker BEFORE any
//     CUDA call: NVML guard (uuid/PCI identity, idle floor default 22000 MiB, no implicit default card
//     card even when named, fail closed rc 3/4/5) -> CUDA_VISIBLE_DEVICES narrowed to the chosen card
//     via SetEnvironmentVariableA (the process environment block - cudart reads it at the process's
//     first CUDA call and never re-reads it; upstream apply_gpus uses _putenv, the CRT copy) and read
//     back (no mask = refused) -> upstream's own apply_gpus (same value) -> the expert profile the
//     pack's key names (serve REFUSES a start without one, engine_run.cpp:132) -> Options ->
//     register_builtin_models() (the upstream composition root) -> run_engine
//     (load/engine_run.cpp:28): the load chain once, then dispatch -> the hook (REAL + gate-passed
//     only) -> Engine::init + Session + prepare + the real loop: each request Session::reset (the
//     upstream reset logic, serve/session.cpp:41), the prompt read in prefill_chunk parts
//     (session.cpp:800), end_prompt, then one-row decode windows (session.cpp:190, sampling null =
//     greedy) emitting each token into the bounded ring until the budget or the pack's eos.
#include "bb88_abi.hpp"
#if defined(BLOOD_B3_OWNER_TRACE) && BLOOD_B3_OWNER_TRACE
#include <cstdint>
namespace basalt::core::sol_slot_kv { uint64_t calls(); }
namespace basalt::core::b3conv { uint64_t calls(); }
namespace basalt::core::m312 { uint64_t calls(); }
#endif
#include "tb_text_prefill.hpp"
#include "bb88_dynamic_image.hpp"
#include "bb88_video_device.hpp"
#include "generic_draft_pack.hpp"
#include "glm_chat_limits.hpp"
#include "flashnext_native.hpp"
#include "inkling_start_limits.hpp"
#include "inkling_real_native.hpp"
#include "ds41_native.hpp"
#include "models/deepseek41/session_internal.hpp"
// The native candidate requires model_glm5next; match its unconditional private
// MF8 definition while including its inline CacheDims::n_pools definition.
#pragma push_macro("BLOOD_MF8_GLM5NEXT_SESSION")
#ifndef BLOOD_MF8_GLM5NEXT_SESSION
#define BLOOD_MF8_GLM5NEXT_SESSION
#endif
#include "models/glm5next/session.hpp"
#pragma pop_macro("BLOOD_MF8_GLM5NEXT_SESSION")
#include "basalt/platform/memory.hpp"
#include "serial_lora.hpp"
#include "serial_lora_gguf.hpp"
#include "basalt/core/mf26_mistral5_draft_chain.hpp"
#include "basalt/core/mf27_gemma4_draft_planning.hpp"
#include "basalt/core/mf39_mistral5_work_layout_batch_scratch_prompt_routing.hpp"
#include "basalt/core/mf40_gemma4_session_batch_adapter_planning.hpp"
#include "basalt/core/m306_blood_restore.hpp"
#include "basalt/core/m315_blood_direct_load.hpp"
#include "basalt/core/m316_blood_merge_table.hpp"
#include "basalt/core/m317_blood_vocab_unspell.hpp"
#include "basalt/core/m318_blood_direct_read.hpp"
#include "basalt/core/m319_blood_loader_read.hpp"
#include "basalt/core/m320_blood_loader_file_open.hpp"
#include "basalt/core/m321_blood_loader_staging.hpp"
#include "basalt/core/m322_blood_filedreads_consumer.hpp"
#include "basalt/core/m323_blood_loader_task_dispatch.hpp"
#include "basalt/core/m324_blood_merges_parse.hpp"
#include "basalt/core/m325_blood_staged_batch.hpp"
#include "basalt/core/sol_filereads_buffered.hpp"
#include "basalt/core/m330_blood_spec_reply.hpp"

#include "models/qwen4exp/adapter.hpp"               // run_engine (src/models/qwen4exp/adapter.hpp:13)
#include "models/qwen4exp/load/context.hpp"          // generate::Context (the load phase's view)
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include <algorithm>
#include <cmath>   // M173/M158: std::isfinite on the GENI rows
#include <numeric>                    // M118: std::accumulate (the verify total)
#include "basalt/models/qwen4exp/decode/layout.hpp"  // ModelGeometry
// M219: the load-path Blood call counters (read-only runtime debug for the real-load A/B).
#include "basalt/core/m204_blood_json.hpp"
#include "basalt/core/m203_blood_pack.hpp"
#include "basalt/core/m210_blood_plan.hpp"
#include "basalt/core/m213_blood_task.hpp"
#include "basalt/core/m216_blood_dispatch.hpp"
#include "basalt/core/m197_blood_experts.hpp"
#include "basalt/core/m200_blood_muse.hpp"
#include "basalt/core/m218_blood_kv.hpp"      // M222: the KV floor policy call counter
#include "basalt/core/m222_blood_conv.hpp"      // M222: the conversation boundary call counter
#include "basalt/core/m220_blood_kv_admission.hpp"   // M242: the KV admission policy call counter
#include "basalt/core/m225_blood_elastic.hpp"        // M242: the ElasticArray policy call counter
#include "basalt/core/m228_blood_pool.hpp"           // M242: the conversation pool policy call counter
#include "basalt/core/m248_blood_kv_admission.hpp"    // M254: the host admission (floor/preempt/shortfall) call counter
#include "basalt/core/astra_round_begin_host.hpp"   // Astra P0 (M325): the round_begin phased host scheduling call counter
#include "basalt/core/m230_blood_ram.hpp"          // M254 TK tier: the expert cache RAM tier policy call counter
#include "basalt/core/m233_blood_tier.hpp"         // M254 TK tier: the expert cache host replacement/admission policy call counter
#include "basalt/core/m236_blood_tier_budget.hpp" // M259 TK tier batch 2: the expert tiers placement/RAM budget policy call counter
#include "basalt/core/m237_blood_bus_peer.hpp"   // M259 TK tier batch 2: the dual-card bus split/peer placement policy call counter
#include "basalt/core/m241_blood_peer_block.hpp" // M259 TK tier batch 2: the peer block sizing policy call counter
#include "basalt/core/m243_blood_peer_promo.hpp"  // M262 TK tier batch 3: the peer promotion policy call counter
#include "basalt/core/m245_blood_slot_capacity.hpp" // M262 TK tier batch 3: the slot/home capacity sizing policy call counter
#include "basalt/core/m247_blood_tier_rest.hpp"    // M262 TK tier batch 3: the remaining non-CUDA tier policy call counter
#include "basalt/core/m249_blood_ctx_policy.hpp"     // M265 DeepSeek41 batch: the deepseek41 context policy call counter
#include "basalt/core/m253_blood_prefill_plan.hpp" // M265 DeepSeek41 batch: the deepseek41 prefill plan call counter
#include "basalt/core/m258_blood_qwen4_peer_balance.hpp"  // M266 Qwen4exp model-side: the prefill peer-balance call counter
#include "basalt/core/m261_blood_qwen4_grouped_plan.hpp"  // M266 Qwen4exp model-side: the prefill grouped-plan call counter
#include "basalt/core/m264_blood_qwen4_stage_plan.hpp"    // M269 Qwen4exp model-side: the staging/MMQ/STQ/scratch-sizing call counter
#include "basalt/core/m267_blood_qwen4_decode_kv.hpp"     // M269 Qwen4exp model-side: the decode KV capacity/slot/window/stride call counter
#include "basalt/core/m272_blood_prefill_ahead_handoff.hpp" // M276 Qwen4exp prefill: the ahead/handoff host-decision call counter
namespace basalt::core { namespace m193 { uint64_t call_count(); } }   // M219: defined in weights.cpp
#include "basalt/models/qwen4exp/shape.hpp"          // kA3bShape, shape_of
#include "basalt/program/gpu_select.hpp"             // GpuCard, GpuMode, visible_gpus, apply_gpus
#include "basalt/model/multi_gpu.hpp"                // GpuCards
#include "basalt/model/adapter.hpp"                  // M104: the generic ModelAdapter/ModelSession route
#include "basalt/core/model_file.hpp"                // ModelFile, model_sources, hc_fp8_read
#include "basalt/core/decode_host_timing.hpp"        // M118: DecodeHostTiming (the stock per-request host-timing counters)
#include "basalt/artifact/gguf_reader.hpp"           // GgufFile (the pack's eos)
#include "models/qwen4exp/meta.hpp"                  // geometry_from_meta
#include "models/qwen4exp/cli/options.hpp"           // cli::profile_key
#include "models/qwen4exp/serve/engine.hpp"          // serve::Engine, serve::Context
#include "models/qwen4exp/serve/session.hpp"         // serve::Session
#include "program/serve/preempt_policy.hpp"          // M336: the stock preempt_order / RunningSlotCandidate (session_swap.cpp preempt_for)
#include "basalt/core/conversation_cache.hpp"        // M336: ConversationKv (the swap buffer's full definition; adapter.hpp only forward-declares it)
#include "basalt/core/checkpoint_transfer.hpp"       // M336: running_copy_out / running_copy_in (the full running state's regions, session_swap.cpp:41/113)
#include "basalt/core/weights.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/spec/draft_policy.hpp"             // M100: DraftPolicy (the adaptive verify-width policy)
#include "basalt/models/qwen4exp/decode/dmtp.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/model/stage_tuner.hpp"
#include "basalt/platform/file.hpp"                  // install_root, file_size
#include "basalt/platform/dynlib.hpp"                // DynLib::open_nvml
#include "basalt/models/builtin.hpp"                 // register_builtin_models (the composition root)
#include <nvml.h>
#include "bb88_vram_status.hpp"
#include <windows.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace qwen = basalt::models::qwen4exp;
namespace bp = basalt::program;
namespace qserve = qwen::serve;

// The hook the patched dispatch.cpp calls (load/dispatch.cpp, the M88 patch). Null: upstream's
// serve::run. bb88_open installs it before the worker starts. M115: the pointer's DEFINITION now lives
// in dispatch.cpp (= nullptr, model_qwen4exp.lib), so the stock `basalt` CLI - which links that lib but
// not this DLL - resolves the symbol too (null -> the stock serve::run path). Here it is only an
// extern declaration; bb88_open_real assigns &bb88_serve_hook over the dispatch.cpp definition.
namespace basalt::models::qwen4exp::bb88_hook {
extern int (*serve_dispatch)(qserve::Context&);
}

// ---------------------------------------------------------------- the bridge

static const int kRingCap = 4096;          // the bounded token-event ring (the ticket's context ceiling)
// M96: the official-fixture arm needs a bounded context override (the 64k prefill body is scaled
// x4 to 66588 tokens, + before/after/nonce + generation + margin = 66661) and a per-request budget
// above the ring (struct decode generates 8192 tokens; the ring CYCLES - the worker waits for room
// and Blood drains - so a budget larger than kRingCap is fine). Normal chat still passes
// max_context 4096 / max_new_cap 256; only the fixture arm raises them, up to these bounded caps.
static const int64_t kFixtureContextCap = 66661;
static const int64_t kMaxNewCapCap = 65536;
static const int64_t kVocab = 248320;      // the pack's vocabulary (token_embd.weight rows)

// M93: bounded phase diagnostics (see bb88_mailbox_loop). The first request logs its full phase
// trace; the total line count is capped so the log stays bounded.
static std::atomic<long long> g_m93_phase_lines{0};
static const long long kM93PhaseCap = 512;

// M173/M158: one GENI embeddings record (the stock blob's per-image header + its floats' home in the
// owned blob): rows = the merged-token count, nx/ny = the grid, embd = the row width, fnv = the
// fnv1a over the record's floats, offset = the record's start in the blob.
struct bb88_geni_rec {
    int32_t rows = 0, nx = 0, ny = 0, embd = 0;
    uint64_t fnv = 0;
    int64_t offset = 0;
};

struct bb88_request {
    std::vector<int32_t> tokens;
    int max_new = 0;
    // B27-PrefillOwner/B27-plan-bind: the Blood-submitted prompt-read plan (M101's shape, computed by
    // the serial lane's Blood owner). The typed bb88_enqueue_with_plan binds it to the request inside
    // bb88_enqueue's own admission critical section (the legacy bb88_prefill_plan_submit + enqueue
    // pairing rides the bridge's global plan_pending_* slot instead). The mailbox loop adopts it at
    // dequeue; an empty plan (the default, opt-in off) leaves the native bb88_prefill_plan
    // computation in charge, byte-identical.
    bool plan_valid = false;
    int64_t plan_calls = 0;      // the plan's prefill_chunk call count
    int64_t plan_chunk = 0;      // the plan's chunk size (the whole span for the large read)
    int plan_large = 0;          // the plan's large-read flag (the BLOOD_BB88_PREFILL_MODE mirror)
    int lora_choice = -1; // old ABI is not a named adapter request
    // M173/M158: the GENI embeddings inbox carried with the request (empty for a bare bb88_enqueue -
    // the default path is untouched). Owned by the request; the worker moves it into the bridge.
    std::vector<uint8_t> geni_blob;         // the whole GENI blob, owned
    std::vector<bb88_geni_rec> geni_recs;   // per record
    std::vector<int64_t> geni_runs;         // each image_pad run's length, in order
    std::vector<int64_t> geni_run_starts;   // each run's start position in the token stream
    int32_t geni_pad = -1;                  // the image_pad token id
    uint64_t geni_seq = 0;                  // marks the requests apart
};

struct bb88_bridge {
    basalt::bridge::serial_lora::Config lora;
    basalt::bridge::serial_lora::Registry lora_registry;
    bool lora_enabled=false;
    // limits (filled at open, defaulted there)
    int64_t max_context = 4096;
    int64_t max_new_cap = 64;
    int mode = BB88_MODE_CPU_MOCK;
    // M139: the shared-engine lifecycle role. 0 = none (today's behavior, byte-identical),
    // 1 = the keep-alive server (its worker - and on the REAL arm the Engine with its weights -
    // survives the bridge's release), 2 = a proxy (no worker of its own; every op forwards to
    // the keep-alive server).
    bool inkling_profile = false; // dedicated, externally approved serial profile
    bool flash_next_profile = false; // dedicated, externally approved serial profile
    bool ds41_real_profile = false; // dedicated operator-approved serial configuration
    int shared_role = 0;
    bb88_bridge* shared_proxy_to = nullptr;
    int64_t prefill_chunk = 1024;
    // M101: the opt-in large logical prompt read (BLOOD_BB88_PREFILL_MODE=*** 0 = the default
    // fixed split (ceil((n-1)/prefill_chunk) prefill_chunk calls of prefill_chunk tokens); 1 = the
    // stock solo read's shape - ONE prefill_chunk call for the whole span [0, n-1) (read_to with
    // gridded=false -> grid=0 -> end=text_end), which prefill_chunk internally splits into the
    // prompt path's own GPU sub-chunks (want <= o.prefill_chunk when loaned) with one setup/loan/
    // allocation instead of one per 1024. The greedy/spec defaults are unchanged.
    int prefill_large = 0;
    std::vector<int64_t> eos_ids;   // exact adapter stop IDs, resolved from the pack's tokenizer/vocab.json
    // M104: the per-bridge authoritative vocabulary bound. kVocab (248320) for the mock/Qwen arm; the
    // generic route sets it to desc.n_vocab before READY. bb88_enqueue validates prompt ids against THIS,
    // read under the lock after the state check so the worker's pre-READY write is visible.
    int64_t vocab = kVocab;
    std::string pack;
    // M99: the opt-in native speculative mode. spec_mode 0 (default) = the one-row greedy decode
    // windows; 1 = the native dflash2 speculative path (REAL: draft_begin/draft_end/decode_window +
    // decode_kept over the real session; MOCK: synthetic drafts + controlled acceptance over the
    // same reply arithmetic). spec_width = the verify window's draft count (the Options.spec).
    int spec_mode = 0;
    int spec_width = 5;
    // Published before IDLE; unrelated architectures and greedy stay None.
    basalt::bridge::generic_draft::Family generic_draft = basalt::bridge::generic_draft::Family::None;
    int generic_draft_cap = 0;
    // M100: the opt-in adaptive verify width (BLOOD_BB88_ADAPTIVE=1, on top of spec_mode=1). 0 = the
    // M99 fixed width (every spec window verifies spec_width-1 drafts); 1 = the upstream DraftPolicy
    // picks each window's width from the drafts' stated chances (the stock decode_loop's adaptive
    // mechanism), trimming the offered drafts toward the stock's. The greedy default and the M99
    // fixed path are unchanged.
    int adaptive = 0;
    // M114: the verifier's stream (cs_, a cudaStreamNonBlocking stream created at verify/lifecycle.cpp:507),
    // captured at the qwen4exp open from session.batch_stream() (= e_.ver.stream()). The launch/sync
    // diagnostic's CUDA events are recorded on THIS stream, not the legacy default: cs_/sh_cs_ are
    // non-blocking, so legacy default-stream (0) events do not bracket the verifier's device work.
    cudaStream_t m113_cs = nullptr;

    // the mailbox
    std::mutex m;
    std::condition_variable cv;
    std::atomic<int> state{BB88_STATE_LOADING};
    std::atomic<int> quit{0};
    std::atomic<int> cancel{0};
    std::atomic<bool> hook_reached{false};   // dispatch reached the hook (the load chain got through)
    bb88_request pending;
    bool pending_ready = false;
    bb88_dynamic_image::Box vision_box;
    uint64_t vision_async_id=0, vision_async_next=0; // one ticket, under the admission mutex
    bool video_preparing=false; // at most one bounded CPU child per owner, under m
    int dynamic_host_calls=0; // accepted synchronous caller lifetime, under m
    std::atomic<bool> dynamic_image_ready{false}; // published by the actual Qwen4 device worker only
    int64_t dynamic_serial_hold=0; // conservative prior committed prompt/decode positions
    // M173/M158: the GENI embeddings inbox - the current (last accepted embeds) request's owned blob and
    // its parsed records/runs. bb88_enqueue_embeds replaces it per request (the serial mailbox holds
    // one request); a bare bb88_enqueue leaves the last embeds request's inbox in place (the
    // readback stays available). geni_run_starts/geni_embd feed the REAL arm's prefill injection
    // (PrefillImageSpans at each record's run) and bb88_geni_layout. The M170 tb lane's per-slot
    // prefill rides the same bridge-level inbox (the per-slot request inbox is the labelled next
    // increment).
    std::vector<uint8_t> geni_blob;
    std::vector<bb88_geni_rec> geni_recs;
    std::vector<int64_t> geni_runs;
    std::vector<int64_t> geni_run_starts;
    int32_t geni_pad = -1;
    uint64_t geni_seq = 0;
    int64_t geni_embd = 0;

    // the bounded token ring (worker pushes, bb88_poll drains)
    int32_t ring[kRingCap];
    int ring_head = 0, ring_count = 0;

    std::string err;
    std::string stderr_text;        // the engine's log when REAL mode pipes it (the load-phase timings)
    std::atomic<bool> guard_passed{false};   // REAL only: the card gate passed (uuid/PCI, idle, mask read back)
    bb88_vram::Pin vram_pin; // immutable after guard_passed release publication
    // M91R: the pre/post-DLL-load bracket proof handed in through bb88_limits.proof (deep-copied
    // at open_real on the calling thread - the worker reads it asynchronously). has_proof = 0:
    // the empty-list exemption above the 32 MiB floor fails closed.
    bb88_guard_proof proof{};
    bool has_proof = false;
    bb88_stats stats{};   // the old 6-int64 counters (bb88_stats_of writes exactly these, 48 bytes)
    // M99: the speculative draft counters, kept OUT of bb88_stats so the old 48-byte frontend buffer
    // is never overrun. Read only through bb88_spec_stats_of (length-checked). Cumulative; 0 when
    // the mode is off.
    int64_t draft_offered = 0;
    int64_t draft_accepted = 0;
    int64_t spec_windows = 0;
    int64_t spec_width_sum = 0;   // M100: the sum of the real window rows (Tw); mean width = / spec_windows
    // M101: the prompt-read plan's counters. prefill_calls = the cumulative prefill_chunk calls over
    // the bridge's lifetime; prefill_chunk_last = the LAST request's plan chunk size (the whole span
    // for the large read, prefill_chunk otherwise). Read only through bb88_prefill_stats_of.
    int64_t prefill_calls = 0;
    int64_t prefill_chunk_last = 0;
    // B27-PrefillOwner/B27-plan-bind: the LEGACY pending Blood-submitted plan (bb88_prefill_plan_submit
    // sets it under b->m before bb88_enqueue on the same lane thread; an old frontend's pairing - the
    // typed bb88_enqueue_with_plan binds the plan to the request instead and never touches this slot).
    // The mailbox loop adopts it at dequeue ONLY when the dequeued request carries no bound plan, and
    // clears it at every dequeue; a refused enqueue leaves it in place, and the lane's next dequeue
    // clears it so it can never ride a later request. A lane that never submits leaves it invalid
    // (the native plan stands).
    bool plan_pending_valid = false;
    int64_t plan_pending_calls = 0;
    int64_t plan_pending_chunk = 0;
    int plan_pending_large = 0;
    // B27-PrefillOwner: the plan-consumption witnesses. prefill_calls_last = the LAST request's plan
    // call count; prefill_plan_last_src = its source (0 = the native plan, 1 = a Blood-submitted
    // plan the loop consumed, 2 = the native fallback: a submitted plan that did not validate
    // against the bridge's config, or an M120 prefix reuse whose committed length is native-only
    // knowledge); prefill_plan_blood = the cumulative count of requests whose prefill ran on a
    // Blood-submitted plan. Read only through bb88_prefill_plan_of.
    int64_t prefill_calls_last = 0;
    int prefill_plan_last_src = 0;
    int64_t prefill_plan_blood = 0;
    // B27-SpecReplyOwner: the spec-reply decision witnesses. spec_reply_blood = the cumulative count
    // of decode windows whose reply decision came from the Blood m330 export (the opt-in consumed);
    // spec_reply_last_src = the LAST request's last window's source (0 = the native default, 1 = the
    // Blood decision consumed, 2 = the native fallback: opt-in on but the Blood decision unavailable
    // or not exactly the M99 arithmetic). Read only through bb88_spec_reply_of.
    int64_t spec_reply_blood = 0;
    int spec_reply_last_src = 0;
    // B27-DraftWidthOwner: the adaptive verify width's window-pick witnesses. draft_width_blood = the
    // cumulative count of adaptive windows whose width pick the Blood m193 sol_common_spec_v1 Window
    // decision made (consumed only when exactly the native DraftPolicy pick); draft_width_last_src =
    // the LAST adaptive window's width-pick source (0 native default, 1 Blood consumed, 2 native
    // fallback: opt-in on but the Blood decision unavailable or not equal). Read only through
    // bb88_draft_width_of.
    int64_t draft_width_blood = 0;
    int draft_width_last_src = 0;
    // M120/M121: single-slot exact-prefix reuse (opt-in BLOOD_M120_PREFIX_REUSE=1, qwen4exp raw requests
    // ONLY - M121 restricts it to the qwen4exp path; the generic route's ModelSession state differs).
    // m120_H is the committed token history of the last cleanly-completed request = its prompt +
    // generated[0:G-1] (NOT all G emitted): decode_kept -> solo_kept -> ver.commit_defer(keep) commits
    // keep INPUT rows per window (the anchor + accepted drafts), so with G emitted tokens (p ends at
    // n-1+G) the committed sequence is prompt[0..n-1] + generated[0:G-1] (n+G-1 == p tokens). The LAST
    // emitted token generated[G-1] is the next window's anchor (solo_out[n_tokens-1], the sampled output)
    // at position p - no window processed it as an input row, so it is NOT in the slot's KV/GDN/PLE.
    // Rejected speculative rows are rolled back and never enter m120_H. The session's
    // slot KV/GDN/PLE holds this history at positions [0, m120_P). A new request whose tokens begin with
    // the ENTIRE history (common prefix == m120_P) and whose prefill span reaches past it ((n-1) >= m120_P)
    // reuses it: prefill starts at pos=m120_P, so session.cpp:758's zero_slot (which fires only at pos==0)
    // does NOT run - the slot state and the GDN recurrence are kept (gdn_current, session.cpp:759) - and
    // only the suffix T[m120_P..n-2] is read. reset_hook (Session::reset) still runs first (fresh drafter
    // adaptation cum_/acc_/n_dr_/clear_drawn; it does not touch the slot KV/GDN/PLE nor the dflash2 ring).
    // Anything else - a divergent or shorter prompt (common prefix < m120_P), cancel/error/fail, the first
    // request - takes the full reset (pos=0: zero_slot + full prompt read). Single slot, no global cache,
    // no cross-request leak beyond the one committed history; default off = the current reset + full-read
    // -every-request behaviour verbatim. A pack/session change arrives as a NEW bridge (m120_valid starts
    // false), so there is no stale state across packs. The dflash2 ring (note_prompt context) persists
    // across requests as before and note_prompt_fn(T, n) adds the new prompt's distinct tokens each request,
    // exactly as the stock cross-turn draft context does.
    std::vector<int32_t> m120_H;        // committed history = last prompt + emitted gen tokens
    int64_t m120_P = 0;                 // committed length (= m120_H.size())
    bool m120_valid = false;            // the committed state is synchronized (last request completed cleanly)
    std::vector<int32_t> m120_gen;      // this request's emitted gen tokens (for the H reconstruction)
    // M121: reuse is restricted to the qwen4exp path. The generic route (museglimmer/qwen35/mistral5/
    // gemma4) shares this mailbox loop but its ModelSession state differs (prefill_chunk/zero_slot/
    // solo_window semantics; reset_hook and note_prompt_fn are no-ops), so M121 does not prefix-reuse
    // there until each arch is proven to share the committed-state/zero_slot contract. bb88_worker_real
    // sets this from the pack's general.architecture.
    bool m120_qwen4exp = false;
    // M122: the narrow opt-in prefix-acceptance diagnostic (BLOOD_M122_ROW_HASH=1, BLOOD_M122_SHORT_READ=<N>).
    // m122_logits holds the head logits (b->vocab floats) that copy_logits (session.cpp:292) writes after
    // each decode window's last row (DecodeRequest.logits, adapter.hpp:151). The diagnostic FNV-hashes them
    // with Engine::row_hash's hash (batch.cpp:14-21) and logs the top-4 per window, so Root can compare the
    // cold (read_prompt/MMQ) vs warm (read_windows short suffix <= o.short_read) first-next logits on the
    // same prompt + appended rows. Both default off = no diagnostic, no production behaviour change.
    std::vector<float> m122_logits;
    // M100: the adaptive verify-width policy (the stock decode_loop's DraftPolicy). Built in the hook
    // for REAL (over the session's max_lookup_window / timed_windows / off_card share) and in the mock
    // worker for MOCK; persists across requests (it learns the machine, like the stock rt_.policy).
    // Null when the mode is off or adaptive is off.
    std::unique_ptr<basalt::spec::DraftPolicy> policy;
    // M164: continuous batching - N slots over ONE Engine. Each slot carries its own
    // serve::Session (slot KV/GDN/PLE over the shared weights), its own token ring (poll
    // ownership), its own request state and its own cancel. batch_n==1 keeps the serial
    // mailbox loop verbatim; batch_n>1 runs bb88_cb_loop (REAL) / bb88_worker_mock_cb (MOCK),
    // which advance EVERY busy slot by one window per pass - the interleaved multi-session
    // decode the stock Engine's o.batch slot contract (session_engine.cpp: one Session per slot)
    // is built for. The token streams are the slots' own: a cancel of slot i touches only i.
    int batch_n = 1;
    // M170: the tensor-level batched slot count (BLOOD_M170_TENSOR_BATCH, 1..8). >1: the serve
    // hook builds N Sessions over the ONE Engine and bb88_tb_loop runs EVERY pass's decode-ready
    // slots through stock's mature batch path in ONE decode_batch call + ONE decode_kept commit -
    // the tensor-level batched decode pass (batch_driver.hpp:68, the same call batch_round.cpp
    // makes for its groups). M164's per-session interleaving (batch_n) and the M162 sequential
    // lane are untouched; tb_n wins over batch_n when both are set.
    int tb_n = 1;
    // M172: the tensor-batch instrumentation - the ACTUAL batch pass width, not a wall-time guess.
    // tb_passes = decode_batch calls issued; tb_width_sum = the total rows across them; tb_width_max
    // = the widest single pass. With N busy slots a real pass carries width >= 2 (the 4-concurrent
    // battery proves it), and the prompt-read windows join the same batch (stock's batched
    // prompt-read path), so the counter covers prefill passes too.
    uint64_t tb_passes = 0, tb_width_sum = 0, tb_width_max = 0;
    // M174: the BLOOD-scheduler mode (BLOOD_M174_BLOOD_SCHED=1). The host-side per-slot state
    // machine (admission, batch formation, per-slot states/ownership/finish/cancel, the width
    // counters, the token rings) moves to Blood; C++ keeps only the unavoidable Engine/
    // ModelSession CUDA/ABI primitives. In this mode the serve hook builds the N sessions into
    // tb_own_sessions (heap-owned, they outlive the hook), prepares them, then waits dumbly for
    // quit - Blood drives every pass through bb88_tb_exec / bb88_tb_begin / bb88_tb_end_prompt.
    bool tb_blood = false;
    bool tb_stock_text = false, tb_trace = false;
    bb88_tb_text::HostHandoff tb_handoff;
    int64_t tb_short_read = 64, tb_text_cap = 1024;
    int tb_mock_step[8] = {};                                  // the mock exec's per-slot step
    std::vector<std::unique_ptr<qserve::Session>> tb_own_sessions;
    struct cb_slot {
        int state = 0;                 // 0 idle, 1 busy, 2 done (ring drainable), 3 cancelled-done
        bb88_request req;
        int64_t req_id = 0;
        std::atomic<int> cancel{0};
        int32_t ring[kRingCap];
        int ring_head = 0, ring_count = 0;
        int64_t pos = 0, remaining = 0, p = 0, produced = 0, step = 0;
        int32_t prev = 0;
        std::vector<int32_t> gen;
        bool in_prefill = true;
        bb88_tb_text::ReadState stock_text_read, vision_read;
        int64_t geni_gen = 0;             // M205/M176: the slot's GENI generation, advancing on every (re)bind
        // B27-M170: the slot request's prompt-read plan decision state. plan_decided marks the
        // decision made once per request (the first prefill pass / the mock tb worker's first busy
        // pass); plan_src is that request's source (0 native default / 1 Blood consumed / 2 native
        // fallback). Both reset on every (re)bind - the serial lane's per-request discipline.
        bool plan_decided = false;
        int plan_src = 0;
    };
    std::vector<std::unique_ptr<cb_slot>> slots;
    std::atomic<int64_t> cb_next_id{1};
    std::atomic<int> cb_active{0};
    std::thread worker;
    bool worker_started = false;
};

// Device-owner TB passes use the same mutex as all these host calls.
// Serial, synthetic and Blood-driven M174 lanes retain ordinary locking.
static bb88_tb_text::HostLock bb88_tb_host_lock(bb88_bridge* b) {
    auto* handoff = b->mode == BB88_MODE_REAL && b->tb_n > 1 && !b->tb_blood
        ? &b->tb_handoff : nullptr;
    return bb88_tb_text::HostLock(b->m, b->cv, handoff);
}

static std::atomic<int> g_busy{0};   // one bridge at a time: the engine's tables are process-wide (bb87's rule)
// M138 mode-aware gate: the CPU-mock bridge is PURE HOST (no engine tables, no weights, no CUDA, no
// generate::dispatch), so the process-wide single-bridge rule above is the REAL arm's. Mocks count
// independently, bounded by kMockBridgeMax; bb88_open_real's g_busy gate is untouched.
static std::atomic<int> g_mock_open{0};
static constexpr int kMockBridgeMax = 16;
static bb88_bridge* g_bridge = nullptr;

// M139: the shared-engine lifecycle cache - ONE weight load across sequential opens. The first
// attach builds (on the REAL arm the worker runs the stock load chain once; the Engine - with its
// weights - then STAYS ALIVE after the bridge's release: keep-alive). Later attaches with the SAME
// pack identity (path + real file size) HIT and become proxies to the keep-alive server (every op
// forwards to it); a DIFFERENT pack identity is refused (BB88_RC_LIMIT) until an explicit
// bb88_shared_teardown frees the Engine (quit + worker join + delete). Default OFF:
// BLOOD_M139_SHARED_ENGINE=*** The REAL arm's g_busy single-bridge rule is untouched - sequential
// reuse only: one bridge open at a time; the keep-alive server outlives its own release.
struct bb88_shared_state {
    std::mutex m;
    bool present = false;
    std::string key_path;
    int64_t key_size = 0;
    int refcount = 0;
    int64_t built = 0;               // misses that built (the REAL arm's Engine::init ran)
    int64_t hits = 0;                // cache hits (no rebuild)
    int64_t teardowns = 0;
    bb88_bridge* server = nullptr;   // the keep-alive bridge owning the worker/Engine
};
static bb88_shared_state g_shared;

extern "C" int bb88_shared_attach_ex(const char* path, int64_t forced_size, uint64_t server_handle, int64_t* out_refcount) {
    if (path == nullptr || path[0] == 0) return BB88_RC_ERR;
    int64_t size = forced_size;
    if (size <= 0) {   // 0 (or negative) = stat the real file
        uint64_t fs = 0;
        if (!basalt::platform::file_size(path, fs) || fs == 0) return BB88_RC_ERR;
        size = (int64_t) fs;
    }
    std::lock_guard<std::mutex> g(g_shared.m);
    if (g_shared.present) {
        if (g_shared.key_path != path || g_shared.key_size != size) {   // pack identity mismatch
            if (out_refcount) *out_refcount = g_shared.refcount;
            return BB88_RC_LIMIT;
        }
        if ((g_shared.server && (g_shared.server->inkling_profile || g_shared.server->ds41_real_profile)) ||
            (server_handle && (((bb88_bridge*)(uintptr_t)server_handle)->inkling_profile || ((bb88_bridge*)(uintptr_t)server_handle)->ds41_real_profile))) return BB88_RC_LIMIT;
        g_shared.refcount++;
        g_shared.hits++;
        if (server_handle == 0) return BB88_RC_ERR;
        bb88_bridge* att = (bb88_bridge*)(uintptr_t)server_handle;
        att->shared_role = 2;
        att->shared_proxy_to = g_shared.server;
    } else {
        if (server_handle == 0) return BB88_RC_ERR;
        if ((((bb88_bridge*)(uintptr_t)server_handle)->inkling_profile || ((bb88_bridge*)(uintptr_t)server_handle)->ds41_real_profile)) return BB88_RC_LIMIT;
        g_shared.present = true;
        g_shared.key_path = path;
        g_shared.key_size = size;
        g_shared.refcount = 1;
        g_shared.built++;
        g_shared.server = (bb88_bridge*)(uintptr_t)server_handle;
        g_shared.server->shared_role = 1;
        g_shared.server->shared_proxy_to = nullptr;
    }
    if (out_refcount) *out_refcount = g_shared.refcount;
    return BB88_RC_OK;
}

extern "C" int bb88_shared_detach(int64_t* out_refcount) {
    std::lock_guard<std::mutex> g(g_shared.m);
    if (!g_shared.present || g_shared.refcount <= 0) return BB88_RC_ERR;
    g_shared.refcount--;
    // keep-alive: present stays (the weights survive the last close - that is the no-reload point);
    // bb88_shared_teardown frees them explicitly.
    if (out_refcount) *out_refcount = g_shared.refcount;
    return BB88_RC_OK;
}

extern "C" int bb88_shared_teardown() {
    bb88_bridge* srv = nullptr;
    {
        std::lock_guard<std::mutex> g(g_shared.m);
        srv = g_shared.server;
        g_shared.server = nullptr;
        g_shared.present = false;
        g_shared.key_path.clear();
        g_shared.key_size = 0;
        g_shared.refcount = 0;
        g_shared.teardowns++;
    }
    if (srv != nullptr) {
        if (srv->worker_started) {
            srv->quit.store(1);
            srv->cv.notify_all();
            if (srv->worker.joinable()) srv->worker.join();   // the run_engine loop ends; the Engine dies with its stack frames
        }
        if (srv->mode == BB88_MODE_CPU_MOCK) g_mock_open.fetch_sub(1);
        // M157: the server held the serial g_busy gate for its whole life (concurrent model: it is
        // never released, only torn down). Freeing it releases the gate so the next open can build.
        if (srv->shared_role == 1 && g_busy.load() == 1) g_busy = 0;
        delete srv;
    }
    return BB88_RC_OK;
}

extern "C" int bb88_shared_info(char* json, int cap) {
    if (json == nullptr || cap < 160) return BB88_RC_ERR;
    std::lock_guard<std::mutex> g(g_shared.m);
    const int n = std::snprintf(json, (size_t) cap,
        "{\"present\":%d,\"refcount\":%d,\"built\":%lld,\"hits\":%lld,\"teardowns\":%lld,\"key_size\":%lld,\"server_alive\":%d,\"key_path\":\"%s\"}",
        g_shared.present ? 1 : 0, g_shared.refcount,
        (long long) g_shared.built, (long long) g_shared.hits, (long long) g_shared.teardowns,
        (long long) g_shared.key_size,
        (g_shared.server != nullptr) ? 1 : 0, g_shared.key_path.c_str());
    return (n > 0 && n < cap) ? BB88_RC_OK : BB88_RC_ERR;
}

extern "C" int bb88_shared_snapshot(int64_t* out) {
    if (out == nullptr) return BB88_RC_ERR;
    std::lock_guard<std::mutex> g(g_shared.m);
    out[0] = g_shared.present ? 1 : 0;
    out[1] = g_shared.refcount;
    out[2] = g_shared.built;
    out[3] = g_shared.hits;
    out[4] = g_shared.teardowns;
    out[5] = g_shared.key_size;
    out[6] = (g_shared.server != nullptr) ? 1 : 0;
    out[7] = 0;
    return BB88_RC_OK;
}

static void bb88_set_state(bb88_bridge* b, int s) {
    {
        std::lock_guard<std::mutex> g(b->m);
        b->state.store(s);
    }
    b->cv.notify_all();
}

static void bb88_set_err(bb88_bridge* b, const std::string& e) {
    std::lock_guard<std::mutex> g(b->m);
    b->err = e;
}

// M238: b->m is ALREADY HELD by the caller (tb_loop/cb_loop hold the pass lock across the whole
// pass) - set b->err WITHOUT re-locking. bb88_set_err's lock_guard would re-enter the
// non-recursive mutex on the same thread: MSVC throws std::system_error(errc::
// resource_deadlock_would_occur) with the doubled what() "resource deadlock would occur:
// resource deadlock would occur" (m238_double_lock_fixture.cpp reproduces it on CPU), which is
// Source provenance comment omitted.
// thread. The vision branch (tb_loop) already used this direct-set pattern for the same reason.
static void bb88_set_err_locked(bb88_bridge* b, const std::string& e) {
    b->err = e;   // caller holds b->m
}

static void bb88_ring_push(bb88_bridge* b, int32_t tok) {
    std::unique_lock<std::mutex> g(b->m);
    // bounded: the worker waits for room rather than growing (ring_drops stays 0)
    while (b->ring_count == kRingCap && !b->quit.load(std::memory_order_acquire)) b->cv.wait(g);
    if (b->quit.load(std::memory_order_acquire)) return;
    b->ring[(b->ring_head + b->ring_count) % kRingCap] = tok;
    b->ring_count++;
    b->stats.emitted++;
    g.unlock();
    b->cv.notify_all();
}

// Only the generic experimental path needs a cancellation-aware paused
// consumer. Leave Qwen/mock ring semantics unchanged.
static bool bb88_generic_emit(bb88_bridge* b, int32_t tok) {
    std::unique_lock<std::mutex> g(b->m);
    const auto stop = [&] { return b->cancel.load() || b->quit.load(); };
    b->cv.wait(g, [&] { return b->ring_count < kRingCap || stop(); });
    if (stop()) return false;
    b->ring[(b->ring_head + b->ring_count) % kRingCap] = tok;
    ++b->ring_count;
    ++b->stats.emitted;
    g.unlock();
    b->cv.notify_all();
    return true;
}

// ---------------------------------------------------------------- the mailbox loop (the hook's body)

// The synthetic decode of the CPU mock: a deterministic host function of the prompt and the step. The
// contract checks the formula; no performance or accuracy is claimed for it.
static int32_t bb88_mock_token(const bb88_request& r, int step) {
    return (int32_t) ((1000u + (uint32_t) r.tokens[0] * 131u + (uint32_t) step * 17u) % 240000u);
}

// M99: the pure reply arithmetic of one speculative window - the decode_loop's accept_drafts +
// reply_rows + the draft counters, no engine state (session.cpp / decode_loop.hpp / reply_rows.hpp).
// window[0] is the anchor (the carried-over token), window[1..Tw-1] the drafts; outv[i] the pick
// after row i; tree_acc the accepted-draft count the session verified (-1 when it did not verify a
// tree, then the leading-match count decides, exactly accept_drafts' fallback). Returns the
// emit/keep/eos decision and the accepted count; the caller commits `keep` rows, emits
// outv[0..emit-1] and advances the anchor to outv[keep-1] at p+keep.
struct bb88_spec_win {
    int emit;      // picks the window sends (outv[0..emit-1])
    bool eos;      // the last emitted token is an end token
    bool ends;     // the reply ends in this window (max_new reached or an end token sent)
    int keep;      // rows the session keeps
    int accepted;  // accepted drafts (tree_acc, or the match count)
};
static bb88_spec_win bb88_spec_window_reply(const int32_t* window, const int32_t* outv, int Tw,
                                            int tree_acc, int64_t produced, int64_t max_new,
                                            const std::vector<int64_t>& eos_ids) {
    int a = tree_acc;
    if (a < 0) {                       // the session did not verify a tree: count the leading matches
        a = 0;
        while (a < Tw - 1 && window[a + 1] == outv[a]) ++a;
    }
    int emit = 0;
    bool eos = false;
    for (int i = 0; i <= a && produced + emit < max_new; ++i) {
        ++emit;
        if (std::find(eos_ids.begin(), eos_ids.end(), (int64_t) outv[i]) != eos_ids.end()) { eos = true; break; }
    }
    const bool ends = emit > 0 && (eos || produced + emit >= max_new);
    const int keep = ends ? emit : a + 1;
    return { emit, eos, ends, keep, a };
}

// B27-SpecReplyOwner: the per-window reply decision, Blood-owned under the opt-in. The native M99
// arithmetic runs first (the ground truth); under BLOOD_M330_SPEC_REPLY=1 the Blood m330 export
// decides the same window and is consumed ONLY when it is exactly the native decision (all five
// fields equal) - source 1. A Blood failure (a missing sidecar, a bad input, a trap) or a mismatch
// falls back to the native decision - source 2. Opt-in off: the native computation stands, source 0,
// byte-identical. *src_out reports the source; the caller tallies the consumed windows per request.
// The decision is pure host arithmetic over the window's own numbers - no Session, no KV, no
// untrusted length reaches the session beyond the M99-validated window itself.
static bb88_spec_win bb88_spec_reply_decide(const int32_t* window, const int32_t* outv, int Tw,
                                            int tree_acc, int64_t produced, int64_t max_new,
                                            const std::vector<int64_t>& eos_ids, int* src_out) {
    const bb88_spec_win native = bb88_spec_window_reply(window, outv, Tw, tree_acc, produced, max_new, eos_ids);
    *src_out = 0;
    if (!basalt::core::m330::blood_spec_reply_enabled()) return native;
    const basalt::core::m330::SpecReplyM br = basalt::core::m330::blood_spec_reply(
        window, outv, Tw, tree_acc, produced, max_new,
        eos_ids.empty() ? nullptr : eos_ids.data(), (int) eos_ids.size());
    if (br.ok && br.emit == native.emit && (br.eos ? 1 : 0) == (native.eos ? 1 : 0)
        && (br.ends ? 1 : 0) == (native.ends ? 1 : 0) && br.keep == native.keep
        && br.accepted == native.accepted) {
        *src_out = 1;
        return bb88_spec_win{ (int) br.emit, br.eos, br.ends, (int) br.keep, (int) br.accepted };
    }
    *src_out = 2;
    return native;
}

// M99: the same arithmetic over the C ABI, so the contract runner and any CPU-side test can exercise
// one window's decision (including the eos and max_new boundaries) without a GPU or a Session.
// Input-validated: a bad input refuses (BB88_RC_ERR) with the zero defaults written, never reading
// past window/outv/eos_ids. The output pointers are optional.
extern "C" int bb88_spec_reply(const int32_t* window, const int32_t* outv, int Tw, int tree_acc,
                               int64_t produced, int64_t max_new, const int64_t* eos_ids, int eos_n,
                               int* emit_out, int* eos_out, int* ends_out, int* keep_out, int* accepted_out) {
    if (emit_out) *emit_out = 0;
    if (eos_out) *eos_out = 0;
    if (ends_out) *ends_out = 0;
    if (keep_out) *keep_out = 0;
    if (accepted_out) *accepted_out = 0;
    if (window == nullptr || outv == nullptr) return BB88_RC_ERR;
    if (Tw < 1 || Tw > 1 + basalt::kernels::kVerifyMaxT) return BB88_RC_ERR;   // the window buffer's range
    if (tree_acc < -1 || tree_acc > Tw - 1) return BB88_RC_ERR;                 // -1 fallback or 0..Tw-1
    if (max_new < 0 || produced < 0) return BB88_RC_ERR;
    if (eos_n < 0) return BB88_RC_ERR;
    if (eos_n > 0 && eos_ids == nullptr) return BB88_RC_ERR;
    const std::vector<int64_t> eos = eos_n > 0 ? std::vector<int64_t>(eos_ids, eos_ids + eos_n)
                                               : std::vector<int64_t>();
    const bb88_spec_win r = bb88_spec_window_reply(window, outv, Tw, tree_acc, produced, max_new, eos);
    if (emit_out) *emit_out = r.emit;
    if (eos_out) *eos_out = r.eos ? 1 : 0;
    if (ends_out) *ends_out = r.ends ? 1 : 0;
    if (keep_out) *keep_out = r.keep;
    if (accepted_out) *accepted_out = r.accepted;
    return BB88_RC_OK;
}

// M101: the prompt-read plan, pure (no engine state). A prompt of n tokens reads the span [0, n-1):
// the last token feeds the first decode window, so the read covers n-1 tokens. large_read (the
// opt-in BLOOD_BB88_PREFILL_MODE=*** one Session::prefill_chunk call for the whole span - the
// stock solo read's shape, read_to with gridded=false -> grid=0 -> end=text_end; prefill_chunk
// internally splits it into the prompt path's own GPU sub-chunks with one setup/loan): one call of
// n-1 tokens. Otherwise the default fixed split: ceil((n-1)/chunk) calls of chunk tokens (the last
// short). n <= 1 (no span to read): zero calls. The mailbox loop (REAL) and the mock worker drive
// their prefill from this plan; the CPU contract checks the old-vs-new split, the long inputs
// (16K/64K) and the error cases without a GPU.
extern "C" int bb88_prefill_plan(int64_t n, int64_t chunk, int large_read,
                                 int64_t* calls_out, int64_t* chunk_out) {
    if (calls_out) *calls_out = 0;
    if (chunk_out) *chunk_out = 0;
    if (n < 0) return BB88_RC_ERR;
    const int64_t span = n > 0 ? n - 1 : 0;   // the read covers [0, n-1)
    if (span <= 0) return BB88_RC_OK;          // no span: no calls
    if (large_read) {
        if (calls_out) *calls_out = 1;
        if (chunk_out) *chunk_out = span;      // the whole span in one prefill_chunk
    } else {
        if (chunk <= 0) return BB88_RC_ERR;
        if (calls_out) *calls_out = (span + chunk - 1) / chunk;
        if (chunk_out) *chunk_out = chunk;
    }
    return BB88_RC_OK;
}

// B27-PrefillOwner: the Blood owner submits its prompt-read plan for the NEXT serial enqueue. Blood
// computes the M101 plan itself (the M174 split shape: the fixed ceil((n-1)/chunk) split, or the
// one-call large read) and hands the numbers over; bb88_enqueue stays the authoritative admission
// gate, unchanged. The mailbox loop adopts the plan at dequeue and validates it against the
// bridge's own config (the fixed-split chunk must equal prefill_chunk; the large-read flag must
// equal prefill_large; the call count must be the M101 arithmetic for the submitted span); a
// mismatch, or an M120 prefix reuse (the committed length m120_P is native-only knowledge), falls
// back to the native plan computation with the same span/chunk/count arithmetic - pos/remaining and
// the per-call pr shape are untouched by either path. Additive export next to bb88_prefill_plan:
// an old frontend never calls it; the 48-byte stats ABI is untouched.
extern "C" int bb88_prefill_plan_submit(bb88_bridge* b, int64_t calls, int64_t chunk, int large_read) {
    if (b == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;   // M139: a proxy's op runs on the keep-alive server
    if (calls < 0 || chunk < 0 || (large_read != 0 && large_read != 1)) return BB88_RC_ERR;
    std::lock_guard<std::mutex> g(b->m);
    b->plan_pending_valid = true;
    b->plan_pending_calls = calls;
    b->plan_pending_chunk = chunk;
    b->plan_pending_large = large_read;
    return BB88_RC_OK;
}

// B27-PrefillOwner: the shared consumption decision of the two mailbox loops (REAL + mock). Given
// the request's adopted plan and the bridge's config, decides whether the Blood plan is consumed
// (source 1) or the native computation stands (source 0 = no plan submitted, 2 = a submitted plan
// that did not validate). Validation: the large-read flag must match prefill_large; the fixed-split
// chunk must equal prefill_chunk; the call count must be exactly the M101 arithmetic bb88_prefill_plan
// derives for the submitted (span, chunk, large) - so a submitted plan is consumed only when it IS
// the M101 shape for the prompt's span, computed by Blood rather than here. On consumption the
// plan's own chunk rides (the large read's whole span); the loop's per-call chunk = min(chunk,
// remaining) exactly as before.
static int bb88_plan_consume(const bb88_request& req, const bb88_bridge* b, int64_t plan_n,
                             int64_t* pf_calls, int64_t* pf_chunk) {
    *pf_calls = 0;
    *pf_chunk = 0;
    if (!req.plan_valid) return 0;   // no Blood plan: the native computation stands (source 0)
    int64_t exp_calls = 0, exp_chunk = 0;
    const int plrc = bb88_prefill_plan(plan_n, req.plan_chunk, req.plan_large, &exp_calls, &exp_chunk);
    if (plrc != BB88_RC_OK) return 2;
    if ((req.plan_large != 0) != (b->prefill_large != 0)) return 2;
    // the fixed-split chunk must equal the bridge's prefill_chunk - but only when there is a span to
    // read; a zero-span plan (n <= 1) has no calls, so its chunk (0) is irrelevant and accepted.
    if (!req.plan_large && exp_calls > 0 && req.plan_chunk != b->prefill_chunk) return 2;
    if (req.plan_calls != exp_calls) return 2;
    *pf_calls = exp_calls;
    *pf_chunk = exp_chunk;
    return 1;
}

// M104: the registered adapter names (the generic architecture dispatch's registry), comma-separated.
// Pure host: register_builtin_models + the registry's own name list - no pack read, no CUDA. The CPU
// contract checks museglimmer and qwen4exp are both registered (the build's BASALT_MODELS decides which).
extern "C" int bb88_adapter_names(char* out, int cap) {
    basalt::models::register_builtin_models();
    const std::vector<std::string> names = basalt::model::adapter_names();
    if (!out || cap <= 0) return (int) names.size();
    std::string joined;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i) joined += ",";
        joined += names[i];
    }
    out[0] = 0;
    if ((int) joined.size() >= cap) return BB88_RC_ERR;   // does not fit: refused, not truncated
    std::memcpy(out, joined.data(), joined.size() + 1);
    return BB88_RC_OK;
}

// M104: the generic architecture probe - pure host, no CUDA, no session. Reads the pack's own
// general.architecture, finds its registered adapter, validates + describes it (the REAL n_vocab and
// context, never a hardcoded Qwen number), and resolves the adapter's stop-token names to IDs from the
// pack's vocabulary (tokenizer.ggml.tokens: the array index IS the token ID; a scalar eos id is the
// fallback). The generic raw route and the CPU contract both use this: the contract checks the
// dispatch/metadata/vocab boundary and the error cases without a GPU.
extern "C" int bb88_generic_probe(const char* pack_path, char* arch_out, int arch_cap,
                                  int64_t* n_vocab_out, int64_t* context_out,
                                  int64_t* eos_out, int eos_cap, char* err_out, int err_cap) {
    if (arch_out && arch_cap > 0) arch_out[0] = 0;
    if (n_vocab_out) *n_vocab_out = 0;
    if (context_out) *context_out = 0;
    if (eos_out) for (int i = 0; i < eos_cap; ++i) eos_out[i] = -1;
    auto seterr = [&](const std::string& e) {
        if (err_out && err_cap > 0) {
            std::snprintf(err_out, (size_t) err_cap, "%s", e.c_str());
            err_out[err_cap - 1] = 0;
        }
    };
    if (pack_path == nullptr || pack_path[0] == 0) { seterr("generic probe: no pack path"); return BB88_RC_ERR; }
    basalt::models::register_builtin_models();
    // The .basalt pack is a BASALTMF container, not raw GGUF: register its metadata as a GGUF view first
    // (the run_session_model pattern: ModelFile.open + load_meta + register_gguf_view), after which
    // GgufFile(path) serves meta.gguf_kv. model_file stays alive for the GgufFile's use.
    basalt::core::ModelFile model_file;
    {
        std::string merr;
        if (!model_file.open(pack_path, merr, true) || !model_file.load_meta(merr) || !model_file.register_gguf_view(merr)) {
            seterr("generic probe: cannot load the pack meta: " + merr);
            return BB88_RC_ERR;
        }
    }
    std::unique_ptr<basalt::GgufFile> g;
    try {
        g = std::make_unique<basalt::GgufFile>(pack_path);
    } catch (const std::exception& e) {
        seterr(std::string("generic probe: cannot open the pack: ") + e.what());
        return BB88_RC_ERR;
    }
    const basalt::MetaValue* av = g->get("general.architecture");
    if (av == nullptr || av->s.empty()) { seterr("generic probe: the pack names no general.architecture"); return BB88_RC_ERR; }
    const std::string arch = av->s;
    if (arch_out && arch_cap > 0) {
        std::snprintf(arch_out, (size_t) arch_cap, "%s", arch.c_str());
        arch_out[arch_cap - 1] = 0;
    }
    const basalt::model::ModelAdapter* adapter = basalt::model::find_adapter(arch);
    if (adapter == nullptr) {
        seterr("generic probe: no adapter for '" + arch + "' (" + basalt::model::unavailable_architecture(arch) + ")");
        return BB88_RC_ERR;
    }
    if (const std::string verr = adapter->validate(*g); !verr.empty()) { seterr("generic probe: " + verr); return BB88_RC_ERR; }
    const basalt::model::ModelDesc desc = adapter->describe(*g);
    if (n_vocab_out) *n_vocab_out = desc.n_vocab;
    if (context_out) *context_out = desc.context_length;
    // The stock pack_tokens eos (pristine startup.cpp:83): the pack's tokenizer/vocab.json, parsed with the
    // stop-name filter; resolve each eos name to its id, skipping the names the pack's vocab lacks (the stock
    // allows a name missing individually while the remaining EOS are present). Fail only when none resolved.
    const basalt::model::TokenNames names = adapter->token_names();
    std::vector<uint8_t> text;
    basalt::core::Json vocab;
    std::string vocab_err;
    const auto wanted = [&](const std::string& key) {
        return std::find(names.eos.begin(), names.eos.end(), key) != names.eos.end();
    };
    int neos = 0;
    if (eos_out) for (int i = 0; i < eos_cap; ++i) eos_out[i] = -1;
    if (basalt::core::read_range(model_file.range("tokenizer/vocab.json"), text, vocab_err) &&
        basalt::core::parse_json((const char*) text.data(), text.size(), vocab, vocab_err, wanted)) {
        for (const std::string& name : names.eos)
            for (const auto& [key, value] : vocab.members)
                if (key == name) { if (eos_out && neos < eos_cap) eos_out[neos] = (int64_t) value.u64(); ++neos; break; }
    }
    if (neos == 0) {
        seterr("generic probe: the pack's tokenizer/vocab.json named none of the adapter's stop tokens"
               + (vocab_err.empty() ? std::string() : " (" + vocab_err + ")"));
        return BB88_RC_ERR;
    }
    return BB88_RC_OK;
}

// The REAL arm's mailbox loop (the hook's body): the prompt read in prefill_chunk parts
// (session.cpp:800), then one-row decode windows (session.cpp:190). Positions [0, n-1) are read; the
// first window holds the prompt's last token and emits the first generated token - the serve loop's
// fold shape (request_prefill.cpp:94: fold_p0 = n - 1; decode_loop.hpp:57-58: the first window's rows
// are prompt tokens, forced). The mock arm has its own pure-host loop (bb88_worker_mock) and never
// reaches here.
// M173/M158: forward declaration (the definition sits with the other inbox helpers, before bb88_poll).
static void bb88_adopt_geni(bb88_bridge* b, bb88_request& req);

// Opt-in diagnostic of real host-policy calls, not a policy/dispatch change.
// These counters already increment only on ABI success. Phase starts/ends on
// the native generic device-owning worker. The bridge serves one serial request
// at a time; acceptance uses a dedicated fresh process and one model. A zero
// success delta has unknown attempt status (-1), never a claimed success.
struct Bb88HostGateDiag {
    const char* family{};
    bool active{};
    bool gate39{}, gate40{}, gate306{};
    uint64_t pre39{}, pre40{}, pre306{};
    explicit Bb88HostGateDiag(const char* arch) : family(arch) {
        if (!arch || (std::strcmp(arch,"mistral5") != 0 &&
                      std::strcmp(arch,"gemma4") != 0)) return;
        const char* e=std::getenv("BLOOD_M345_HOST_DIAG");
        if (!e || std::strcmp(e,"1") != 0) return;
        active=true;
        namespace m39=basalt::core::mf39;
        namespace m40=basalt::core::mf40;
        namespace m306=basalt::core::m306;
        gate39=m39::blood_mf39_enabled();
        gate40=m40::blood_mf40_enabled();
        gate306=m306::enabled();
        pre39=m39::call_count();
        pre40=m40::call_count();
        pre306=m306::call_count();
    }
    void finish(const char* phase,long long req,bool completed) const {
        if (!active) return;
        namespace m39=basalt::core::mf39;
        namespace m40=basalt::core::mf40;
        namespace m306=basalt::core::m306;
        const auto d39=m39::call_count()-pre39;
        const auto d40=m40::call_count()-pre40;
        const auto d306=m306::call_count()-pre306;
        std::fprintf(stderr,"bb88 host gate: family=%s phase=%s req=%lld complete=%d "
            "mf39_gate=%d mf39_success_delta=%llu mf39_last_status=%d "
            "mf40_gate=%d mf40_success_delta=%llu mf40_last_status=%d "
            "m306_gate=%d m306_success_delta=%llu m306_last_status=%d\n",
            family,phase,req,(int)completed,
            (int)gate39,(unsigned long long)d39,d39?(int)m39::last_status():-1,
            (int)gate40,(unsigned long long)d40,d40?(int)m40::last_status():-1,
            (int)gate306,(unsigned long long)d306,d306?(int)m306::last_status():-1);
        std::fflush(stderr);
    }
};

// Called under the same admission lock, ONLY by the existing device worker.
template<class Session,class Encode>
static bool bb88_dynamic_image_run_with(bb88_bridge* b,Session& session,
    const std::vector<basalt::model::ModelSession::ImageKvHold>& holds,
    std::unique_lock<std::mutex>& lock, Encode encode, bb88_dynamic_image::ActiveProof* proof=nullptr) {
    using namespace bb88_dynamic_image;
    auto& box=b->vision_box;
    if(box.phase!=Phase::Queued)return true;
    const auto cap=box.cap;auto input=box.take();
    if(proof)proof_event("begin",proof->ticket,proof->active,proof->mask,proof->produced);
    auto video=std::move(box.video);const auto video_request=box.video_request;
    std::vector<double> times;
    lock.unlock();
    Result result;
    try {
        if(!video.patches.empty()){
            // Only the actual Qwen4 device Session owns the checked loan
            // retirement. A generic virtual void cleanup is not proof.
            auto* qsession=dynamic_cast<qserve::Session*>(&session);
            if(!qsession)result.rc=BB88_RC_LIMIT;
            else {
                auto v=bb88_video_device::encode(*qsession,holds,video_request,video,cap);
                result.rc=v.rc;result.fatal=v.fatal;result.blob=std::move(v.blob);times=std::move(v.times);
            }
        } else result=encode(input,cap);
    } catch(...){result.fatal=true;}
    lock.lock();
    if(result.fatal){b->state.store(BB88_STATE_FAILED);b->err="dynamic image encoder cleanup or execution failed";}
    const auto before=box.phase;const auto bytes=result.blob.size();
    box.complete(std::move(result.blob),result.rc,b->quit.load());
    if(proof)proof_done(*proof,result.rc,result.fatal,bytes,before,box.phase);
    if(box.phase==Phase::Ready&&result.rc==0)box.times=std::move(times);
    b->cv.notify_all();
    return !result.fatal;
}

template<class Session>
static bool bb88_dynamic_image_run(bb88_bridge* b,Session& session,std::unique_lock<std::mutex>& lock,
    const std::vector<basalt::model::ModelSession::ImageKvHold>& holds) {
    return bb88_dynamic_image_run_with(b,session,holds,lock,[&](const auto& input,uint64_t cap){return bb88_dynamic_image::encode(session,holds,input,cap);});
}

// The actual device worker owns every live slot until terminalized, including
// a quit observed before an asynchronous queued image has taken the box.
template<class Sessions>
static void bb88_dynamic_image_quit(bb88_bridge* b,Sessions& sessions) {
    for(size_t i=0;i<sessions.size();++i)bb88_tb_text::terminalize(*sessions[i],*b->slots[i],b->cb_active,3);
    const auto ticket=b->vision_async_id;
    b->vision_box.clear();b->vision_async_id=0;
    bb88_dynamic_image::proof_event("queued_quit",ticket,0,0,0);
    b->cv.notify_all();
}

static int bb88_mailbox_loop(bb88_bridge* b, basalt::model::ModelSession& session,
                             const std::function<void()>& reset_hook,
                             const std::function<void(const int32_t*, int)>& note_prompt_fn,
                             const char* hostdiag_family=nullptr) {
    b->dynamic_image_ready=!b->lora_enabled && !b->flash_next_profile && !b->inkling_profile && !b->ds41_real_profile && hostdiag_family==nullptr && b->mode==BB88_MODE_REAL && b->shared_role==0 && b->batch_n==1 && b->tb_n==1;
    if (b->lora_enabled && !b->lora_registry.bind(session,b->lora)) {
        bb88_set_err(b,"configured LoRA not present in native bank or unsupported decode-only/default");
        bb88_set_state(b,BB88_STATE_FAILED);return 1;
    }
    b->hook_reached.store(true);
    bb88_set_state(b, BB88_STATE_IDLE);
    while (true) {
        // wait for the next request (serial: one at a time)
        bb88_request req;
        {
            std::unique_lock<std::mutex> g(b->m);
            bb88_tb_text::wait_for_progress(b->cv,g,[&]{return b->pending_ready || b->vision_box.phase==bb88_dynamic_image::Phase::Queued || b->quit.load();});
            if (b->quit.load(std::memory_order_acquire)) return 0;
            if(b->vision_box.phase==bb88_dynamic_image::Phase::Queued){
                if(!bb88_dynamic_image_run(b,session,g,{{b->dynamic_serial_hold,false}}))return 1;
                continue;
            }
            if(!b->pending_ready)continue;
            req = std::move(b->pending);
            b->pending_ready = false;
            b->pending = bb88_request();
            // B27-plan-bind: the request-bound plan (bb88_enqueue_with_plan wrote it into b->pending
            // at admission, in the same critical section) rides with req - it IS this request's plan.
            // The legacy global submission (bb88_prefill_plan_submit; an old frontend's pairing) is
            // adopted only when the request carries no bound plan, and the global slot is cleared at
            // EVERY dequeue so a refused enqueue's leftover can never ride a later request.
            if (!req.plan_valid && b->plan_pending_valid) {
                req.plan_valid = b->plan_pending_valid;
                req.plan_calls = b->plan_pending_calls;
                req.plan_chunk = b->plan_pending_chunk;
                req.plan_large = b->plan_pending_large;
            }
            b->plan_pending_valid = false;
            // This route clears cancellation at admission, not dequeue,
            // so an immediate client cancel is not lost.
            if (!b->flash_next_profile && !b->inkling_profile && !b->ds41_real_profile && b->generic_draft == basalt::bridge::generic_draft::Family::None && !b->lora_enabled) b->cancel.store(0);
            b->stats.requests++;
            b->stats.resets++;
            bb88_adopt_geni(b, req);   // M173/M158: the request's GENI inbox becomes the bridge's
        }
        // M93: bounded phase diagnostics (g_m93_phase_lines). The first request's trace pinpoints
        // which phase wedges - M92's hang is inside the first decode window.
        if (b->inkling_profile) {
            size_t free_b=0,total_b=0;
            if(cudaMemGetInfo(&free_b,&total_b)!=cudaSuccess||!basalt::inkling_profile::runtime_floor(free_b)){
                bb88_set_err(b,"Inkling2 real runtime resource floor");bb88_set_state(b,BB88_STATE_FAILED);return 1;
            }
        }
        if (b->flash_next_profile) {
            size_t free_b=0,total_b=0;
            if (cudaMemGetInfo(&free_b,&total_b)!=cudaSuccess || !basalt::flash_profile::ready_floor(free_b)) {
                bb88_set_err(b,"FlashNext real runtime resource floor");
                bb88_set_state(b,BB88_STATE_FAILED);return 1;
            }
        }
        if (b->ds41_real_profile) {
            size_t free_b=0,total_b=0;
            if (cudaMemGetInfo(&free_b,&total_b)!=cudaSuccess || !basalt::ds41_profile::ready_floor(free_b)) {
                bb88_set_err(b,"DS41 real runtime resource floor");
                bb88_set_state(b,BB88_STATE_FAILED);return 1;
            }
        }
        const long long req_no = b->stats.requests;
        int64_t dynamic_hold=0;
        const Bb88HostGateDiag host_diag(hostdiag_family);
        using M93Clock = std::chrono::steady_clock;
        const auto req_t0 = M93Clock::now();
        auto m93_log = [&](const std::string& what) {
            if (g_m93_phase_lines.fetch_add(1) >= kM93PhaseCap) return;
            const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                M93Clock::now() - req_t0).count();
            std::fprintf(stderr, "m93 phase: req=%lld %s t=+%lldms\n", req_no, what.c_str(), ms);
            std::fflush(stderr);
        };
        m93_log("enqueue n=" + std::to_string(req.tokens.size()) + " max_new=" + std::to_string(req.max_new));
        // the session's real reset logic (serve/session.cpp:41): the drafter's adaptation, the drawn bank
        // and the slot's request bookkeeping start over; the weights and the loaded state do not.
        m93_log("reset begin");
        reset_hook();
        basalt::bridge::serial_lora::Lease<basalt::model::ModelSession> lora_lease(session);
        if (b->lora_enabled && !lora_lease.begin(b->lora_registry,req.lora_choice)) {
            bb88_set_err(b,"adapter selection unavailable");bb88_set_state(b,BB88_STATE_FAILED);return 1;
        }
        m93_log("reset end");
        bb88_set_state(b, BB88_STATE_RUNNING);
        {
            std::lock_guard<std::mutex> g(b->m);
            b->stats.prompt_tokens += (int64_t) req.tokens.size();
        }

        std::string fail;
        const bool generic_draft = b->generic_draft != basalt::bridge::generic_draft::Family::None;
        bool cancelled = (generic_draft || b->lora_enabled || b->flash_next_profile || b->inkling_profile || b->ds41_real_profile) && b->cancel.load(std::memory_order_acquire);
        const int64_t n = (int64_t) req.tokens.size();
        int64_t pos = 0, remaining = n - 1;
        // M112: the opt-in stock-equivalent greedy req sampling configuration. Stock serve hands the decode
        // request &req_sp (request_prefill.cpp:17-18: greedy = req_temperature<=0, temperature = req_temperature,
        // 0 for --greedy; top_k 20, top_p 0.95, draw_drafts on), so solo.cpp:163's per-window note_prompt does
        // not fire and the drafter's context is the whole prompt noted on the read path. The bridge's default
        // d.sampling=nullptr makes session.hpp:194 build {greedy, temperature 1.0} and fire :163 every window
        // (the window's tokens, never the prompt). With BLOOD_M112_REQ_SAMPLING=1 the bridge builds the same
        // greedy SamplerParams stock uses and notes the whole prompt once after the prefill read, so the verify
        // path and the drafter's context are stock-equivalent. Greedy argmax is unchanged either way (the
        // temperature only feeds the sampled path), so the generated ids are identical; the A/B is the
        // drafter's context (prompt vs per-window decode tokens) and the per-window note_prompt host work.
        const char* m112_env = std::getenv("BLOOD_M112_REQ_SAMPLING");
        const bool m112_sampling = b->flash_next_profile || (m112_env != nullptr && std::string(m112_env) == "1");
        basalt::kernels::SamplerParams m112_sp{};
        m112_sp.greedy = true;
        m112_sp.temperature = 0.0f;
        m112_sp.top_k = 20;
        m112_sp.top_p = 0.95f;
        m112_sp.draw_drafts = true;
        // M113: the opt-in stock-equivalent draft policy (BLOOD_M113_STOCK_POLICY=1) and the launch/sync
        // device-timing diagnostic (BLOOD_M113_DEV_TIMING=1), both default off (the bridge's current behaviour).
        const char* m113_policy_env = std::getenv("BLOOD_M113_STOCK_POLICY");
        const bool m113_stock = m113_policy_env != nullptr && std::string(m113_policy_env) == "1";
        const char* m113_dev_env = std::getenv("BLOOD_M113_DEV_TIMING");
        const bool m113_dev = m113_dev_env != nullptr && std::string(m113_dev_env) == "1";
        // M116: the opt-in stock-equivalent draft return cap. The stock draft_end's max is
        // max_window()-1 (session_runtime.hpp:370), and solo_draft ignores draft_begin's n (solo.cpp:287
        // `(void) n`), so the binding cap on n_drafted is draft_end's max_n. The bridge capped it at
        // n_ask = min(spec_width, max_window()-1), so with spec_width < max_window()-1 the bridge drafted
        // fewer than stock (spec5/mw8: n_drafted min(solo_n_,5)=5 vs stock min(solo_n_,7)=7) and narrower
        // windows (T6-dominant, T7=0 vs stock T7=237). With BLOOD_M116_STOCK_DRAFT_CAP=1 the bridge's
        // draft_end cap is max_window()-1 exactly as stock's: n_drafted = min(solo_n_, max_window()-1),
        // Tw reaches max_window. room still bounds Tw via the existing n_ver = min(n_ver, room-1). The
        // stock suffix extension (session_runtime.hpp:377-386, extending n_draft_ to max_window()-1 from
        // the suffix index when n_draft_>=4) has no bridge counterpart (the bridge drives Session
        // directly, no SessionRequest::rt_.sfx); a residual gap, documented not faked.
        const char* m116_cap_env = std::getenv("BLOOD_M116_STOCK_DRAFT_CAP");
        const bool m116_cap = m116_cap_env != nullptr && std::string(m116_cap_env) == "1";
        // M120: single-slot exact-prefix reuse (opt-in BLOOD_M120_PREFIX_REUSE=1). If the new prompt begins
        // with the last cleanly-completed request's ENTIRE committed history (common prefix k == m120_P) and
        // the prefill span reaches past it ((n-1) >= m120_P), the session's slot KV/GDN/PLE already holds
        // that history at [0, m120_P): start the prefill at pos=m120_P (no zero_slot - session.cpp:758 fires
        // only at pos==0; gdn_current keeps the GDN recurrence) and read only the suffix T[m120_P..n-2].
        // reset_hook already ran (drafter adaptation fresh; slot state untouched). Otherwise the full reset
        // (pos=0: zero_slot + full prompt read). The committed history is recorded after each cleanly
        // -completed request (see the H reconstruction at the request's end).
        const char* m120_env = std::getenv("BLOOD_M120_PREFIX_REUSE");
        // M121: reuse is restricted to the qwen4exp path (the generic route's ModelSession state differs;
        // see m120_qwen4exp). The env opt-in alone is not sufficient.
        const bool m120 = m120_env != nullptr && std::string(m120_env) == "1" && b->m120_qwen4exp && !b->lora_enabled;
        bool m120_reuse = false;
        bool m120_decoded = false;   // M121: set once the decode block actually runs (a prefill fail/cancel/quit skips it)
        if (m120) {
            b->m120_gen.clear();
            const int64_t nn = (int64_t) req.tokens.size();
            int64_t m120_k = 0;
            while (m120_k < b->m120_P && m120_k < nn && req.tokens[(size_t) m120_k] == b->m120_H[(size_t) m120_k]) ++m120_k;
            m120_reuse = b->m120_valid && m120_k == b->m120_P && (n - 1) >= b->m120_P;
            if (m120_reuse) {
                pos = b->m120_P;                       // the prefill starts at the committed end (no zero_slot)
                remaining = (n - 1) - b->m120_P;       // the suffix T[m120_P..n-2] to read
                m93_log("m120 prefix reuse: committed P=" + std::to_string(b->m120_P) +
                        " common k=" + std::to_string(m120_k) + " suffix=" + std::to_string(remaining));
            }
        }
        // M122: the prefix-acceptance diagnostic (opt-in, default off = no diagnostic, no production change).
        // BLOOD_M122_ROW_HASH=1 logs the first-next head logits (FNV row hash + top-4) after each decode
        // window, so a cold (read_prompt/MMQ for the long full prefill) vs warm (read_windows for the short
        // suffix <= o.short_read=64, slot_read.cpp:210-226) run on the same prompt + appended rows can be
        // compared per window: matching row hashes = identical state (any divergence is pure generation
        // near-tie argmax flips); differing hashes with close top-4 values = the expected MMQ-vs-read_windows
        // numeric difference; a structural top-4 difference = missing/incorrect state. BLOOD_M122_SHORT_READ=<N>
        // overrides o.short_read (the forced same-segmentation oracle, set in worker_real).
        const char* m122_rh_env = std::getenv("BLOOD_M122_ROW_HASH");
        const bool m122_row_hash = m122_rh_env != nullptr && std::string(m122_rh_env) == "1";
        if (m122_row_hash) b->m122_logits.resize((size_t) std::max<int64_t>(b->vocab, 1));
        auto m122_log_logits = [&](int w, int64_t pos, int tw, int32_t gen) {
            const size_t nv = (size_t) std::max<int64_t>(b->vocab, 1);
            const uint32_t* lw = reinterpret_cast<const uint32_t*>(b->m122_logits.data());
            uint64_t h = 1469598103934665603ull;   // Engine::row_hash's FNV (batch.cpp:14-21)
            for (size_t i = 0; i < nv; ++i) { h ^= lw[i]; h *= 1099511628211ull; }
            float tv[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
            int ti[4] = { -1, -1, -1, -1 };
            for (size_t i = 0; i < nv; ++i) {
                const float v = b->m122_logits[i];
                for (int k = 0; k < 4; ++k) if (v > tv[k]) {
                    for (int j = 3; j > k; --j) { tv[j] = tv[j-1]; ti[j] = ti[j-1]; }
                    tv[k] = v; ti[k] = (int) i; break;
                }
            }
            std::fprintf(stderr,
                "m122 logits: req=%lld win=%d pos=%lld Tw=%d rowhash=%016llx top4=[%d:%.4f,%d:%.4f,%d:%.4f,%d:%.4f] gen=%d\n",
                (long long) req_no, w, (long long) pos, tw, (unsigned long long) h,
                ti[0], tv[0], ti[1], tv[1], ti[2], tv[2], ti[3], tv[3], gen);
            std::fflush(stderr);
        };
        m93_log("prefill begin");
        // M101: the prompt-read plan. large_read (the opt-in BLOOD_BB88_PREFILL_MODE=*** one
        // prefill_chunk for the whole span [0, n-1) - the stock solo read's shape, which prefill_chunk
        // internally splits into the prompt path's own GPU sub-chunks with one setup/loan); default =
        // the fixed ceil((n-1)/prefill_chunk) split. The plan drives the loop; for the default the
        // per-call pr shape is identical to the old fixed loop, so the greedy/spec default path is
        // unchanged. Cancellation: pr.stop (the read's stop callback) ends a large read mid-span, and
        // the loop checks cancel/quit after each call as before.
        int64_t pf_calls = 0, pf_chunk = 0;
        // M120: under reuse the read span is the suffix (n-1 - m120_P), so plan for n - m120_P (the plan's
        // span is n'-1); otherwise the full prompt (span n-1).
        const int64_t plan_n = m120_reuse ? (n - b->m120_P) : n;
        // B27-PrefillOwner: the Blood owner's plan is consumed when it validates (bb88_plan_consume).
        // M120 prefix reuse is native-only knowledge (the committed length m120_P): under reuse the
        // native plan is recomputed for the suffix with the same M101 arithmetic - the explicit
        // fallback (source 2), span/chunk/count and pos/remaining untouched.
        int plan_src = 0;   // 0 native default, 1 Blood-submitted plan consumed, 2 native fallback
        if (!m120_reuse) {
            plan_src = bb88_plan_consume(req, b, plan_n, &pf_calls, &pf_chunk);
        }
        if (plan_src != 1) {
            const int plrc = bb88_prefill_plan(plan_n, b->prefill_chunk, b->prefill_large, &pf_calls, &pf_chunk);
            if (plrc != BB88_RC_OK) {
                fail = "prefill_plan: n=" + std::to_string(n) + " chunk=" + std::to_string(b->prefill_chunk);
            }
            plan_src = req.plan_valid ? 2 : 0;
        }
        if (fail.empty()) {
            {
                std::lock_guard<std::mutex> g(b->m);
                b->prefill_calls += pf_calls;
                b->prefill_chunk_last = pf_chunk;
                b->prefill_calls_last = pf_calls;
                b->prefill_plan_last_src = plan_src;
                if (plan_src == 1) b->prefill_plan_blood += 1;
            }
            m93_log("prefill plan calls=" + std::to_string(pf_calls) + " chunk=" + std::to_string(pf_chunk) +
                    (plan_src == 1 ? " blood" : plan_src == 2 ? " native-fallback" :
                     (b->prefill_large ? " large" : " fixed")));
            for (int64_t i = 0; i < pf_calls && !cancelled; ++i) {
                const int64_t chunk = std::min(pf_chunk, remaining);
                basalt::model::PrefillRequest pr;
                pr.tokens = req.tokens.data() + pos;
                pr.n_tokens = (int) chunk;
                pr.pos = pos;
                pr.total_tokens = (int) remaining;
                pr.more = remaining > chunk;
                pr.stop = [b] { return b->cancel.load(std::memory_order_acquire) != 0; };
                // M173/M158: the request's GENI rows ride the prefill - each record whose image_pad run
                // intersects [pos, pos + chunk) becomes a PrefillImageSpan (adapter.hpp:236-237):
                // pos = the run's start, rows = the record's floats in the owned blob, grid = the
                // record's nx/ny, w/h = the canvas (nx*32, ny*32 - the stock fit_size geometry).
                // The pad tokens stay in the token stream (the stock contract: image_pad_id stands
                // for the picture's rows). A run longer than the chunk straddles the boundary; the
                // stock grouped read splits at image boundaries (session_request_read.cpp limit_parts)
                // - the minimal bridge version rides the intersecting span, the real test checks it.
                std::vector<basalt::model::PrefillImageSpan> m158_spans;
                if (!b->geni_blob.empty()) {
                    const int64_t chunk_end = pos + chunk;
                    for (size_t k = 0; k < b->geni_recs.size() && k < b->geni_runs.size(); ++k) {
                        const int64_t rstart = k < b->geni_run_starts.size() ? b->geni_run_starts[k] : 0;
                        const int64_t rend = rstart + b->geni_runs[k];
                        if (rend <= pos || rstart >= chunk_end) continue;
                        const bb88_geni_rec& rec = b->geni_recs[k];
                        basalt::model::PrefillImageSpan span;
                        span.pos = rstart;
                        span.rows = (const float*)(b->geni_blob.data() + rec.offset + 20);
                        span.n_rows = rec.rows;
                        span.grid.nx = rec.nx;
                        span.grid.ny = rec.ny;
                        span.grid.w = rec.nx * 32;
                        span.grid.h = rec.ny * 32;
                        m158_spans.push_back(span);
                    }
                    if (!m158_spans.empty()) {
                        pr.images = m158_spans.data();
                        pr.n_images = (int) m158_spans.size();
                    }
                }
                const basalt::model::Result r = session.prefill_chunk(pr);
                if (!r.ok()) { fail = "prefill_chunk: " + r.message; break; }
                if (b->cancel.load(std::memory_order_acquire) || b->quit.load(std::memory_order_acquire)) { cancelled = true; break; }
                pos += chunk;
                remaining -= chunk;
            }
        }
        if (fail.empty() && !cancelled) session.end_prompt();
        // M112: the stock read path notes the whole prompt into the drafter's context; the bridge's
        // prefill_chunk read does not, and solo.cpp:163's per-window note is skipped once the request
        // carries sampling params, so note it here once (stock-equivalent drafter context).
        if (fail.empty() && !cancelled && m112_sampling) note_prompt_fn(req.tokens.data(), (int) n);
        m93_log("prefill end");

        if (fail.empty() && !cancelled) {
            m120_decoded = true;   // M121: the decode block ran (a prefill fail/cancel/quit before it skips this)
            // the windows: row 0 is the next position; sampling null = greedy (session.hpp's sampling():
            // next_token is the argmax after the window's last row).
            int32_t prev = req.tokens[(size_t) (n - 1)];
            int64_t p = n - 1;
            bool eos_hit = false;
            int steps_done = 0;
            int64_t draft_offered = 0, draft_accepted = 0;
            int64_t width_sum = 0;   // M100: the sum of the real window rows (Tw)
            int spec_windows = 0;
            int64_t spec_blood_local = 0;   // B27-SpecReplyOwner: windows whose decision the Blood m330 export made
            int spec_src_last = 0;          // B27-SpecReplyOwner: the last window's decision source (0/1/2)
            int64_t dw_blood_local = 0;     // B27-DraftWidthOwner: adaptive windows whose width pick the Blood Window decision made
            int dw_src_last = 0;            // B27-DraftWidthOwner: the last adaptive window's width-pick source (0/1/2)
            // M108: optional aggregate native phase timers (BLOOD_M108_PHASE_TIMERS=1, default off). Per-request
            // cumulative nanoseconds for each phase of the spec decode loop, reported as ONE stderr line per
            // request after the m93 decode-end line. No per-token logging. The clock reads and int64
            // accumulations never change the generated tokens, so off = identical output and no line; on = one
            // line. Phases: draft_begin (the drafter launch), draft_end (the drafter collect), verify
            // (decode_window), commit (decode_kept), observe (the policy), ring (the token ring push), window
            // (the whole window wall), other = window - the six phases (policy->window, window build, reply).
            const char* m108_env = std::getenv("BLOOD_M108_PHASE_TIMERS");
            const bool m108p = m108_env != nullptr && std::string(m108_env) == "1";
            using M108Clock = std::chrono::steady_clock;
            int64_t ph_draft_begin = 0, ph_draft_end = 0, ph_verify = 0, ph_commit = 0, ph_observe = 0, ph_ring = 0;
            int64_t ph_window_total = 0;
            // M108b: the per-request verify-width (Tw) histogram and the per-window verify (decode_window)
            // spread. The mean verify/window alone hides whether a fixture's verify is uniform or bimodal -
            // a cold first request capturing per-width solo graphs vs a genuinely slow verify. tw_hist[w] is
            // the count of windows of width w (Tw=w, 1..15); v_min/v_mean/v_max are the per-window
            // decode_window ms. This is the width histogram to compare against stock, and the spread that
            // separates a cold first request from a slow verify path.
            int m108_tw_hist[16] = {};
            // M112: the per-width verify nanoseconds (summed), so the line reports the MEAN verify of each
            // width (Tw) - the evidence for whether a fixture's verify spike is one width (e.g. the adaptive
            // policy's narrow Tw=1/2 windows on a low-acceptance case) or uniform across widths, and whether
            // the spike is a cold first window or a warm one. v_wmean=w:ms pairs follow tw_hist.
            int64_t m108_v_ns_hist[16] = {};
            int64_t ph_verify_min = INT64_MAX, ph_verify_max = 0;
            // M113/M114: the DEVICE verify time - CUDA events bracketing decode_window on the verifier's
            // cs_ (a cudaStreamNonBlocking stream, so legacy default-stream events would not bracket it),
            // vs ph_verify the HOST wall (submission + device + sync). The m108 line reports v_dev_mean
            // alongside v_mean: v_dev << v_mean = a host submission/sync gap, v_dev ~ v_mean = the device
            // verify itself - the origin of the 392ms-class warm spikes.
            int64_t ph_verify_dev = 0;
            auto m108_ns = [](M108Clock::time_point a, M108Clock::time_point b) {
                return std::chrono::duration<int64_t, std::nano>(b - a).count();
            };
            // M118: opt-in native host-timing diagnostic (BLOOD_M118_HOST_TIMING=1, default off). Captures the
            // SAME DecodeHostTiming counters stock's --decode-timing reports, per Blood request/thread. The
            // verifier's execution.cpp marks peer/copy sync(0), profile read(1), host sample(2), run tail(3),
            // run entry(11), stage+ple(12), graph launch(15) on decode_gaps() -> DecodeHostTiming::current
            // during decode_window; solo.cpp marks draft launch(7)/wait(8) during draft_begin. A per-request
            // DecodeHostTiming Scope makes those marks land here (stock marks them on its own host_timing_).
            // The bridge marks the host-loop phases stock's decode_loop.hpp marks: window setup(19), commit(4),
            // observe(17), emit(5). One JSON line per request after the m108 line: the phase ms sums + verify
            // total/count/p50/p95/p99/max (the per-window decode_window walls) + W/from_sfx/K. No per-window
            // log; mark() is one chrono read + accumulate, the verify vector one push per window - off =
            // identical output and no line, on = one line. The Scope is set for the whole request decode.
            const char* m118_env = std::getenv("BLOOD_M118_HOST_TIMING");
            const bool m118 = m118_env != nullptr && std::string(m118_env) == "1";
            basalt::core::DecodeHostTiming m118_ht{};
            // M118 fix: the Scope is set only when the diagnostic is on - off passes nullptr, so
            // DecodeHostTiming::current stays null and the verifier's/solo's mark() calls are no-ops (no hidden
            // mark timing when off). On, current=&m118_ht and the marks land here exactly as in stock's
            // host_timing_. (DecodeHostTiming::mark returns early on current==nullptr, decode_host_timing.hpp:40.)
            basalt::core::DecodeHostTiming::Scope m118_scope(m118 ? &m118_ht : nullptr);
            std::vector<double> m118_verify_ms;
            if (m118) m118_verify_ms.reserve((size_t) req.max_new + 8);
            using M118HT = basalt::core::DecodeHostTiming;
            auto m118mark = [&](int ph) { if (m118) M118HT::mark(ph); };
            auto m118verify = [&](M108Clock::time_point t0) { if (m118) m118_verify_ms.push_back(m108_ns(t0, M108Clock::now()) / 1e6); };
            if (generic_draft) {
                // The native generic session is deliberately separate from Qwen's
                // policy, prefix reuse, graph timings, and adaptive scheduling.
                namespace gd = basalt::bridge::generic_draft;
                namespace mf26 = basalt::core::mf26;
                namespace mf27 = basalt::core::mf27;
                const bool gemma = b->generic_draft == gd::Family::Gemma4;
                const bool mf_gate = gemma ? mf27::blood_mf27_enabled() : mf26::blood_mf26_enabled();
                const uint64_t pre = gemma ? mf27::call_count() : mf26::call_count();
                const auto stop = [&] { return b->cancel.load() || b->quit.load(); };
                const auto commit = [&](int keep) {
                    basalt::model::ModelSession* peer = &session;
                    return session.decode_kept(&peer, &keep, 1);
                };
                const auto r = gd::generate(session, prev, p, b->max_context, req.max_new, b->generic_draft_cap,
                                            b->vocab, b->eos_ids, stop, commit,
                                            [&](int32_t token) { return bb88_generic_emit(b, token); });
                const uint64_t post = gemma ? mf27::call_count() : mf26::call_count();
                // last_status is worker-thread local. Its default Ok is not proof
                // of a call; -1 means no enabled attempt was observed.
                const int last_mf = gemma ? (int) mf27::last_status() : (int) mf26::last_status();
                const int mf_status = mf_gate && r.launches > 0 && (post > pre || last_mf != 0) ? last_mf : -1;
                std::fprintf(stderr, "bb88 generic draft: req=%lld family=%s mf_gate=%d mf_success_delta=%llu "
                    "mf_last_status=%d launches=%lld empty=%lld offered=%lld accepted=%lld windows=%lld "
                    "emitted=%lld terminal=%d model_status=%d\n", req_no, gemma ? "gemma4" : "mistral5", (int) mf_gate,
                    (unsigned long long) (post >= pre ? post - pre : 0), mf_status,
                    (long long) r.launches, (long long) r.empty, (long long) r.offered,
                    (long long) r.accepted, (long long) r.windows, (long long) r.emitted, (int) r.end, (int) r.model_status);
                std::fflush(stderr);
                p = r.pos;
                eos_hit = r.end == gd::End::Eos;
                cancelled = r.end == gd::End::Cancelled;
                fail = r.error;
                draft_offered = r.offered;
                draft_accepted = r.accepted;
                spec_windows = (int) r.windows;
                width_sum = r.rows;
            } else if (b->spec_mode) {
                // M99: the native speculative path over the real session. The first window is one row
                // (the decode_loop's fold shape: fold_p0 = n - 1, the first window holds the prompt's
                // last token alone) - it emits the first generated token and sets the solo state the
                // drafts read from. Every later window: dflash2 drafts (draft_begin/draft_end), the
                // verifier confirms (decode_window + tree_accepted), the kept rows commit
                // (decode_kept), and the decode_loop's own reply arithmetic (bb88_spec_window_reply)
                // decides emit/keep/eos. Greedy (sampling null), the default behaviour unchanged.
                const int mw = session.max_window();
                const int T_cap = (int) std::min<int64_t>((int64_t) (1 + b->spec_width),
                                                          (int64_t) std::max(1, mw));
                m93_log("decode begin (spec mode width=" + std::to_string(b->spec_width) +
                        " max_window=" + std::to_string(mw) + ")");
                // M113/M114: the launch/sync diagnostic's events, created once per request on the idle
                // device, recorded on the verifier's cs_ (b->m113_cs, the qwen4exp open's
                // session.batch_stream()); the generic route leaves it null, so the events fall back to the
                // legacy default stream there. cs_/sh_cs_ are cudaStreamNonBlocking, so legacy default-stream
                // (0) events would NOT bracket the verifier's device work - cs_ does.
                cudaStream_t m113_cs = b->m113_cs ? b->m113_cs : (cudaStream_t) 0;
                cudaEvent_t m113_ev0 = nullptr, m113_ev1 = nullptr;
                if (m113_dev) { cudaEventCreate(&m113_ev0); cudaEventCreate(&m113_ev1); }
                {   // the first one-row window: anchor -> the first generated token, no drafts.
                    int32_t g0 = 0;
                    basalt::model::DecodeRequest d;
                    d.tokens = &prev; d.n_tokens = 1; d.pos = p; d.next_token = &g0; d.sampling = m112_sampling ? &m112_sp : nullptr;
                    if (m122_row_hash) d.logits = b->m122_logits.data();   // M122: the first-next head logits
                    m118mark(-1);
                    const auto m118_fv0 = M108Clock::now();
                    const basalt::model::Result r = session.decode_window(d);
                    m118verify(m118_fv0);
                    if (!r.ok()) fail = "decode_window: " + r.message;
                    else {
                        if (m122_row_hash) m122_log_logits(0, p, 1, g0);   // M122: first window, first-next logits before the first generated token
                        basalt::model::ModelSession* kept_ss[1] = { &session };
                        const int kept[1] = { 1 };
                        m118mark(-1);
                        const basalt::model::Result kr = session.decode_kept(kept_ss, kept, 1);
                        m118mark(M118HT::kCommit);
                        if (!kr.ok()) fail = "decode_kept: " + kr.message;
                        else {
                            m118mark(-1);
                            bb88_ring_push(b, g0);
                            if (m120) b->m120_gen.push_back(g0);   // M120: the first generated token is committed
                            m118mark(M118HT::kEmit);
                            steps_done = 1;
                            ++spec_windows;
                            width_sum += 1;   // the first window is one row (M100 real-width sum)
                            m93_log("first token");
                            prev = g0; p += 1;
                            if (std::find(b->eos_ids.begin(), b->eos_ids.end(), (int64_t) g0) != b->eos_ids.end())
                                eos_hit = true;
                        }
                    }
                }
                int64_t produced = steps_done;   // the first window emitted one token
                if (b->adaptive && b->policy) {
                    // M100: the adaptive verify width - the stock decode_loop's mechanism (decode_loop.hpp's
                    // draft_window / SessionRequest::draft_window's greedy path). Each window: dflash2 drafts
                    // (draft_begin/draft_end; the may_verify need trims production to what the policy could
                    // verify), then DraftPolicy::window picks how many of the drafted chances to verify from
                    // their stated confidences, the verifier confirms (decode_window + tree_accepted), the kept
                    // rows commit (decode_kept), and the policy observes the round (observe_window +
                    // observe_round) so it learns this machine across requests. Greedy output is unchanged:
                    // the verify confirms the greedy argmax regardless of the width, so the token sequence
                    // equals the fixed-width and 1-row paths (the M98 baseline) - only offered/width change.
                    const int max_drafts = std::max(1, std::min(b->spec_width, session.max_window() - 1));
                    using M100Clock = std::chrono::steady_clock;
                    while (fail.empty() && !eos_hit && produced < req.max_new && !cancelled) {
                        if (b->quit.load(std::memory_order_acquire)) { cancelled = true; break; }
                        if (b->cancel.load(std::memory_order_acquire)) { cancelled = true; break; }
                        const int limit = session.window_limit(p);
                        const int64_t room = limit > 0 ? std::min<int64_t>(b->max_context - p, limit)
                                                       : b->max_context - p;
                        if (room < 2) break;   // no room for a draft window
                        const auto m108_win0 = M108Clock::now();
                        m118mark(-1);
                        // M116: the stock-equivalent draft return cap. Stock's draft_end max is
                        // max_window()-1 (session_runtime.hpp:370); solo_draft ignores draft_begin's n
                        // (solo.cpp:287), so this is the binding cap on n_drafted. Default (off) keeps the
                        // bridge's n_ask = min(spec_width, max_window()-1), room-bound.
                        const int mw1 = session.max_window() - 1;
                        const int n_ask = m116_cap ? mw1
                                                  : (int) std::min<int64_t>((int64_t) max_drafts, room - 1);
                        const auto m108_t0 = M108Clock::now();
                        const basalt::model::Result dr = session.draft_begin(prev, p, n_ask);
                        if (m108p) ph_draft_begin += m108_ns(m108_t0, M108Clock::now());
                        if (!dr.ok()) { fail = "draft_begin: " + dr.message; break; }
                        int32_t drafts[1 + basalt::kernels::kVerifyMaxT];
                        float conf[1 + basalt::kernels::kVerifyMaxT];
                        int n_drafted = 0;
                        basalt::model::ModelSession::DraftNeed need =
                            [pb = b->policy.get()](const float* c, int j, int nn) { return pb->may_verify(c, j, nn); };
                        const auto m108_t1 = M108Clock::now();
                        const basalt::model::Result de = session.draft_end(drafts, conf, n_ask, n_drafted, need);
                        if (m108p) ph_draft_end += m108_ns(m108_t1, M108Clock::now());
                        if (!de.ok()) { fail = "draft_end: " + de.message; break; }
                        // the policy's window from the drafted chances (the stock draft_window's greedy path)
                        // M113: the stock draft_window's high-confidence fast path (session_request.cpp:39-40):
                        // when the first drafted chance exceeds 1.5 the stock takes the full width (the drafts
                        // plus the anchor, capped by most_rows) instead of asking the policy. The bridge lacked
                        // it, so on a confident draft it picked a narrower window than stock (offered略低).
                        const int T_want = (m113_stock && n_drafted > 0 && conf[0] > 1.5f)
                            ? (int) std::max<int64_t>(1, std::min<int64_t>((int64_t) n_drafted + 1, room))
                            : (n_drafted > 0 ? b->policy->window(conf, n_drafted) : 1);
                        // B27-DraftWidthOwner: the width pick's source for this window (0/1/2); the
                        // policy's own witness (window() ran just above when n_drafted > 0).
                        int dw_src = 0;
                        if (n_drafted > 0) dw_src = b->policy->window_src_last();
                        dw_blood_local += (dw_src == 1) ? 1 : 0;
                        dw_src_last = dw_src;
                        int n_ver = std::min(std::max(T_want - 1, 0), n_drafted);
                        n_ver = std::min(n_ver, (int) room - 1);
                        const int Tw = 1 + n_ver;
                        int32_t window[1 + basalt::kernels::kVerifyMaxT];
                        window[0] = prev;
                        for (int i = 0; i < n_ver; ++i) window[1 + i] = drafts[i];
                        int32_t outv[1 + basalt::kernels::kVerifyMaxT];
                        int tree_acc = -1;
                        basalt::model::DecodeRequest d;
                        d.tokens = window; d.n_tokens = Tw; d.pos = p;
                        d.output_remaining = req.max_new - produced;
                        d.drawn_drafts = (n_ver > 0);
                        if (Tw > 1) d.row_tokens = outv; else d.next_token = &outv[0];
                        d.sampling = m112_sampling ? &m112_sp : nullptr;   // greedy
                        d.tree_accepted = (n_ver > 0) ? &tree_acc : nullptr;
                        if (m122_row_hash) d.logits = b->m122_logits.data();   // M122
                        m118mark(M118HT::kWindowSetup);
                        const auto w0 = M100Clock::now();
                        const auto m108_t2 = M108Clock::now();
                        if (m113_dev) cudaEventRecord(m113_ev0, m113_cs);
                        const basalt::model::Result r = session.decode_window(d);
                        m118verify(m108_t2);
                        if (m113_dev) {
                            cudaEventRecord(m113_ev1, m113_cs);
                            cudaEventSynchronize(m113_ev1);
                            float dev_ms = 0.0f;
                            cudaEventElapsedTime(&dev_ms, m113_ev0, m113_ev1);
                            ph_verify_dev += (int64_t) (dev_ms * 1e6);
                        }
                        if (m108p) {
                            const int64_t vns = m108_ns(m108_t2, M108Clock::now());
                            ph_verify += vns;
                            if (vns < ph_verify_min) ph_verify_min = vns;
                            if (vns > ph_verify_max) ph_verify_max = vns;
                            if (Tw >= 1 && Tw <= 15) { ++m108_tw_hist[Tw]; m108_v_ns_hist[Tw] += vns; }
                        }
                        if (!r.ok()) { fail = "decode_window: " + r.message; break; }
                        if (m122_row_hash) m122_log_logits(spec_windows, p, Tw, outv[0]);   // M122: per-window first-next logits
                        int spec_reply_src = 0;
                        const bb88_spec_win rr = bb88_spec_reply_decide(window, outv, Tw, tree_acc,
                                                                          produced, req.max_new, b->eos_ids, &spec_reply_src);
                        spec_blood_local += (spec_reply_src == 1) ? 1 : 0;
                        spec_src_last = spec_reply_src;
                        basalt::model::ModelSession* kept_ss[1] = { &session };
                        const int kept[1] = { rr.keep };
                        m118mark(-1);
                        const auto m108_t3 = M108Clock::now();
                        const basalt::model::Result kr = session.decode_kept(kept_ss, kept, 1);
                        m118mark(M118HT::kCommit);
                        if (m108p) ph_commit += m108_ns(m108_t3, M108Clock::now());
                        if (!kr.ok()) { fail = "decode_kept: " + kr.message; break; }
                        // M113: the stock observe ms (session_request.cpp:227) - the whole window's wall from
                        // its start (m108_win0, before the draft) minus this window's graph-capture time, and
                        // 0 when the window is cold, so the policy learns the true per-window cost rather than
                        // one inflated by a capture spike. The bridge's default round_ms was (now - w0): the
                        // verify+commit wall only, capture included, which taught the policy a higher cost and
                        // so a narrower width than stock (offered略低).
                        const double round_ms = m113_stock
                            ? (session.window_cold() ? 0.0
                               : std::chrono::duration<double, std::milli>(M108Clock::now() - m108_win0).count()
                                 - session.window_capture_ms())
                            : std::chrono::duration<double, std::milli>(M100Clock::now() - w0).count();
                        // the policy learns this round (the stock observe_policy's neural path): the window's
                        // chances, its accepted drafts, and the round's time.
                        m118mark(-1);
                        const auto m108_t4 = M108Clock::now();
                        // M113: the stock observe order (session_request.cpp:229 observe_round, then :232
                        // observe_window). The bridge had window before round; the stock round-first order is
                        // what the policy's regime timing expects.
                        if (m113_stock) {
                            b->policy->observe_round(true, true, Tw, rr.accepted + 1, round_ms);
                            b->policy->observe_window(conf, Tw, rr.accepted, round_ms);
                        } else {
                            b->policy->observe_window(conf, Tw, rr.accepted, round_ms);
                            b->policy->observe_round(true, true, Tw, rr.accepted + 1, round_ms);
                        }
                        if (m108p) ph_observe += m108_ns(m108_t4, M108Clock::now());
                        m118mark(M118HT::kObserve);
                        draft_offered += (Tw - 1);
                        draft_accepted += rr.accepted;
                        width_sum += Tw;
                        ++spec_windows;
                        m118mark(-1);
                        const auto m108_t5 = M108Clock::now();
                        for (int i = 0; i < rr.emit; ++i) { bb88_ring_push(b, outv[i]); if (m120) b->m120_gen.push_back(outv[i]); }
                        m118mark(M118HT::kEmit);
                        if (m108p) ph_ring += m108_ns(m108_t5, M108Clock::now());
                        produced += rr.emit;
                        prev = outv[rr.keep - 1];
                        p += rr.keep;
                        if (m108p) ph_window_total += m108_ns(m108_win0, M108Clock::now());
                        if (rr.eos) { eos_hit = true; break; }
                    }
                } else {
                    // M99: the fixed verify width (spec_width-1 drafts every window).
                    while (fail.empty() && !eos_hit && produced < req.max_new && !cancelled) {
                        if (b->quit.load(std::memory_order_acquire)) { cancelled = true; break; }
                        if (b->cancel.load(std::memory_order_acquire)) { cancelled = true; break; }
                        int T = (int) std::min<int64_t>((int64_t) T_cap, b->max_context - p);
                        if (T < 2) break;   // no room for a draft window
                        const auto m108_win0 = M108Clock::now();
                        const int n_draft = T - 1;
                        const auto m108_t0 = M108Clock::now();
                        const basalt::model::Result dr = session.draft_begin(prev, p, n_draft);
                        if (m108p) ph_draft_begin += m108_ns(m108_t0, M108Clock::now());
                        if (!dr.ok()) { fail = "draft_begin: " + dr.message; break; }
                        int32_t drafts[basalt::kernels::kVerifyMaxT];
                        float conf[basalt::kernels::kVerifyMaxT];
                        int n_drafted = 0;
                        const auto m108_t1 = M108Clock::now();
                        const basalt::model::Result de = session.draft_end(drafts, conf, n_draft, n_drafted, nullptr);
                        if (m108p) ph_draft_end += m108_ns(m108_t1, M108Clock::now());
                        if (!de.ok()) { fail = "draft_end: " + de.message; break; }
                        int32_t window[1 + basalt::kernels::kVerifyMaxT];
                        window[0] = prev;
                        for (int i = 0; i < n_drafted; ++i) window[1 + i] = drafts[i];
                        const int Tw = 1 + n_drafted;
                        int32_t outv[1 + basalt::kernels::kVerifyMaxT];
                        int tree_acc = -1;
                        basalt::model::DecodeRequest d;
                        d.tokens = window; d.n_tokens = Tw; d.pos = p;
                        d.output_remaining = req.max_new - produced;
                        d.drawn_drafts = (n_drafted > 0);
                        d.row_tokens = outv;
                        d.sampling = m112_sampling ? &m112_sp : nullptr;   // greedy
                        d.tree_accepted = &tree_acc;
                        if (m122_row_hash) d.logits = b->m122_logits.data();   // M122
                        m118mark(-1);
                        const auto m108_t2 = M108Clock::now();
                        if (m113_dev) cudaEventRecord(m113_ev0, m113_cs);
                        const basalt::model::Result r = session.decode_window(d);
                        m118verify(m108_t2);
                        if (m113_dev) {
                            cudaEventRecord(m113_ev1, m113_cs);
                            cudaEventSynchronize(m113_ev1);
                            float dev_ms = 0.0f;
                            cudaEventElapsedTime(&dev_ms, m113_ev0, m113_ev1);
                            ph_verify_dev += (int64_t) (dev_ms * 1e6);
                        }
                        if (m108p) {
                            const int64_t vns = m108_ns(m108_t2, M108Clock::now());
                            ph_verify += vns;
                            if (vns < ph_verify_min) ph_verify_min = vns;
                            if (vns > ph_verify_max) ph_verify_max = vns;
                            if (Tw >= 1 && Tw <= 15) { ++m108_tw_hist[Tw]; m108_v_ns_hist[Tw] += vns; }
                        }
                        if (!r.ok()) { fail = "decode_window: " + r.message; break; }
                        if (m122_row_hash) m122_log_logits(spec_windows, p, Tw, outv[0]);   // M122: per-window first-next logits
                        int spec_reply_src = 0;
                        const bb88_spec_win rr = bb88_spec_reply_decide(window, outv, Tw, tree_acc,
                                                                          produced, req.max_new, b->eos_ids, &spec_reply_src);
                        spec_blood_local += (spec_reply_src == 1) ? 1 : 0;
                        spec_src_last = spec_reply_src;
                        basalt::model::ModelSession* kept_ss[1] = { &session };
                        const int kept[1] = { rr.keep };
                        m118mark(-1);
                        const auto m108_t3 = M108Clock::now();
                        const basalt::model::Result kr = session.decode_kept(kept_ss, kept, 1);
                        m118mark(M118HT::kCommit);
                        if (m108p) ph_commit += m108_ns(m108_t3, M108Clock::now());
                        if (!kr.ok()) { fail = "decode_kept: " + kr.message; break; }
                        draft_offered += (Tw - 1);
                        draft_accepted += rr.accepted;
                        width_sum += Tw;
                        ++spec_windows;
                        m118mark(-1);
                        const auto m108_t5 = M108Clock::now();
                        for (int i = 0; i < rr.emit; ++i) { bb88_ring_push(b, outv[i]); if (m120) b->m120_gen.push_back(outv[i]); }
                        m118mark(M118HT::kEmit);
                        if (m108p) ph_ring += m108_ns(m108_t5, M108Clock::now());
                        produced += rr.emit;
                        prev = outv[rr.keep - 1];
                        p += rr.keep;
                        if (m108p) ph_window_total += m108_ns(m108_win0, M108Clock::now());
                        if (rr.eos) { eos_hit = true; break; }
                    }
                }
                m93_log("decode end spec windows=" + std::to_string(spec_windows) +
                        " offered=" + std::to_string(draft_offered) + " accepted=" + std::to_string(draft_accepted) +
                        " width_sum=" + std::to_string(width_sum) + (b->adaptive ? " adaptive" : " fixed") +
                        (eos_hit ? " eos" : "") + (cancelled ? " cancelled" : "") +
                        (fail.empty() ? "" : " fail=" + fail));
                if (m113_dev) { cudaEventDestroy(m113_ev0); cudaEventDestroy(m113_ev1); }
                if (m108p) {
                    // M108: one aggregate line per request (no per-token logging). t_other = the window wall
                    // minus the six timed phases: policy->window, the window build, the reply arithmetic, loop.
                    // M108b: v_min/v_mean/v_max = the per-window verify (decode_window) ms spread; tw_hist =
                    // the verify-width (Tw) histogram, counts for Tw=1..15. Together they show whether a
                    // fixture's verify is uniform or bimodal (a cold first request capturing per-width solo
                    // graphs) and give the actual width distribution to compare against stock.
                    const int64_t ph_other = ph_window_total - (ph_draft_begin + ph_draft_end + ph_verify +
                                                                 ph_commit + ph_observe + ph_ring);
                    char m108_hist[160];
                    int m108_hp = 0;
                    m108_hist[m108_hp++] = '[';
                    for (int w = 1; w <= 15; ++w)
                        m108_hp += std::snprintf(m108_hist + m108_hp, sizeof m108_hist - (size_t) m108_hp,
                                                 "%d%s", m108_tw_hist[w], w < 15 ? "," : "]");
                    // M112: the per-width MEAN verify (ms) - v_wmean=w:ms for each width that ran. The
                    // per-width verify evidence: whether a fixture's spike concentrates in one width (e.g.
                    // the adaptive policy's narrow Tw=1/2 windows on a low-acceptance case) or is uniform
                    // across widths, alongside v_min/v_mean/v_max and tw_hist.
                    char m108_vwmean[192];
                    int m108_vhp = 0;
                    m108_vwmean[m108_vhp++] = '[';
                    bool m108_any_w = false;
                    for (int w = 1; w <= 15; ++w) if (m108_tw_hist[w] > 0) {
                        if (m108_any_w)
                            m108_vhp += std::snprintf(m108_vwmean + m108_vhp, sizeof m108_vwmean - (size_t) m108_vhp, ",");
                        m108_vhp += std::snprintf(m108_vwmean + m108_vhp, sizeof m108_vwmean - (size_t) m108_vhp,
                                                  "%d:%.2f", w, (double) m108_v_ns_hist[w] / (double) m108_tw_hist[w] / 1e6);
                        m108_any_w = true;
                    }
                    m108_vwmean[m108_vhp++] = ']';
                    m108_vwmean[m108_vhp] = 0;
                    const double v_mean = spec_windows > 0 ? (double) ph_verify / (double) spec_windows / 1e6 : 0.0;
                    const double v_min = ph_verify_min == INT64_MAX ? 0.0 : (double) ph_verify_min / 1e6;
                    const double v_max = (double) ph_verify_max / 1e6;
                    // M113: the DEVICE verify mean (CUDA events around decode_window) vs v_mean the host
                    // wall. v_dev << v_mean = a host sync/launch stall; v_dev ~ v_mean = the device verify.
                    // -1 when BLOOD_M113_DEV_TIMING is off.
                    const double v_dev_mean = (m113_dev && spec_windows > 0)
                        ? (double) ph_verify_dev / (double) spec_windows / 1e6 : -1.0;
                    std::fprintf(stderr,
                        "m108 phase: req=%lld windows=%d grow=%lld t_draft_begin=%.3f t_draft_end=%.3f t_verify=%.3f "
                        "t_commit=%.3f t_observe=%.3f t_ring=%.3f t_window=%.3f t_other=%.3f "
                        "v_min=%.3f v_mean=%.3f v_max=%.3f v_dev_mean=%.3f tw_hist=%s v_wmean=%s (ms, %s)\n",
                        (long long) req_no, spec_windows, (long long) width_sum,
                        ph_draft_begin / 1e6, ph_draft_end / 1e6, ph_verify / 1e6,
                        ph_commit / 1e6, ph_observe / 1e6, ph_ring / 1e6, ph_window_total / 1e6,
                        ph_other / 1e6, v_min, v_mean, v_max, v_dev_mean, m108_hist, m108_vwmean, b->adaptive ? "adaptive" : "fixed");
                    std::fflush(stderr);
                }
                if (m118) {
                    // M118: one JSON line per request - the same native host-timing counters stock's
                    // --decode-timing reports. ms[] are the DecodeHostTiming phase sums (peer/copy sync, draft
                    // launch/wait, graph launch, commit, emit, observe, window setup, run entry, stage+ple,
                    // profile read, host sample, run tail); verify_total_ms/count/p50/p95/p99/max are the
                    // per-window decode_window walls. W = windows, from_sfx=0 (the bridge has no suffix
                    // drafter), K = the skipped-launch count (stock's K is its skipped launches, NOT a session
                    // count; the bridge's df_on block draft has no skip path - solo_draft_block never sets
                    // solo_skipped_ - so K=0). Compare against stock's report.json verify percentiles
                    // + peer/copy sync avg.
                    const double v_total = std::accumulate(m118_verify_ms.begin(), m118_verify_ms.end(), 0.0);
                    const int v_count = (int) m118_verify_ms.size();
                    std::vector<double> v_sorted = m118_verify_ms;
                    std::sort(v_sorted.begin(), v_sorted.end());
                    auto vpct = [&](double q) -> double {
                        if (v_sorted.empty()) return 0.0;
                        size_t i = (size_t) (q * (double) (v_sorted.size() - 1) + 0.5);
                        return v_sorted[i];
                    };
                    const double v_max = v_sorted.empty() ? 0.0 : v_sorted.back();
                    std::fprintf(stderr,
                        "{\"m118\":\"host_timing\",\"req\":%lld,\"W\":%d,\"from_sfx\":0,\"K\":0,"
                        "\"verify_total_ms\":%.3f,\"verify_count\":%d,\"verify_p50_ms\":%.3f,\"verify_p95_ms\":%.3f,"
                        "\"verify_p99_ms\":%.3f,\"verify_max_ms\":%.3f,"
                        "\"peer_copy_sync_ms\":%.3f,\"profile_read_ms\":%.3f,\"host_sample_ms\":%.3f,\"run_tail_ms\":%.3f,"
                        "\"commit_ms\":%.3f,\"emit_ms\":%.3f,\"draft_stage_ms\":%.3f,\"draft_launch_ms\":%.3f,"
                        "\"draft_wait_ms\":%.3f,\"draft_sync_ms\":%.3f,\"run_entry_ms\":%.3f,\"stage_ple_ms\":%.3f,"
                        "\"dm_sync_ms\":%.3f,\"peer_launch_ms\":%.3f,\"graph_launch_ms\":%.3f,\"adapt_join_ms\":%.3f,"
                        "\"observe_ms\":%.3f,\"apply_pending_ms\":%.3f,\"window_setup_ms\":%.3f}\n",
                        (long long) req_no, spec_windows, v_total, v_count,
                        vpct(0.50), vpct(0.95), vpct(0.99), v_max,
                        m118_ht.ms[0], m118_ht.ms[1], m118_ht.ms[2], m118_ht.ms[3],
                        m118_ht.ms[M118HT::kCommit], m118_ht.ms[M118HT::kEmit], m118_ht.ms[6], m118_ht.ms[M118HT::kDraftLaunch],
                        m118_ht.ms[M118HT::kDraftWait], m118_ht.ms[9], m118_ht.ms[11], m118_ht.ms[12],
                        m118_ht.ms[13], m118_ht.ms[14], m118_ht.ms[15], m118_ht.ms[M118HT::kAdaptJoin],
                        m118_ht.ms[M118HT::kObserve], m118_ht.ms[M118HT::kApplyPending], m118_ht.ms[M118HT::kWindowSetup]);
                    std::fflush(stderr);
                }
            } else {
                m93_log("decode begin");
                for (int step = 0; step < req.max_new; ++step) {
                    if (b->quit.load(std::memory_order_acquire)) { cancelled = true; break; }
                    if (b->cancel.load(std::memory_order_acquire)) { cancelled = true; break; }
                    int32_t g = 0;
                    basalt::model::DecodeRequest d;
                    d.tokens = &prev;
                    d.n_tokens = 1;
                    d.pos = p;
                    d.next_token = &g;
                    if (m122_row_hash) d.logits = b->m122_logits.data();   // M122: the first-next head logits
                    const basalt::model::Result r = session.decode_window(d);
                    if (!r.ok()) { fail = "decode_window: " + r.message; break; }
                    if (m122_row_hash) m122_log_logits(step, p, 1, g);   // M122: greedy one-row window
                    // M93: commit the window's kept row to the main sequence, as the serve loop's decode_kept
                    // does (session.cpp:209 -> solo_kept -> ver.commit_defer). Without this the solo windows'
                    // rows never commit: the slot's KV/GDN/PLE state never advances past the prompt read and
                    // every later window reads stale state. One-row window, greedy (no drafts): kept = 1.
                    basalt::model::ModelSession* kept_ss[1] = { &session };
                    const int kept[1] = { 1 };
                    const basalt::model::Result kr = session.decode_kept(kept_ss, kept, 1);
                    if (!kr.ok()) { fail = "decode_kept: " + kr.message; break; }
                    bb88_ring_push(b, g);
                    if (m120) b->m120_gen.push_back(g);   // M120: the greedy one-row window's token is committed
                    if (step == 0) m93_log("first token");
                    steps_done = step + 1;
                    prev = g;
                    p += 1;
                    if (std::find(b->eos_ids.begin(), b->eos_ids.end(), (int64_t)g) != b->eos_ids.end()) { eos_hit = true; break; }
                }
                m93_log("decode end steps=" + std::to_string(steps_done) +
                        (eos_hit ? " eos" : "") + (cancelled ? " cancelled" : "") +
                        (fail.empty() ? "" : " fail=" + fail));
            }
            {
                std::lock_guard<std::mutex> g(b->m);
                b->draft_offered += draft_offered;
                b->draft_accepted += draft_accepted;
                b->spec_windows += spec_windows;
                b->spec_width_sum += width_sum;
                b->spec_reply_blood += spec_blood_local;   // B27-SpecReplyOwner
                b->spec_reply_last_src = spec_src_last;    // B27-SpecReplyOwner
                b->draft_width_blood += dw_blood_local;    // B27-DraftWidthOwner
                b->draft_width_last_src = dw_src_last;     // B27-DraftWidthOwner
            }
            if (fail.empty() && !cancelled && !eos_hit && p > b->max_context) fail = "the window passed max_context";
            // M121 (fixes M120's off-by-one): record the committed history for the next request's prefix
            // reuse. decode_kept -> solo_kept -> ver.commit_defer(keep) commits keep INPUT rows per window
            // (the anchor + accepted drafts), NOT the sampled outputs: the first window's d.next_token g0 is
            // solo_out[n_tokens-1] (the sampled output), emitted but NOT committed - it is the NEXT window's
            // anchor. So with G emitted tokens (p ends at n-1+G), the committed token sequence is
            // prompt[0..n-1] + generated[0:G-1] (n + G - 1 tokens): the LAST emitted token generated[G-1]
            // is the next anchor at position p (no window processed it as an input row), so it is NOT in the
            // slot's KV/GDN/PLE. M120 wrongly took H = prompt + all G emitted (m120_P = n+G), one too many.
            // Correct: H = prompt + m120_gen[0:G-1], m120_P = n+G-1 == p (enforced below). Valid only on a
            // clean completion (decode ran, no fail, no cancel); otherwise invalidated. Single slot: only
            // the last request's history is kept. Rejected speculative rows are rolled back and absent.
            dynamic_hold=std::max(dynamic_hold,p);
            if (m120) {
                const int64_t G = (int64_t) b->m120_gen.size();
                if (fail.empty() && !cancelled && m120_decoded && G >= 1) {
                    b->m120_H.clear();
                    b->m120_H.insert(b->m120_H.end(), req.tokens.begin(), req.tokens.end());
                    // the committed gen is generated[0:G-1]: the last emitted token is the next anchor, not committed.
                    b->m120_H.insert(b->m120_H.end(), b->m120_gen.begin(), b->m120_gen.begin() + (G - 1));
                    b->m120_P = (int64_t) b->m120_H.size();   // = n + G - 1
                    // enforce p == |H|: p ends at n-1+G (each window advances p by its kept rows, sum(keep)==G
                    // since keep==emit per window), and |H| = n + (G-1) = n+G-1 = p. A mismatch is an
                    // off-by-one bug -> invalidate rather than reuse a wrong prefix.
                    if (p != b->m120_P) {
                        m93_log("m120: p=" + std::to_string(p) + " != m120_P=" + std::to_string(b->m120_P) +
                                " (G=" + std::to_string(G) + ") - off-by-one, invalidate");
                        b->m120_valid = false;
                        b->m120_P = 0;
                        b->m120_H.clear();
                    } else {
                        b->m120_valid = true;
                    }
                } else {
                    b->m120_valid = false;
                    b->m120_P = 0;
                    b->m120_H.clear();
                    b->m120_gen.clear();
                }
            }
        }
        dynamic_hold=std::max(dynamic_hold,pos);
        b->dynamic_serial_hold=cancelled?std::max(b->dynamic_serial_hold,dynamic_hold):dynamic_hold;
        // M121: invalidation must fire even when the decode block was SKIPPED (a prefill fail / cancel /
        // quit before decode), or the slot state is uncertain (zero_slot may not have run, or the read was
        // partial). bb88_ring_push waits for room rather than dropping (ring_drops stays 0), so m120_gen is
        // complete; a quit mid-push is a cancel, covered by the m120_decoded/fail/cancel invalidation above.
        if (m120 && !m120_decoded) {
            b->m120_valid = false;
            b->m120_P = 0;
            b->m120_H.clear();
            b->m120_gen.clear();
        }

        lora_lease.end(); // base identity restored before any terminal is visible
        if (!fail.empty()) {
            host_diag.finish("request",req_no,false);
            bb88_set_err(b, fail);
            bb88_set_state(b, BB88_STATE_FAILED);
            return 1;
        }
        // Generating starts from a fresh position-zero prompt (or a one-row
        // position-zero anchor for a one-token prompt). Completed draft launches
        // have already been drained; keep only the model's reusable resources.
        if (generic_draft) session.between_requests();
        host_diag.finish("request",req_no,!cancelled);
        if (cancelled) {
            b->stats.cancelled++;
            bb88_set_state(b, BB88_STATE_CANCELLED);
        } else {
            bb88_set_state(b, BB88_STATE_DONE);
        }
    }
}

// The hook the patched dispatch.cpp calls: the real Engine + Session over the loaded context, then the
// mailbox loop on this thread (the device-owning thread, inside the run_engine call).
// STRICT GATE: the hook exists only for a REAL bridge that passed the card gate. The mock arm never
// installs it and never calls dispatch - it is pure host (bb88_worker_mock).
// M93: Engine::warm_serving - the serve() warm sequence (serve.cpp:332-342) for the bridge's direct
// Session drive. Defined here (not serve.cpp) so the substrate lib stays untouched: it calls the
// engine's existing private warms, whose definitions are linked by upstream CMake. The bridge
// bypasses Engine::serve (its own mailbox loop drives the Session), so without this the first window's
// dflash2 commit is the window_gemm module's first launch on a turns/solo start - under
// CUDA_MODULE_LOADING=LAZY that launch loads the module and synchronizes with the context behind the
// window just launched, while the window waits for this same host to serve it (solo.cpp:73-83: "the
// launch waits for the window, the window for the launch"). The four warms run on the idle device,
// before the mailbox loop, exactly as Engine::serve runs them before run_session.
int qserve::Engine::warm_serving(qserve::Session& s) {
    // M231: per-stage instrumentation. The 094228/M231 real runs died right after the batch-graph
    // capture with bridge_err "run_engine threw: resource deadlock would occur: resource deadlock
    // would occur"; the last log line is warm_batch_graphs' "captured at the start", so the throw is
    // in a LATER stage (warm_dflash2_commit / warm_prompt_path) or the hook's prepare/tb_loop. This
    // names the exact stage + thread so one true run pinpoints it.
    const auto m231_tid = [] { std::ostringstream os; os << std::this_thread::get_id(); return os.str(); };
    auto m231_stage = [this, &m231_tid](const char* name, void (qserve::Engine::*fn)()) {
        std::fprintf(stderr, "m231 warm BEGIN %s tid=%s\n", name, m231_tid().c_str());
        try { (this->*fn)(); std::fprintf(stderr, "m231 warm END %s\n", name); }
        catch (const std::exception& e) {
            std::fprintf(stderr, "m231 warm THROW %s: %s tid=%s\n", name, e.what(), m231_tid().c_str());
            throw;
        } catch (...) {
            std::fprintf(stderr, "m231 warm THROW %s: <non-std> tid=%s\n", name, m231_tid().c_str());
            throw;
        }
    };
    std::fprintf(stderr, "m231 warm BEGIN set_slots tid=%s\n", m231_tid().c_str());
    slot_shared.set_slots(std::max(o.batch, 1)); // v0.12 Engine::serve initializes shared slot bookkeeping
    std::fprintf(stderr, "m231 warm END set_slots\n");
    m231_stage("warm_solo_graphs", &qserve::Engine::warm_solo_graphs);
    m231_stage("warm_batch_graphs", &qserve::Engine::warm_batch_graphs);
    m231_stage("warm_dflash2_commit", &qserve::Engine::warm_dflash2_commit);
    std::fprintf(stderr, "m231 warm BEGIN warm_prompt_path tid=%s\n", m231_tid().c_str());
    try {
        warm_prompt_path(s);     // the prompt path's modules + cuBLAS algorithm picks at chunk shapes
        std::fprintf(stderr, "m231 warm END warm_prompt_path\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "m231 warm THROW warm_prompt_path: %s tid=%s\n", e.what(), m231_tid().c_str());
        throw;
    } catch (...) {
        std::fprintf(stderr, "m231 warm THROW warm_prompt_path: <non-std> tid=%s\n", m231_tid().c_str());
        throw;
    }
    loan_return_ready_ = true;
    return 0;
}

// M164: the continuous-batching mailbox loop (REAL). N slots over ONE Engine; every pass advances
// EVERY busy slot by one unit (a prefill_chunk call, or one-row greedy decode window + commit), so
// the N sessions' tokens interleave on the one Engine - the stock o.batch slot contract
// (session_engine.cpp: one Session per slot over the shared weights) driven by the bridge. Each
// slot owns its request, its ring (poll), its cancel; a cancel of slot i touches only i. This is
// real multi-session concurrency on one Engine (N sessions decode interleaved), NOT the M162
// sequential shared lane (one exclusive owner at a time).
static int bb88_cb_loop(bb88_bridge* b, std::vector<std::unique_ptr<qserve::Session>>& sessions) {
    b->hook_reached.store(true);
    bb88_set_state(b, BB88_STATE_IDLE);
    const int N = b->batch_n;
    while (true) {
        bool any_busy = false;
        {
            std::unique_lock<std::mutex> g(b->m);
            for (int s = 0; s < N; ++s) {
                bb88_bridge::cb_slot& sl = *b->slots[s];
                if (sl.state != 1) continue;
                any_busy = true;
                qserve::Session& session = *sessions[s];
                if (sl.cancel.load() || b->quit.load(std::memory_order_acquire)) {
                    sl.state = 3; b->cb_active.fetch_sub(1); continue;
                }
                std::string fail;
                if (sl.in_prefill) {
                    if (sl.remaining > 0) {
                        const int64_t chunk = std::min(b->prefill_chunk, sl.remaining);
                        basalt::model::PrefillRequest pr;
                        pr.tokens = sl.req.tokens.data() + sl.pos;
                        pr.n_tokens = (int) chunk; pr.pos = sl.pos;
                        pr.total_tokens = (int) sl.remaining; pr.more = sl.remaining > chunk;
                        pr.stop = [&sl] { return sl.cancel.load(std::memory_order_acquire) != 0; };
                        // M173/M158: the cb/tb lane's per-slot prompt read rides the bridge-level GENI
                        // inbox (the per-slot request inbox is the labelled next increment): each
                        // record whose image_pad run intersects [sl.pos, sl.pos + chunk) becomes a
                        // PrefillImageSpan, exactly as the serial mailbox's.
                        std::vector<basalt::model::PrefillImageSpan> m173_tb_spans;
                        if (!b->geni_blob.empty()) {
                            const int64_t tb_end = sl.pos + chunk;
                            for (size_t k = 0; k < b->geni_recs.size() && k < b->geni_runs.size(); ++k) {
                                const int64_t rstart = k < b->geni_run_starts.size() ? b->geni_run_starts[k] : 0;
                                const int64_t rend = rstart + b->geni_runs[k];
                                if (rend <= sl.pos || rstart >= tb_end) continue;
                                const bb88_geni_rec& rec = b->geni_recs[k];
                                basalt::model::PrefillImageSpan span;
                                span.pos = rstart;
                                span.rows = (const float*)(b->geni_blob.data() + rec.offset + 20);
                                span.n_rows = rec.rows;
                                span.grid.nx = rec.nx;
                                span.grid.ny = rec.ny;
                                span.grid.w = rec.nx * 32;
                                span.grid.h = rec.ny * 32;
                                m173_tb_spans.push_back(span);
                            }
                            if (!m173_tb_spans.empty()) {
                                pr.images = m173_tb_spans.data();
                                pr.n_images = (int) m173_tb_spans.size();
                            }
                        }
                        const auto r = session.prefill_chunk(pr);
                        if (!r.ok()) fail = "prefill_chunk: " + r.message;
                        else { sl.pos += chunk; sl.remaining -= chunk; }
                    }
                    if (fail.empty() && sl.remaining <= 0) { session.end_prompt(); sl.in_prefill = false; }
                } else {
                    const bool eos = std::find(b->eos_ids.begin(), b->eos_ids.end(), (int64_t) sl.prev) != b->eos_ids.end();
                    if (sl.produced >= sl.req.max_new || (sl.produced > 0 && eos)) {
                        sl.state = 2; b->cb_active.fetch_sub(1); continue;
                    }
                    int32_t tok = 0;
                    basalt::model::DecodeRequest d;
                    d.tokens = &sl.prev; d.n_tokens = 1; d.pos = sl.p; d.next_token = &tok; d.sampling = nullptr;
                    const auto r = session.decode_window(d);
                    if (!r.ok()) fail = "decode_window: " + r.message;
                    else {
                        basalt::model::ModelSession* kept_ss[1] = { &session };
                        const int kept[1] = { 1 };
                        const auto kr = session.decode_kept(kept_ss, kept, 1);
                        if (!kr.ok()) fail = "decode_kept: " + kr.message;
                        else {
                            while (sl.ring_count == kRingCap && !b->quit.load(std::memory_order_acquire)) b->cv.wait(g);
                            sl.ring[(sl.ring_head + sl.ring_count) % kRingCap] = tok;
                            sl.ring_count++;
                            b->stats.emitted++;
                            sl.gen.push_back(tok);
                            sl.prev = tok; sl.p += 1; sl.produced += 1; sl.step += 1;
                        }
                    }
                }
                if (!fail.empty()) {
                    // M238: b->m is ALREADY held (the cb pass lock at the loop's top) - set b->err
                    // directly; bb88_set_err would re-enter the non-recursive mutex (the MSVC
                    // EDEADLK throw of m238_double_lock_fixture). The real per-slot failure is kept.
                    std::fprintf(stderr, "m238 cb slot %d (req %lld) FAILED: %s\n", s, (long long) sl.req_id, fail.c_str());
                    bb88_set_err_locked(b, "cb slot " + std::to_string(s) + " (req " + std::to_string(sl.req_id) + "): " + fail);
                    sl.state = 2; b->cb_active.fetch_sub(1);
                }
            }
        }
        if (b->quit.load(std::memory_order_acquire)) return 0;
        if (!any_busy) {
            std::unique_lock<std::mutex> g(b->m);
            b->cv.wait(g, [&] { return b->cb_active.load(std::memory_order_acquire) > 0 || b->quit.load(std::memory_order_acquire); });
            if (b->quit.load(std::memory_order_acquire)) return 0;
        }
    }
}





// M170: the TENSOR-LEVEL batched loop (REAL). N slots over ONE Engine; every pass collects ALL
// decode-ready busy slots' one-row greedy windows and runs them through stock's mature batch path
// in ONE call - ss[0]->decode_batch(ss, rq, n) (batch_driver.hpp:68, the same call batch_round.cpp
// makes for its groups) - then commits every slot's row in ONE decode_kept(ss, kept, n). That is
// the tensor-level batched decode pass: one batch through the model across N sessions' rows, NOT
// N per-session decode_window calls (M164's interleaving lane) and NOT the M162 sequential lane.
// Prompt reads stay per-slot prefill_chunk in this increment (stock batches prompt reads inside
// its rounds via the SlotWin machinery - the next increment). Each slot keeps its own request
// identity, KV/GDN/PLE (its Session), ring (poll), cancel and state.
// B.2 private validation opt-in: read-only process-wide success counters. No
// path, model input, token data, GPU identity or other environment is logged.
// These snapshots are not throughput metrics or evidence of unexercised branches.
static void bb88_b2_loader_trace(const char* phase) {
    using namespace basalt::core;
    std::fprintf(stderr,
        "b2 loader phase=%s m315=%llu m316=%llu m317=%llu m318=%llu m319=%llu m320=%llu m321=%llu m322=%llu m323=%llu m324=%llu m325=%llu buffered_plan=%llu buffered_finish=%llu\n",
        phase,
        (unsigned long long)m315::m315_calls(),
        (unsigned long long)m316::m316_calls(),
        (unsigned long long)m317::m317_calls(),
        (unsigned long long)m318::m318_calls(),
        (unsigned long long)m319_loader::m319_calls(),
        (unsigned long long)m320::m320_calls(),
        (unsigned long long)m321::m321_calls(),
        (unsigned long long)m322::m322_calls(),
        (unsigned long long)m323::m323_calls(),
        (unsigned long long)m324::m324_calls(),
        (unsigned long long)m325::calls(),
        (unsigned long long)sol_buffered::plan_calls(),
        (unsigned long long)sol_buffered::finish_calls());
    std::fflush(stderr);
}

#if defined(BLOOD_B3_OWNER_TRACE) && BLOOD_B3_OWNER_TRACE
static void bb88_b3_owner_trace(const char* phase) {
    std::fprintf(stderr,"b3 bridge phase=%s slot_calls=%llu conv_calls=%llu expert_calls=%llu\n",
        phase,(unsigned long long)basalt::core::sol_slot_kv::calls(),
        (unsigned long long)basalt::core::b3conv::calls(),(unsigned long long)basalt::core::m312::calls());
    std::fflush(stderr);
}
#endif

static int bb88_tb_loop(bb88_bridge* b, std::vector<std::unique_ptr<qserve::Session>>& sessions) {
    const char* b2_trace_env = std::getenv("BLOOD_B2_LOADER_TRACE");
    const bool b2_trace = b2_trace_env != nullptr && std::strcmp(b2_trace_env, "1") == 0;
    if (b2_trace) bb88_b2_loader_trace("ready");
#if defined(BLOOD_B3_OWNER_TRACE) && BLOOD_B3_OWNER_TRACE
    const char* b3_trace_env = std::getenv("BLOOD_B3_OWNER_TRACE");
    const bool b3_trace = b3_trace_env && std::strcmp(b3_trace_env,"1")==0;
    if (b3_trace) bb88_b3_owner_trace("ready");
#else
    constexpr bool b3_trace = false;
#endif
    b->dynamic_image_ready=!b->ds41_real_profile && b->mode==BB88_MODE_REAL && b->shared_role==0 && b->batch_n==1 && !b->tb_blood;
    b->hook_reached.store(true);
    bb88_set_state(b, BB88_STATE_IDLE);
    const int N = b->tb_n;
    std::string tb_fail;   // M238: the batch-decode failure reason (kept verbatim); fail-fast below.
    while (true) {
        bool any_busy = false;
        bool b2_drained = false;
        {
            std::unique_lock<std::mutex> g(b->m);
            b->tb_handoff.before_pass(b->cv, g, [&] {
                return b->quit.load(std::memory_order_acquire);
            });
            if(b->vision_box.phase==bb88_dynamic_image::Phase::Queued &&
               (!b->vision_async_id||bb88_dynamic_image::decode_boundary(b->slots))){
                if(b->quit.load()){bb88_dynamic_image_quit(b,sessions);return 0;}
                std::vector<basalt::model::ModelSession::ImageKvHold> holds;
                for(int i=0;i<N;++i){const auto& sl=*b->slots[i];
                    holds.push_back({std::max({(int64_t)sl.req.tokens.size(),sl.pos,sl.p}),sl.state==1});}
                bb88_dynamic_image::ActiveProof trace;
                auto* proof=bb88_dynamic_image::proof_enabled(b->vision_async_id)?&trace:nullptr;
                if(proof){
                    proof->ticket=b->vision_async_id;
                    for(int i=0;i<N;++i)if(holds[(size_t)i].active){
                        ++proof->active;proof->mask|=1ull<<i;
                        proof->produced+=(uint64_t)b->slots[(size_t)i]->produced;
                    }
                }
                const bool ok=b->vision_async_id
                    ?bb88_dynamic_image_run_with(b,*sessions[0],holds,g,[&](const auto& input,uint64_t cap){return bb88_dynamic_image::encode_active(*sessions[0],holds,input,cap,proof);},proof)
                    :bb88_dynamic_image_run(b,*sessions[0],g,holds);
                if(!ok){for(int i=0;i<N;++i)bb88_tb_text::terminalize(*sessions[i],*b->slots[i],b->cb_active,5);
                    b->state.store(BB88_STATE_FAILED);b->cv.notify_all();return 1;}
                continue;
            }
            std::vector<basalt::model::ModelSession*> ss;
            std::vector<basalt::model::DecodeRequest> rq;
            std::vector<int> slot_of;
            std::vector<bool> pref_of;      // true: this window is a stock prompt-READ window
            std::vector<int> chunks;        // the read window's row count (decode windows: 1)
            std::vector<int32_t> outs((size_t) N, 0);
            ss.reserve((size_t) N); rq.reserve((size_t) N); slot_of.reserve((size_t) N);
            const int active_at_start = b->cb_active.load(std::memory_order_acquire);
            for (int s = 0; s < N; ++s) {
                bb88_bridge::cb_slot& sl = *b->slots[s];
                if (sl.state != 1) continue;
                any_busy = true;
                qserve::Session& session = *sessions[s];
                if (sl.cancel.load() || b->quit.load(std::memory_order_acquire)) {
                    bb88_tb_text::terminalize(session, sl, b->cb_active, 3);
                    continue;
                }
                // B27-M170: the plan decision, once per request at the first prefill pass. The slot's
                // bound plan (bb88_tb_enqueue_with_plan) is validated against the bridge's config with
                // the serial lane's shared bb88_plan_consume (fixed-split chunk == prefill_chunk, large
                // flag == prefill_large, calls == the M101 arithmetic). Consumption additionally
                // requires the stock text read's shape - tb_stock_text on, no images, the sole active
                // slot, pos 0, a span above tb_short_read - because that is the read the plan's
                // chunk/call arithmetic drives (the step loop's per-call chunk = min(cap, remaining),
                // cap = tb_text_cap == prefill_chunk == the plan's chunk on a fixed split). A slot
                // whose read rides a different shape (the M251 batched reading window, the vision
                // slot's own prefill_chunk call, a short prompt below tb_short_read) falls back to
                // the native computation - the same source-2 exit the serial lane uses. The bridge's
                // plan counters (prefill_calls / chunk_last / last_src / blood) are the witness
                // bb88_prefill_plan_of reads, shared with the serial lane by construction.
                if (sl.in_prefill && !sl.plan_decided) {
                    sl.plan_decided = true;
                    const int64_t tb_prompt_n = (int64_t) sl.req.tokens.size();
                    int64_t pf_calls = 0, pf_chunk = 0;
                    int plan_src = bb88_plan_consume(sl.req, b, tb_prompt_n, &pf_calls, &pf_chunk);
                    const bool stock_shape = b->tb_stock_text && sl.req.geni_blob.empty() &&
                                             active_at_start == 1 && sl.pos == 0 &&
                                             sl.remaining > b->tb_short_read;
                    if (plan_src == 1 && !stock_shape) plan_src = 2;
                    if (plan_src != 1) {
                        if (bb88_prefill_plan(tb_prompt_n, b->prefill_chunk, b->prefill_large, &pf_calls, &pf_chunk) == BB88_RC_OK) {
                            plan_src = sl.req.plan_valid ? 2 : 0;
                        } else {
                            pf_calls = 0;
                            pf_chunk = 0;
                            plan_src = sl.req.plan_valid ? 2 : 0;
                        }
                    }
                    sl.plan_src = plan_src;
                    b->prefill_calls += pf_calls;
                    b->prefill_chunk_last = pf_chunk;
                    b->prefill_calls_last = pf_calls;
                    b->prefill_plan_last_src = plan_src;
                    if (plan_src == 1) b->prefill_plan_blood += 1;
                }
                if (sl.in_prefill && sl.remaining <= 0) { session.end_prompt(); sl.in_prefill = false; }
                if (sl.in_prefill) {
                    if (sl.stock_text_read.open || bb88_tb_text::start(
                            b->tb_stock_text, !sl.req.geni_blob.empty(), active_at_start,
                            sl.pos, sl.remaining, b->tb_short_read)) {
                        const int64_t at = sl.pos;
                        // B27-M170: a consumed large-read plan is ONE call for the whole span; the
                        // fixed-split plan's chunk equals tb_text_cap (validated at the decision), so
                        // the cap is unchanged there.
                        const int64_t step_cap = (sl.plan_src == 1 && sl.req.plan_large != 0) ? sl.remaining : b->tb_text_cap;
                        const auto tr = bb88_tb_text::step(session, sl.stock_text_read,
                            sl.req.tokens, sl.pos, sl.remaining, step_cap,
                            active_at_start > 1, [&] {
                                return sl.cancel.load(std::memory_order_acquire) != 0 ||
                                       b->quit.load(std::memory_order_acquire);
                            });
                        if (b->tb_trace) std::fprintf(stderr,
                            "b1 tb text read slot=%d pos=%lld next=%lld remaining=%lld state=%d\n",
                            s, (long long)at, (long long)sl.pos,
                            (long long)sl.remaining, (int)tr.status);
                        if (tr.status == bb88_tb_text::Status::Done) sl.in_prefill = false;
                        else if (tr.status == bb88_tb_text::Status::Cancelled) {
                            bb88_tb_text::terminalize(session, sl, b->cb_active, 3);
                        } else if (tr.status == bb88_tb_text::Status::Refused) {
                            bb88_tb_text::terminalize(session, sl, b->cb_active, 4);
                            bb88_set_err_locked(b, "tb text prefill refused: " + tr.error);
                        } else if (tr.status == bb88_tb_text::Status::Failed) {
                            bb88_tb_text::terminalize(session, sl, b->cb_active, 5);
                            bb88_set_err_locked(b, "tb text prefill: " + tr.error);
                            tb_fail = b->err;
                            break; // no other model operation once the session cannot go on
                        }
                    } else if (!sl.req.geni_blob.empty()) {
                        // M205/M176: a VISION slot's prompt read is its OWN prefill_chunk call carrying
                        // the slot's OWN GENI records as PrefillImageSpans - the per-slot fallback. The
                        // M172 batched reading window's DecodeRequest carries no images, so the vision
                        // slot does NOT join the batch (it is a real single-slot prefill, NOT an image
                        // tensor batch); N slots interleave, each carrying its own images, never a
                        // shared global inbox. The text slots' reading windows + every decode window
                        // still ride the ONE batched decode_batch pass below.
                        basalt::model::Result vr{};
                        bool vcancel = false;
                        if (sl.remaining > 0) {
                            const int64_t chunk = std::min(b->prefill_chunk, sl.remaining);
                            basalt::model::PrefillRequest pr;
                            pr.tokens = sl.req.tokens.data() + sl.pos;
                            pr.n_tokens = (int) chunk; pr.pos = sl.pos;
                            pr.total_tokens = (int) sl.remaining; pr.more = sl.remaining > chunk;
                            pr.stop = [&] {
                                return sl.cancel.load(std::memory_order_acquire) != 0 ||
                                       b->quit.load(std::memory_order_acquire);
                            };
                            // the slot's OWN records whose image_pad run intersects [sl.pos, sl.pos+chunk)
                            std::vector<basalt::model::PrefillImageSpan> m205_spans;
                            const int64_t v_end = sl.pos + chunk;
                            for (size_t k = 0; k < sl.req.geni_recs.size() && k < sl.req.geni_runs.size(); ++k) {
                                const int64_t rstart = k < sl.req.geni_run_starts.size() ? sl.req.geni_run_starts[k] : 0;
                                const int64_t rend = rstart + sl.req.geni_runs[k];
                                if (rend <= sl.pos || rstart >= v_end) continue;
                                const bb88_geni_rec& rec = sl.req.geni_recs[k];
                                basalt::model::PrefillImageSpan span;
                                span.pos = rstart;
                                span.rows = (const float*)(sl.req.geni_blob.data() + rec.offset + 20);
                                span.n_rows = rec.rows;
                                span.grid.nx = rec.nx;
                                span.grid.ny = rec.ny;
                                span.grid.w = rec.nx * 32;
                                span.grid.h = rec.ny * 32;
                                m205_spans.push_back(span);
                            }
                            if (!m205_spans.empty()) { pr.images = m205_spans.data(); pr.n_images = (int) m205_spans.size(); }
                            // Existing vision input/geometry unchanged. Track the actual prompt
                            // lifetime even when cancel clears the per-slot GENI bytes.
                            sl.vision_read.open = true;
                            vr = session.prefill_chunk(pr);
                            vcancel = pr.stop();
                            if (vr.ok() && !vcancel) { sl.pos += chunk; sl.remaining -= chunk; }
                        }
                        if (vcancel) {
                            bb88_tb_text::terminalize(session, sl, b->cb_active, 3);
                        } else if (!vr.ok()) {
                            const bool refused = vr.status == basalt::model::Status::Refused;
                            bb88_tb_text::terminalize(session, sl, b->cb_active, refused ? 4 : 5);
                            bb88_set_err_locked(b, "tb vision prefill: " + vr.message);
                            if (!refused) { tb_fail = b->err; break; }
                        } else if (sl.remaining <= 0) {
                            bb88_tb_text::close(session, sl.vision_read);
                            sl.in_prefill = false;
                        }
                    } else {
                        // M172: a TEXT slot's prompt chunk joins THIS round's batch as a stock reading
                        // window - the rebind_win_ptrs reading shape: the prompt tokens fed as forced
                        // rows (d.tokens = the chunk, d.n_tokens = its length, d.pos = the absolute
                        // position), row_tokens null, headless (no pick from a prompt row) -> next_token
                        // null. Stock's batch rounds mix prompt-read and decode windows in one batch.
                        // M251: chunk the text prompt read to the solo verify window width. stock's
                        // read_windows (slot_read.cpp:266-289) chunks the prompt to W = solo_max_t (solo) /
                        // kSegMaxT (batch); the run_begin guard (execution.cpp:248) rejects a non-series
                        // window wider than solo_max_t (= min(max_t_, solo_max_t_)). prefill_chunk=1024
                        // arrived as ONE window too wide for the solo path's guard - the width=1 reading
                        // slot's first window (T > solo_max_t with T != series_rows_=0). solo_read_width()
                        // = ver.solo_max_t() <= kVerifySegMaxT, so each reading window now fits the guard;
                        // the slot reads across multiple passes (sl.pos/sl.remaining advance per pass).
                        const int64_t read_w = session.solo_read_width();
                        const int64_t chunk = std::min(read_w > 0 ? read_w : b->prefill_chunk, sl.remaining);
                        std::fprintf(stderr, "m251 tb read slot=%d pos=%lld remaining=%lld prefill_chunk=%lld solo_read_width=%d chunk=%lld\n",
                                     s, (long long)sl.pos, (long long)sl.remaining, (long long)b->prefill_chunk, (int)read_w, (long long)chunk);
                        basalt::model::DecodeRequest d;
                        d.tokens = sl.req.tokens.data() + sl.pos;
                        d.n_tokens = (int) chunk; d.pos = sl.pos;
                        d.row_tokens = nullptr; d.next_token = nullptr;
                        d.sampling = nullptr;
                        ss.push_back(&session); rq.push_back(d); slot_of.push_back(s);
                        pref_of.push_back(true); chunks.push_back((int) chunk);
                    }
                } else {
                    const bool eos = std::find(b->eos_ids.begin(), b->eos_ids.end(), (int64_t) sl.prev) != b->eos_ids.end();
                    if (sl.produced >= sl.req.max_new || (sl.produced > 0 && eos)) {
                        sl.state = 2; b->cb_active.fetch_sub(1); continue;
                    }
                    // this slot joins THIS round's tensor batch: one-row greedy window (the shape
                    // batch_round.cpp's groups run: T=1 -> row_tokens null, next_token = the out row)
                    basalt::model::DecodeRequest d;
                    d.tokens = &sl.prev; d.n_tokens = 1; d.pos = sl.p; d.next_token = &outs[(size_t) s];
                    d.sampling = nullptr;
                    d.output_remaining = sl.req.max_new - sl.produced;
                    ss.push_back(&session); rq.push_back(d); slot_of.push_back(s);
                    pref_of.push_back(false); chunks.push_back(1);
                }
            }
            // ONE tensor-level batch pass across every decode-ready AND prompt-reading slot (stock's
            // mature batch path). The width counter records the ACTUAL rows per pass.
            if (tb_fail.empty() && !ss.empty()) {
                b->tb_passes++;
                b->tb_width_sum += (uint64_t) ss.size();
                if ((uint64_t) ss.size() > b->tb_width_max) b->tb_width_max = (uint64_t) ss.size();
                // M331 (Luna's M325 acceptance blocker): the ACTUAL logical round invocation, integrated
                // exactly where stock's counterpart is legitimate. The bridge's tb_loop drove decode_batch
                // DIRECTLY, bypassing Engine::serve -> Session::round_begin -> Engine::round_begin. Stock's
                // batch path (batch_round.cpp:547,582) calls slot_session(act[0]).round_begin(n_act) before
                // each group's decode windows - that is where Engine::round_begin (the M325 Astra P0 Blood
                // round plan + the round upkeep: loan return / drain / release_kept / give_back / adaptive
                // tier / apply_pending) runs. The bridge never called it, so Engine::round_begin NEVER ran
                // on the bridge path: m325_round_calls=0 on the M326 real run was the MISSING REAL PATH, not
                // the long prompt. Integrate it here: ONCE per pass (one tb pass = one stock batch group),
                // BEFORE the ONE decode_batch, running = the pass's slot count (decode + prompt-reading
                // windows = stock's act.size()), ss[0] = the group's first session (stock: slot_session(act[0])).
                // Lifecycle/in-flight/order: the device-owning worker thread inside the pass lock (b->m held);
                // Engine::round_begin touches no bridge mailbox state (no M238 EDEADLK); it IS the round upkeep
                // stock runs before the group's windows and the tb_loop runs it nowhere else (no duplicate
                // round/drain/upkeep). Error propagation: a failed round_begin fails the pass exactly as
                // decode_batch does (b->err verbatim, the slots done, tb_fail fast) and decode_batch is skipped.
                const int tb_running = (int) ss.size();
                const auto m331_rb = ss[0]->round_begin(tb_running);
                const bool m331_rb_ok = m331_rb.ok();
                if (!m331_rb_ok) {
                    std::fprintf(stderr, "m331 tb round_begin FAILED width=%d: %s\n", tb_running, m331_rb.message.c_str());
                    bb88_set_err_locked(b, "tb round_begin: " + m331_rb.message);
                    // Global failure is projected to all active slots under this pass lock below.
                    tb_fail = b->err;
                }
                // M238: per-stage logging on the REAL card (root: decode_batch/kept start/error).
                std::fprintf(stderr, "m238 tb decode_batch start width=%d (b->m held by the pass lock)\n", (int) ss.size());
                basalt::model::Result r{};
                if (m331_rb_ok) r = ss[0]->decode_batch(ss.data(), rq.data(), (int) ss.size());
                if (m331_rb_ok && !r.ok()) {
                    std::fprintf(stderr, "m238 tb decode_batch FAILED: %s\n", r.message.c_str());
                    // M238: b->m is ALREADY held - set b->err directly (bb88_set_err would re-enter
                    // the mutex: the MSVC EDEADLK throw of m238_double_lock_fixture). The REAL
                    // underlying decode error is kept verbatim in b->err (the EDEADLK masked it).
                    bb88_set_err_locked(b, "tb decode_batch: " + r.message);
                    // Global failure is projected to all active slots under this pass lock below.
                    tb_fail = b->err;   // M238 fail-fast: FAILED + return once the pass lock releases
                } else if (m331_rb_ok) {
                    std::fprintf(stderr, "m238 tb decode_batch ok\n");
                    std::vector<int> kept(ss.size(), 1);
                    std::fprintf(stderr, "m238 tb decode_kept start width=%d\n", (int) ss.size());
                    const auto kr = ss[0]->decode_kept(ss.data(), kept.data(), (int) ss.size());
                    if (!kr.ok()) {
                        std::fprintf(stderr, "m238 tb decode_kept FAILED: %s\n", kr.message.c_str());
                        bb88_set_err_locked(b, "tb decode_kept: " + kr.message);
                        // Global failure is projected to all active slots under this pass lock below.
                        tb_fail = b->err;
                    } else {
                        std::fprintf(stderr, "m238 tb decode_kept ok\n");
                        for (size_t i = 0; i < ss.size(); ++i) {
                            bb88_bridge::cb_slot& sl = *b->slots[(size_t) slot_of[i]];
                            if (pref_of[i]) {
                                // a prompt-read window committed: advance the slot's read position;
                                // when the prompt is exhausted the slot leaves prefill (its next pass
                                // joins as a decode window).
                                sl.pos += chunks[i]; sl.remaining -= chunks[i];
                                if (sl.remaining <= 0) { sessions[(size_t) slot_of[i]]->end_prompt(); sl.in_prefill = false; }
                            } else {
                                const int32_t token = outs[(size_t) slot_of[i]];
                                auto publication = bb88_tb_text::publish_ring(sl, kRingCap, token,
                                    b->quit.load(std::memory_order_acquire));
                                while (publication == bb88_tb_text::RingAction::Wait) {
                                    bb88_tb_text::wait_for_progress(b->cv, g, [&] {
                                        return sl.ring_count != kRingCap ||
                                               b->quit.load(std::memory_order_acquire);
                                    });
                                    publication = bb88_tb_text::publish_ring(sl, kRingCap, token,
                                        b->quit.load(std::memory_order_acquire));
                                }
                                if (publication == bb88_tb_text::RingAction::Quit) break;
                                if (publication != bb88_tb_text::RingAction::Published) {
                                    bb88_set_err_locked(b, "tb invalid output ring state");
                                    tb_fail = b->err;
                                    break;
                                }
                                b->stats.emitted++;
                                sl.gen.push_back(outs[(size_t) slot_of[i]]);
                                if (b->tb_trace && sl.produced == 0) std::fprintf(stderr,
                                    "b1 tb first decode slot=%d n=%llu input_hash=%016llx pos=%lld seed=%d first=%d\n",
                                    slot_of[i], (unsigned long long)sl.req.tokens.size(),
                                    (unsigned long long)bb88_tb_text::token_hash(sl.req.tokens),
                                    (long long)sl.p, (int)sl.prev, (int)outs[(size_t) slot_of[i]]);
                                sl.prev = outs[(size_t) slot_of[i]]; sl.p += 1; sl.produced += 1; sl.step += 1;
                            }
                        }
                    }
                }
            }
            if (!tb_fail.empty()) {
                for (int s = 0; s < N; ++s)
                    bb88_tb_text::terminalize(*sessions[s], *b->slots[s], b->cb_active, 5);
                // No admission can race in between releasing the pass lock and worker exit.
                b->state.store(BB88_STATE_FAILED);
                b->cv.notify_all();
            } else if (b->quit.load(std::memory_order_acquire)) {
                for (int s = 0; s < N; ++s)
                    bb88_tb_text::terminalize(*sessions[s], *b->slots[s], b->cb_active, 3);
            }
            b2_drained = (b2_trace || b3_trace) && active_at_start > 0 &&
                b->cb_active.load(std::memory_order_acquire) == 0 && tb_fail.empty() &&
                !b->quit.load(std::memory_order_acquire);
        }
        if (b2_drained && b2_trace) bb88_b2_loader_trace("requests_drained");
#if defined(BLOOD_B3_OWNER_TRACE) && BLOOD_B3_OWNER_TRACE
        if (b2_drained && b3_trace) bb88_b3_owner_trace("requests_drained");
#endif
        // M238 fail-fast: the batch decode failed - the REAL underlying error is in b->err (kept
        // verbatim). Mark the bridge FAILED and leave tb_loop so the hook unwinds cleanly
        // (engine.at_exit) instead of limping on with every slot failed and the chat hanging.
        if (!tb_fail.empty()) {
            std::fprintf(stderr, "m238 tb_loop fail-fast: %s\n", tb_fail.c_str());
            return 1;  // global failure and all per-slot terminal states already published under b->m
        }
        if (b->quit.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> g(b->m);
            for (int s = 0; s < N; ++s)
                bb88_tb_text::terminalize(*sessions[s], *b->slots[s], b->cb_active, 3);
            return 0;
        }
        if (!any_busy) {
            std::unique_lock<std::mutex> g(b->m);
            bb88_tb_text::wait_for_progress(b->cv, g, [&] {
                return b->cb_active.load(std::memory_order_acquire) > 0 ||
                       b->vision_box.phase==bb88_dynamic_image::Phase::Queued ||
                       b->quit.load(std::memory_order_acquire);
            });
            if (b->quit.load(std::memory_order_acquire)) {
                for (int s = 0; s < N; ++s)
                    bb88_tb_text::terminalize(*sessions[s], *b->slots[s], b->cb_active, 3);
                return 0;
            }
        }
    }
}

// M174: the blood-scheduler mock worker - setup only (IDLE), then wait dumbly for quit. Blood
// drives every pass through bb88_tb_exec (synthetic decode windows draw via the same formula as
// the C++ mock tb), bb88_tb_begin (per-slot step reset) and bb88_tb_end_prompt (no-op here).
static void bb88_worker_tb_setup(bb88_bridge* b) {
    b->hook_reached.store(true);
    bb88_set_state(b, BB88_STATE_IDLE);
    std::unique_lock<std::mutex> g(b->m);
    b->cv.wait(g, [&] { return b->quit.load(std::memory_order_acquire); });
}

// M170 mock: the same N-slot tensor-batched lifecycle pure-host - every pass is ONE synthetic
// "batch round": one token per busy slot (5 ms pacing), each slot its own ring/state/cancel. The
// mock cannot run the real decode_batch (no CUDA); it verifies the ABI shape, the per-slot
// identity/ring/cancel and the Blood scheduler wiring. SYNTHETIC.
// M172: the round's ACTUAL width (busy slots this pass) is counted into tb_passes/tb_width_sum/
// tb_width_max - the same instrumentation the REAL tb_loop's decode_batch calls feed.
static void bb88_worker_mock_tb(bb88_bridge* b) {
    b->hook_reached.store(true);
    bb88_set_state(b, BB88_STATE_IDLE);
    const int N = b->tb_n;
    while (true) {
        bool any_busy = false;
        {
            std::unique_lock<std::mutex> g(b->m);
            int width = 0;
            for (int s = 0; s < N; ++s) {
                bb88_bridge::cb_slot& sl = *b->slots[s];
                if (sl.state != 1) continue;
                any_busy = true;
                width++;
                if (sl.cancel.load() || b->quit.load(std::memory_order_acquire)) { sl.state = 3; b->cb_active.fetch_sub(1); continue; }
                // B27-M170: the plan decision, once per request (the serial mock worker's block
                // mirrored: the mock has no real prefill_chunk (no device read), so the calls counted
                // are the plan's call count - the SAME plan the REAL arm's tb_loop consumes; the
                // validation and the source-2 native fallback are the shared bb88_plan_consume).
                if (!sl.plan_decided) {
                    sl.plan_decided = true;
                    const int64_t tb_mock_n = (int64_t) sl.req.tokens.size();
                    int64_t pf_calls = 0, pf_chunk = 0;
                    int plan_src = bb88_plan_consume(sl.req, b, tb_mock_n, &pf_calls, &pf_chunk);
                    if (plan_src != 1) {
                        if (bb88_prefill_plan(tb_mock_n, b->prefill_chunk, b->prefill_large, &pf_calls, &pf_chunk) == BB88_RC_OK) {
                            plan_src = sl.req.plan_valid ? 2 : 0;
                        } else {
                            pf_calls = 0;
                            pf_chunk = 0;
                            plan_src = sl.req.plan_valid ? 2 : 0;
                        }
                    }
                    sl.plan_src = plan_src;
                    b->prefill_calls += pf_calls;
                    b->prefill_chunk_last = pf_chunk;
                    b->prefill_calls_last = pf_calls;
                    b->prefill_plan_last_src = plan_src;
                    if (plan_src == 1) b->prefill_plan_blood += 1;
                }
                const int32_t tok = bb88_mock_token(sl.req, (int) sl.step);
                while (sl.ring_count == kRingCap && !b->quit.load(std::memory_order_acquire)) b->cv.wait(g);
                sl.ring[(sl.ring_head + sl.ring_count) % kRingCap] = tok;
                sl.ring_count++;
                b->stats.emitted++;
                sl.gen.push_back(tok);
                sl.step += 1; sl.produced += 1;
                if (sl.produced >= sl.req.max_new) { sl.state = 2; b->cb_active.fetch_sub(1); }
            }
            if (width > 0) {
                b->tb_passes++;
                b->tb_width_sum += (uint64_t) width;
                if ((uint64_t) width > b->tb_width_max) b->tb_width_max = (uint64_t) width;
            }
        }
        if (b->quit.load(std::memory_order_acquire)) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (!any_busy) {
            std::unique_lock<std::mutex> g(b->m);
            b->cv.wait(g, [&] { return b->cb_active.load(std::memory_order_acquire) > 0 || b->quit.load(std::memory_order_acquire); });
            if (b->quit.load(std::memory_order_acquire)) return;
        }
    }
}

// M164 mock: N slots, one synthetic token per busy slot per pass (5 ms pacing) - the interleaved
// multi-session decode on CPU. Each slot owns its ring/state/cancel; bb88_mock_token's formula
// gives each slot's stream from its own prompt[0] and step. SYNTHETIC (no Engine, no weights).
static void bb88_worker_mock_cb(bb88_bridge* b) {
    b->hook_reached.store(true);
    bb88_set_state(b, BB88_STATE_IDLE);
    const int N = b->batch_n;
    while (true) {
        bool any_busy = false;
        {
            std::unique_lock<std::mutex> g(b->m);
            for (int s = 0; s < N; ++s) {
                bb88_bridge::cb_slot& sl = *b->slots[s];
                if (sl.state != 1) continue;
                any_busy = true;
                if (sl.cancel.load() || b->quit.load(std::memory_order_acquire)) { sl.state = 3; b->cb_active.fetch_sub(1); continue; }
                const int32_t tok = bb88_mock_token(sl.req, (int) sl.step);
                while (sl.ring_count == kRingCap && !b->quit.load(std::memory_order_acquire)) b->cv.wait(g);
                sl.ring[(sl.ring_head + sl.ring_count) % kRingCap] = tok;
                sl.ring_count++;
                b->stats.emitted++;
                sl.gen.push_back(tok);
                sl.step += 1; sl.produced += 1;
                if (sl.produced >= sl.req.max_new) { sl.state = 2; b->cb_active.fetch_sub(1); }
            }
        }
        if (b->quit.load(std::memory_order_acquire)) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (!any_busy) {
            std::unique_lock<std::mutex> g(b->m);
            b->cv.wait(g, [&] { return b->cb_active.load(std::memory_order_acquire) > 0 || b->quit.load(std::memory_order_acquire); });
            if (b->quit.load(std::memory_order_acquire)) return;
        }
    }
}

static int bb88_serve_hook(qserve::Context& context) {
    bb88_bridge* b = g_bridge;
    if (b == nullptr) return 1;
    if (b->mode != BB88_MODE_REAL || !b->guard_passed.load(std::memory_order_acquire)) {
        bb88_set_err(b, "hook refused: not a REAL bridge that passed the card gate (mode=" +
                             std::to_string(b->mode) + ", guard_passed=" +
                             std::to_string((int) b->guard_passed.load()) + ")");
        bb88_set_state(b, BB88_STATE_FAILED);
        return 1;
    }
    // The direct native hook bypasses CLI startup.cpp::pack_tokens. Resolve the exact
    // same Qwen token names from the loaded pack (not a single GGUF metadata EOS).
    // In particular stopping on <|im_end|> is essential for chat and fixture parity.
    const auto names = basalt::program::qwen_token_names();
    std::vector<uint8_t> text;
    basalt::core::Json vocab;
    std::string vocab_err;
    const auto wanted = [&](const std::string& key) {
        return std::find(names.eos.begin(), names.eos.end(), key) != names.eos.end();
    };
    if (!basalt::core::read_range(context.model_file.range("tokenizer/vocab.json"), text, vocab_err) ||
        !basalt::core::parse_json((const char*)text.data(), text.size(), vocab, vocab_err, wanted)) {
        bb88_set_err(b, "cannot resolve Qwen adapter stop IDs: " + vocab_err);
        bb88_set_state(b, BB88_STATE_FAILED);
        return 1;
    }
    for (const auto& name : names.eos) {
        for (const auto& [key, value] : vocab.members) {
            if (key == name) { b->eos_ids.push_back((int64_t)value.u64()); break; }
        }
    }
    if (b->eos_ids.size() != names.eos.size()) {
        bb88_set_err(b, "Qwen pack does not name all adapter stop tokens");
        bb88_set_state(b, BB88_STATE_FAILED);
        return 1;
    }
    context.o.eos_ids = b->eos_ids;
    fprintf(stderr, "bb88 stop ids:");
    for (auto id : b->eos_ids) fprintf(stderr, " %lld", (long long)id);
    fprintf(stderr, "\n");
    const int slot_n = b->tb_n > 1 ? b->tb_n : b->batch_n;   // M164/M170: the stock slot count (session_engine.cpp: one Session per slot)
    context.o.batch = slot_n;
    qserve::Engine engine(context);
    if (const int code = engine.init(); code != 0) {
        bb88_set_err(b, "engine.init() exited " + std::to_string(code) + " - the reason is in the captured stderr");
        bb88_set_state(b, BB88_STATE_FAILED);
        return code;
    }
    int result = 0;
    if (slot_n > 1) {
        // M164/M170: N Sessions (slots 0..N-1) over the ONE Engine - the weights are loaded once
        // (engine.init), each slot carries its own KV/GDN/PLE (the stock o.batch slot contract).
        // M164 (batch_n): the cb loop advances every busy slot by one window per pass (per-session
        // decode_window calls - token interleaving). M170 (tb_n): the tb loop runs every pass's
        // decode-ready slots through ONE stock decode_batch + ONE decode_kept - the tensor-level
        // batched decode pass. M174 (tb_blood): Blood drives every pass - the hook only builds the
        // sessions (heap-owned in the bridge, they outlive the hook), prepares them, then waits
        // dumbly for quit; Blood calls bb88_tb_exec / bb88_tb_begin / bb88_tb_end_prompt.
        if (b->tb_blood && b->tb_n > 1) {
            b->tb_own_sessions.reserve((size_t) slot_n);
            for (int s = 0; s < slot_n; ++s) b->tb_own_sessions.push_back(std::make_unique<qserve::Session>(engine, s));
            engine.warm_serving(*b->tb_own_sessions[0]);
            for (auto& sp : b->tb_own_sessions) {
                const basalt::model::Result r = sp->prepare();
                if (!r.ok()) {
                    bb88_set_err(b, "tb blood session prepare: " + r.message);
                    bb88_set_state(b, BB88_STATE_FAILED);
                    return 1;
                }
            }
            if (b->adaptive) {
                qserve::Session& session = *b->tb_own_sessions[0];
                const double off_card = session.off_card_expert_share();
                const int lookup = session.max_lookup_window();
                const bool timed = session.timed_windows();
                const bool wide_solo = session.max_window() == 4 && lookup >= basalt::spec::DraftPolicy::kMaxT &&
                                       session.measured_rounds() && session.copy_drafts();
                b->policy = std::make_unique<basalt::spec::DraftPolicy>(lookup, 0.03, timed, off_card, wide_solo);
            }
            b->m113_cs = b->tb_own_sessions[0]->verify_stream_cs();
            bb88_set_state(b, BB88_STATE_IDLE);
            while (!b->quit.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> g(b->m);
                b->cv.wait(g, [&] { return b->quit.load(std::memory_order_acquire); });
            }
            return 0;
        }
        std::vector<std::unique_ptr<qserve::Session>> sessions;
        sessions.reserve((size_t) slot_n);
        for (int s = 0; s < slot_n; ++s) sessions.push_back(std::make_unique<qserve::Session>(engine, s));
        // M231: the hook's post-warm stage logging. The 094228/M231 throw is after warm_batch_graphs'
        // capture; warm_serving is instrumented internally, so this names whether prepare /
        // verify_stream_cs / tb_loop is the next step (or the thrower).
        const auto m231_tid = [] { std::ostringstream os; os << std::this_thread::get_id(); return os.str(); };
        std::fprintf(stderr, "m231 hook BEGIN warm_serving tid=%s\n", m231_tid().c_str());
        engine.warm_serving(*sessions[0]);
        std::fprintf(stderr, "m231 hook END warm_serving tid=%s\n", m231_tid().c_str());
        for (int si = 0; si < (int) sessions.size(); ++si) {
            std::fprintf(stderr, "m231 hook BEGIN prepare slot=%d tid=%s\n", si, m231_tid().c_str());
            const basalt::model::Result r = sessions[si]->prepare();
            if (!r.ok()) {
                std::fprintf(stderr, "m231 hook prepare slot=%d FAILED: %s\n", si, r.message.c_str());
                bb88_set_err(b, "cb session prepare: " + r.message);
                bb88_set_state(b, BB88_STATE_FAILED);
                return 1;
            }
            std::fprintf(stderr, "m231 hook END prepare slot=%d\n", si);
        }
        if (b->adaptive) {
            qserve::Session& session = *sessions[0];
            const double off_card = session.off_card_expert_share();
            const int lookup = session.max_lookup_window();
            const bool timed = session.timed_windows();
            const bool wide_solo = session.max_window() == 4 && lookup >= basalt::spec::DraftPolicy::kMaxT &&
                                   session.measured_rounds() && session.copy_drafts();
            b->policy = std::make_unique<basalt::spec::DraftPolicy>(lookup, 0.03, timed, off_card, wide_solo);
        }
        std::fprintf(stderr, "m231 hook BEGIN verify_stream_cs tid=%s\n", m231_tid().c_str());
        b->m113_cs = sessions[0]->verify_stream_cs();
        std::fprintf(stderr, "m231 hook END verify_stream_cs tid=%s\n", m231_tid().c_str());
        std::fprintf(stderr, "m231 hook BEGIN tb_loop tb_n=%d tid=%s\n", b->tb_n, m231_tid().c_str());
        result = b->tb_n > 1 ? bb88_tb_loop(b, sessions) : bb88_cb_loop(b, sessions);
        std::fprintf(stderr, "m231 hook END tb_loop rc=%d\n", result);
    } else {
        qserve::Session session(engine, 0);
        // v0.12 stock serve warms before run_session prepares the slot.
        engine.warm_serving(session);
        const basalt::model::Result r = session.prepare();
        if (!r.ok()) {
            bb88_set_err(b, "session prepare: " + r.message);
            bb88_set_state(b, BB88_STATE_FAILED);
            return 1;
        }
        // M100: the adaptive verify-width policy, built over the session exactly as the stock SessionRuntime
        // builds rt_.policy (session_engine.cpp:34). It persists across the bridge's requests.
        if (b->adaptive) {
            const double off_card = session.off_card_expert_share();
            const int lookup = session.max_lookup_window();
            const bool timed = session.timed_windows();
            const bool wide_solo = session.max_window() == 4 && lookup >= basalt::spec::DraftPolicy::kMaxT &&
                                   session.measured_rounds() && session.copy_drafts();
            b->policy = std::make_unique<basalt::spec::DraftPolicy>(lookup, 0.03, timed, off_card, wide_solo);
        }
        if (b->flash_next_profile) {
            size_t free_b=0,total_b=0;
            if (context.o.max_context!=basalt::flash_profile::context || context.o.spec!=1 ||
                slot_n!=1 || context.o.vision || session.max_window()!=1 ||
                b->eos_ids.size()!=2 ||
                std::find(b->eos_ids.begin(),b->eos_ids.end(),248044)==b->eos_ids.end() ||
                std::find(b->eos_ids.begin(),b->eos_ids.end(),248046)==b->eos_ids.end() ||
                cudaMemGetInfo(&free_b,&total_b)!=cudaSuccess || !basalt::flash_profile::ready_floor(free_b)) {
                bb88_set_err(b,"FlashNext real ready profile refused");
                bb88_set_state(b,BB88_STATE_FAILED);engine.at_exit();return 1;
            }
        }
        b->m113_cs = session.verify_stream_cs();   // M114: the verifier's cs_ for the device-timing diagnostic
        result = bb88_mailbox_loop(b, session, [&] { session.reset(); },
                                   [&](const int32_t* ids, int np) { session.note_prompt_raw(ids, np); });
    }
    engine.at_exit(); // v0.12 stock drains pending work and loan return before destroying the session
    return result;
}

// ---------------------------------------------------------------- the REAL mode's guard (the bb87 copy)

// M89: the pinned card. bb88_open_real is configured host index, exact uuid and exact pci bus
// id. The identifiers are supplied explicitly at process launch: a limits field that disagrees is refused,
// and the worker never falls back to another card - the mask is pinned, the identity is checked, and
// any mismatch fails closed. No runtime card switching, ever.
// An explicit launch-time device identity is required; no automatic selection.
static std::string bb88_env_value(const char* name) {
    char buf[160] = {};
    const DWORD n = GetEnvironmentVariableA(name, buf, (DWORD)sizeof buf);
    return n > 0 && n < sizeof buf ? std::string(buf, n) : std::string();
}
// Optional width is a strictly parsed decimal 1..255; invalid values keep the default.
static int bb88_config_width() {
    const std::string v = bb88_env_value("BLOOD_BB88_SPEC_WIDTH");
    if (v.empty() || v.size() > 3) return 0;
    int n = 0;
    for (char c : v) { if(c<'0'||c>'9') return 0; n=n*10+c-'0'; }
    return n>=1 && n<=255 ? n : 0;
}
// M164: the continuous-batching slot count (BLOOD_M164_BATCH, a single digit 1..8). Unset /
// malformed / out of range = 1 (the serial mailbox loop verbatim).
static int bb88_m164_batch_from_env() {
    const std::string v = bb88_env_value("BLOOD_M164_BATCH");
    if (v.empty() || v.size() > 1) return 1;
    if (v[0] < '1' || v[0] > '8') return 1;
    return v[0] - '0';
}

// M170: the tensor-level batched slot count (BLOOD_M170_TENSOR_BATCH, a single digit 1..8). Unset /
// malformed / out of range = 1 (off: M164's batch_n or the serial mailbox decides).
static int bb88_m170_tb_from_env() {
    const std::string v = bb88_env_value("BLOOD_M170_TENSOR_BATCH");
    if (v.empty() || v.size() > 1) return 1;
    if (v[0] < '1' || v[0] > '8') return 1;
    return v[0] - '0';
}
static const std::string kPinUuidStorage = bb88_env_value("BLOOD_GPU_UUID");
static const std::string kPinPciStorage = bb88_env_value("BLOOD_GPU_PCI");
static const std::string kPinIndexStorage = bb88_env_value("BLOOD_GPU_INDEX");
static const char* const kPinUuid = kPinUuidStorage.c_str();
static const char* const kPinPci = kPinPciStorage.c_str();
static int bb88_pin_index() {
    if (kPinIndexStorage.empty() || kPinIndexStorage.size() > 4) return -1;
    int n = 0;
    for (char c : kPinIndexStorage) { if (c < '0' || c > '9') return -1; n = n*10 + c-'0'; }
    return n;
}
static const int kPinIndex = bb88_pin_index();
static bool bb88_hex(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
static bool bb88_pin_valid() {
    if (kPinIndex < 0 || kPinUuidStorage.size() != 40 || kPinUuidStorage.compare(0,4,"GPU-") != 0 ||
        kPinPciStorage.size() != 16) return false;
    for (size_t i=4;i<40;++i) {
        const bool hyphen = i==12 || i==17 || i==22 || i==27;
        if (hyphen ? kPinUuidStorage[i]!='-' : !bb88_hex(kPinUuidStorage[i])) return false;
    }
    for (size_t i=0;i<16;++i) {
        if (i==8 || i==11) { if(kPinPciStorage[i]!=':') return false; }
        else if (i==14) { if(kPinPciStorage[i]!='.') return false; }
        else if(!bb88_hex(kPinPciStorage[i])) return false;
    }
    return true;
}
// The strict no-occupancy floor: The configured device is reserved. Even a momentarily idle card is refused when any
// process holds it - NVML used memory over this floor, a nonzero utilization, or a single compute
// process all mean "occupied". The known baseline (misterdownloadmanager, ~22 MiB, 0%, no CUDA
// context) fits under the floor; anything else is another process's territory.
static const uint64_t kStrictUsedFloorMiB = 32;

struct bb88_card {
    int index = -1;
    std::string uuid, name, pci;
    uint64_t vram = 0, free_b = 0, used_b = 0;
    uint64_t reserved_b = 0;        // M93: nvml v2 reserved (driver/firmware bookkeeping), separate
                                    // from used_b (ALLOCATED). v1's `used` is reserved+allocated.
    int cc_major = 0, cc_minor = 0;
    int util_gpu = -1;             // M89: NVML utilization.gpu at guard time (-1 = not read)
    std::vector<unsigned> compute_pids;
    int compute_procs = -1;        // M89: NVML compute running-process count (-1 = not read)
    // M91: the guard diagnostics - which NVML reads succeeded, and the per-pid bytes NVML
    // reported (under WDDM that is always NVML_VALUE_NOT_AVAILABLE, nvml.h says so; the raw
    // value is kept verbatim rather than guessed at).
    int mem_rc = -1, util_rc = -1, procs3_rc = -1, procs2_rc = -1;
    int procs_src = 0;             // 0 = no inventory, 1 = v3 query, 2 = v2 fallback
    std::vector<unsigned long long> compute_pids_bytes;   // parallel to compute_pids
};

static std::string bb88_lower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    return s;
}

static int bb88_nvml_enum(std::vector<bb88_card>& out, std::string& err) {
    const basalt::platform::DynLib lib = basalt::platform::DynLib::open_nvml();
    if (!lib) { err = "guard: the NVIDIA management library could not be opened (nvml.dll)"; return BB88_RC_GUARD; }
    auto init = lib.sym<int (*)(void*)>("nvmlInit_v2");
    auto shut = lib.sym<int (*)(void*)>("nvmlShutdown");
    auto count = lib.sym<int (*)(unsigned*)>("nvmlDeviceGetCount_v2");
    auto handle = lib.sym<int (*)(unsigned, void**)>("nvmlDeviceGetHandleByIndex_v2");
    auto name_f = lib.sym<int (*)(void*, char*, unsigned)>("nvmlDeviceGetName");
    auto uuid_f = lib.sym<int (*)(void*, char*, unsigned)>("nvmlDeviceGetUUID");
    auto pci_f = lib.sym<int (*)(void*, nvmlPciInfo_t*)>("nvmlDeviceGetPciInfo_v3");
    // NVML v2 distinguishes driver-reserved memory from allocated memory.
    // The idle floor governs allocated memory; reservations are recorded separately.
    auto mem_f = lib.sym<int (*)(void*, nvmlMemory_v2_t*)>("nvmlDeviceGetMemoryInfo_v2");
    auto cc_f = lib.sym<int (*)(void*, int*, int*)>("nvmlDeviceGetCudaComputeCapability");
    // M89: the strict no-occupancy reads - utilization and the compute-process list.
    auto util_f = lib.sym<int (*)(void*, nvmlUtilization_t*)>("nvmlDeviceGetUtilizationRates");
    auto procs3_f = lib.sym<int (*)(void*, unsigned*, nvmlProcessInfo_t*)>("nvmlDeviceGetComputeRunningProcesses_v3");
    auto procs2_f = lib.sym<int (*)(void*, unsigned*, nvmlProcessInfo_v2_t*)>("nvmlDeviceGetComputeRunningProcesses_v2");
    if (!init || !count || !handle || init(nullptr) != 0) { err = "guard: nvmlInit failed"; return BB88_RC_GUARD; }
    unsigned n = 0;
    if (count(&n) != 0) { err = "guard: nvmlDeviceGetCount failed"; if (shut) shut(nullptr); return BB88_RC_GUARD; }
    for (unsigned i = 0; i < n; ++i) {
        bb88_card c;
        c.index = (int) i;
        void* h = nullptr;
        if (handle(i, &h) != 0) continue;
        char b[128] = {0};
        if (name_f && name_f(h, b, (unsigned) sizeof b) == 0) c.name = b;
        char u[96] = {0};
        if (uuid_f && uuid_f(h, u, (unsigned) sizeof u) == 0) c.uuid = u;
        nvmlPciInfo_t pi;
        std::memset(&pi, 0, sizeof pi);
        if (pci_f && pci_f(h, &pi) == 0) c.pci = pi.busId;
        nvmlMemory_v2_t mem;
        std::memset(&mem, 0, sizeof mem);
        mem.version = (2u << 24) | (unsigned) sizeof mem;   // NVML_STRUCT_VERSION(Memory, 2)
        if (mem_f) {
            c.mem_rc = mem_f(h, &mem);
            if (c.mem_rc == 0) {
                c.vram = mem.total; c.free_b = mem.free;
                c.used_b = mem.used;            // M93: v2 used = ALLOCATED (v1's was reserved+allocated)
                c.reserved_b = mem.reserved;    // M93: driver/firmware reservation, reported separately
            }
        }
        int ma = 0, mi = 0;
        if (cc_f && cc_f(h, &ma, &mi) == 0) { c.cc_major = ma; c.cc_minor = mi; }
        nvmlUtilization_t ut;
        std::memset(&ut, 0, sizeof ut);
        if (util_f) {
            c.util_rc = util_f(h, &ut);
            if (c.util_rc == 0) c.util_gpu = (int) ut.gpu;
        }
        // M91: the process inventory with its query return codes recorded - the exemption below
        // and the diagnostic line both key on whether the query SUCCEEDED (rc == 0), not just on
        // the count it returned (WDDM returns an empty list for the caller's own context).
        unsigned pc = 64;
        nvmlProcessInfo_t pi3[64];
        std::memset(pi3, 0, sizeof pi3);
        if (procs3_f) {
            const int rc3 = procs3_f(h, &pc, pi3);
            c.procs3_rc = rc3;
            if (rc3 == 0) {
                c.procs_src = 1;
                c.compute_procs = (int) pc;
                for (unsigned j = 0; j < pc && j < 64; ++j) {
                    c.compute_pids.push_back(pi3[j].pid);
                    c.compute_pids_bytes.push_back(pi3[j].usedGpuMemory);
                }
            }
        }
        if (c.compute_procs < 0 && procs2_f) {
            unsigned pc2 = 64;
            nvmlProcessInfo_v2_t pi2[64];
            std::memset(pi2, 0, sizeof pi2);
            const int rc2 = procs2_f(h, &pc2, pi2);
            c.procs2_rc = rc2;
            if (rc2 == 0) {
                c.procs_src = 2;
                c.compute_procs = (int) pc2;
                for (unsigned j = 0; j < pc2 && j < 64; ++j) {
                    c.compute_pids.push_back(pi2[j].pid);
                    c.compute_pids_bytes.push_back(pi2[j].usedGpuMemory);
                }
            }
        }
        out.push_back(c);
    }
    if (shut) shut(nullptr);
    if (out.empty()) { err = "guard: NVML lists no cards"; return BB88_RC_GUARD; }
    return BB88_RC_OK;
}

struct bb88_cfg {
    int64_t max_context = 4096, max_new_cap = 64, prefill_chunk = 1024;
    bool spec_given = false;
    int spec = 5, expert_cache = 0, gpu_index = -1, idle_min_free_mib = 22000, force = 0;
    std::string expert_profile, gpu_uuid, gpu_pci;
};

// M91R: pure validation of a bracket proof bundle - the empty-list exemption's prerequisite.
// A bundle is valid for own_pid when it proves the pinned card was idle immediately before the
// DLL load and only the caller's own startup context was added by it: version, own pid, the
// external auth exactly "1", the mask exactly the pinned UUID, every NVML read's rc == 0 on both
// halves, pre-load used <= the 32 MiB floor with utilization 0 and zero compute processes, and
// post-load used <= the 2 GiB startup cap with zero foreign pids and the own pid on no other
// card. No NVML, no CUDA, no side effects.
static int bb88_guard_proof_validate_impl(const bb88_guard_proof* p, uint32_t own_pid) {
    if (p == nullptr) return 0;
    if (p->version != (uint64_t) BB88_GUARD_PROOF_VERSION) return 0;
    if (p->own_pid != own_pid) return 0;
    if (!p->auth_one || !p->mask_uuid) return 0;
    if (!p->pre_rc_all || !p->post_rc_all) return 0;
    if (p->pre_used_mib > (uint64_t) kStrictUsedFloorMiB) return 0;   // the pre-load idle floor
    if (p->pre_util != 0) return 0;
    if (p->pre_procs != 0) return 0;
    if (p->post_used_mib > (2048ull)) return 0;                        // the startup-context cap (MiB)
    if (p->post_foreign != 0) return 0;
    if (p->post_own_other != 0) return 0;
    if (p->post_procs > (int) BB88_GUARD_PROOF_PIDS) return 0;
    return 1;
}

// M91: the guard's diagnostic line - every number the guard actually saw, no guessing: the
// memory/util reads with their return codes, the process inventory with its query rc and the
// exact pid list (per-pid bytes verbatim - NVML_VALUE_NOT_AVAILABLE under WDDM is printed as
// the raw value, not interpreted), and the caller's own pid. M91R appends the proof's presence
// and validity, since the empty-list exemption keys on it.
static std::string bb88_guard_diag(const bb88_card& card, unsigned own_pid,
                                   const bb88_guard_proof* proof) {
    const int proof_valid = proof != nullptr &&
                            bb88_guard_proof_validate_impl(proof, own_pid) == 1;
    std::string s = "diag: own_pid=" + std::to_string(own_pid) +
                    " used_alloc=" + std::to_string(card.used_b >> 20) + "MiB" +
                    " reserved=" + std::to_string(card.reserved_b >> 20) + "MiB" +
                    " free=" + std::to_string(card.free_b >> 20) + "MiB" +
                    " total=" + std::to_string(card.vram >> 20) + "MiB" +
                    " mem_rc=" + std::to_string(card.mem_rc) +
                    " util=" + std::to_string(card.util_gpu) + "%(util_rc=" + std::to_string(card.util_rc) + ")" +
                    " procs=" + std::to_string(card.compute_procs) +
                    " procs3_rc=" + std::to_string(card.procs3_rc) +
                    " procs2_rc=" + std::to_string(card.procs2_rc) +
                    " procs_src=" + std::to_string(card.procs_src) +
                    " proof_present=" + std::to_string(proof != nullptr ? 1 : 0) +
                    " proof_valid=" + std::to_string(proof_valid) +
                    " pids=[";
    for (size_t i = 0; i < card.compute_pids.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(card.compute_pids[i]) + ":" + std::to_string(card.compute_pids_bytes[i]);
    }
    s += "]";
    return s;
}

static int bb88_guard_core(const bb88_cfg& c, bb88_card& card, std::string& msg,
                           const bb88_guard_proof* proof) {
    std::vector<bb88_card> all;
    std::string err;
    if (const int rc = bb88_nvml_enum(all, err); rc != BB88_RC_OK) { msg = err; return rc; }
    // M89: the pinned card - the configured host index, UUID and PCI. A limits field that disagrees
    // with the pin is refused at the entry (bb88_open_real checks too); the guard re-checks here
    // because the NVML enumeration is the ground truth at run time.
    if (c.gpu_index != kPinIndex) {
        msg = "guard: the configured main card has index " + std::to_string(kPinIndex) +
              "); asked for index " + std::to_string(c.gpu_index) + " - refused, no card switching";
        return BB88_RC_LIMIT;
    }
    if (bb88_lower(c.gpu_uuid) != bb88_lower(kPinUuid)) {
        msg = "guard: M89 pins the card uuid to " + std::string(kPinUuid) + "; asked for " + c.gpu_uuid + " - refused";
        return BB88_RC_LIMIT;
    }
    if (bb88_lower(c.gpu_pci) != bb88_lower(kPinPci)) {
        msg = "guard: M89 pins the card pci to " + std::string(kPinPci) + "; asked for " + c.gpu_pci + " - refused";
        return BB88_RC_LIMIT;
    }
    const bb88_card* pick = nullptr;
    for (const auto& x : all) if (x.uuid == kPinUuid) { pick = &x; break; }
    if (!pick) {
        msg = std::string("guard: the pinned card ") + kPinUuid + " is not present (" +
              std::to_string(all.size()) + " cards listed) - refused, no fallback to another card";
        return BB88_RC_GUARD;
    }
    card = *pick;
    if (card.index != kPinIndex) {
        msg = "guard: the pinned uuid card enumerates at index " + std::to_string(card.index) +
              ", not the pinned index " + std::to_string(kPinIndex) + " - refused";
        return BB88_RC_GUARD;
    }
    if (bb88_lower(card.pci) != bb88_lower(kPinPci)) {
        msg = "guard: the pinned card's pci is " + card.pci + ", not " + std::string(kPinPci) + " - refused";
        return BB88_RC_GUARD;
    }
    // M89: force is gone. The configured device is reserved; the strict no-occupancy rule is the only rule.
    if (c.force) {
        msg = "guard: M89 refuses force - The configured device is reserved and the strict no-occupancy check is mandatory";
        return BB88_RC_LIMIT;
    }
    if (card.free_b < ((uint64_t) c.idle_min_free_mib << 20)) {
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "guard: GPU %d (%s) has %llu MiB free, below the %d MiB idle floor",
                      card.index, card.name.c_str(), (unsigned long long) (card.free_b >> 20), c.idle_min_free_mib);
        msg = buf;
        return BB88_RC_GPU_BUSY;
    }
    // The strict no-occupancy triple: ALLOCATED memory under the floor, zero utilization, zero compute
    // processes. A momentarily idle card held by ANY process fails here - the reservation stands.
    // M93 correction: the ~1262 MiB the M91R guard saw is NOT the caller's startup context and NOT
    // the DLL - it is the driver's RESERVED memory (nvml v1 `used` = reserved + allocated; the guard
    // ran before any CUDA call, and the shim's v2 bracket read used=0 both sides of the DLL load).
    // The guard now reads nvmlDeviceGetMemoryInfo_v2: used_b = ALLOCATED, reserved_b reported
    // separately. The 32 MiB floor governs allocated memory - a foreign process's memory and the
    // caller's own context are both allocated; the driver's reservation is present on every card
    // state and was never occupancy. This matches nvidia-smi (the external pre-gate saw used=0 idle).
    // M91: the first exemption attempt required compute_procs > 0 with every pid == own_pid; that
    // is dead on this stack: WDDM's compute-process enumeration returns an EMPTY list for the
    // caller's own headless context (and per-pid usedGpuMemory is always NVML_VALUE_NOT_AVAILABLE
    // under WDDM - nvml.h documents it), so own_only was never true and the caller's own ~1262 MiB
    // rejected the run. The fixed rule, still strict and bounded:
    //   * the NVML process inventory query must have SUCCEEDED (rc == 0; a failed query = no
    //     inventory = refuse, fail closed);
    //   * zero FOREIGN pids on the pinned card - an empty list counts as zero foreign, because
    //     that IS WDDM's documented behavior for our own context;
    //   * our own pid on no other card (the mask-leak check below);
    //   * used <= 2 GiB (the startup-context cap). The 32 MiB floor still governs everything
    //     that is not the caller's own bounded startup context.
    const unsigned own_pid = (unsigned)GetCurrentProcessId();
    bool inventory_ok = (card.procs_src == 1 && card.procs3_rc == 0) ||
                        (card.procs_src == 2 && card.procs2_rc == 0);
    for (const auto& x : all) {
        if (x.index == kPinIndex) continue;
        if (x.compute_procs < 0) { msg = "guard: other GPU process inventory unavailable"; return BB88_RC_GUARD; }
        for (unsigned pid : x.compute_pids) if (pid == own_pid) {
            msg = "guard: caller context found on a non-pinned GPU"; return BB88_RC_GUARD;
        }
    }
    // M91R: the ownership verdict at guard time, three cases:
    //   * EXPLICIT OWNER: WDDM listed pids and every one is our own pid - positive proof of
    //     ownership, no bundle needed; the used memory stays capped at the 2 GiB startup ceiling.
    //   * EMPTY LIST: used <= the 32 MiB floor is the old strict baseline verbatim (the card is
    //     genuinely idle at guard time; no exemption involved). ABOVE the floor the empty list is
    //     NOT standalone proof of ownership - WDDM might omit a foreign owner too - so a valid
    //     pre/post-DLL-load bracket proof is required (pre-load idle + auth '1' + exact mask +
    //     all rc's 0; post-load self-only under 2 GiB, no foreign pid, own pid on no other card)
    //     and the guard's own fresh read must agree (used <= 2 GiB). Without it: fail closed.
    //   * FOREIGN PID present: own_context stays false - the strict refusals stand as before.
    bool own_context = false;
    if (inventory_ok && card.compute_procs >= 0) {
        if (!card.compute_pids.empty()) {
            bool all_own = true;
            for (unsigned pid : card.compute_pids) if (pid != own_pid) all_own = false;
            if (all_own) own_context = card.used_b <= (2048ull << 20);
        } else if (card.used_b > (kStrictUsedFloorMiB << 20)) {
            const bool proof_valid = proof != nullptr &&
                                     bb88_guard_proof_validate_impl(proof, own_pid) == 1;
            own_context = proof_valid && card.used_b <= (2048ull << 20);
        }
    }
    const std::string diag = bb88_guard_diag(card, own_pid, proof);
    if (card.used_b > (kStrictUsedFloorMiB << 20) && !own_context) {
        char buf[700];
        std::snprintf(buf, sizeof buf,
                      "guard: GPU %d (%s) is occupied: %llu MiB used (strict floor %llu MiB) - the "
                      "empty-list exemption requires a valid pre/post-DLL-load bracket proof (or "
                      "WDDM listing our own pid) and <= 2048 MiB; none present/valid -> refused | %s",
                      card.index, card.name.c_str(), (unsigned long long) (card.used_b >> 20),
                      (unsigned long long) kStrictUsedFloorMiB, diag.c_str());
        msg = buf;
        return BB88_RC_GPU_BUSY;
    }
    if (card.util_gpu != 0) {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "guard: GPU %d (%s) utilization is %d%% (strict: 0%%) - occupied, refused | %s",
                      card.index, card.name.c_str(), card.util_gpu, diag.c_str());
        msg = buf;
        return BB88_RC_GPU_BUSY;
    }
    if (card.compute_procs != 0 && !own_context) {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "guard: GPU %d (%s) has %d compute process(es) (strict: 0) - the card is reserved, "
                      "refused even if momentarily idle | %s",
                      card.index, card.name.c_str(), card.compute_procs, diag.c_str());
        msg = buf;
        return BB88_RC_GPU_BUSY;
    }
    return BB88_RC_OK;
}

// The profile the pack's key names, under the install roots (the bb87 resolution: the explicit path when
// given, else <install_root>/data/profiles/<key>.prof, else the configured upstream source root). Serving REFUSES a start whose
// shipped profile is missing (engine_run.cpp:132), so an empty result here is fatal in REAL mode.
static std::string bb88_resolve_profile(const std::string& explicit_path, const std::string& pack, std::string& key_out) {
    uint64_t sz = 0;
    if (!explicit_path.empty()) {
        if (!basalt::platform::file_size(explicit_path, sz) || sz == 0) return "";
        return explicit_path;
    }
    try {
        basalt::core::ModelFile mf;
        std::string e;
        if (!mf.open(pack, e) || !mf.load_meta(e)) return "";
        const std::string key = qwen::cli::profile_key(mf.meta());
        key_out = key;
        if (key.empty()) return "";
        const std::vector<std::string> roots = {basalt::platform::install_root(), bb88_env_value("BLOOD_BASALT_ROOT")};
        for (const auto& root : roots) {
            if (root.empty()) continue;
            if (root.empty()) continue;
            const std::string cand = root + "/data/profiles/" + key + ".prof";
            if (basalt::platform::file_size(cand, sz) && sz > 0) return cand;
        }
    } catch (...) {
    }
    return "";
}

// The pack's eos (M84's decode_session caliber: the pack metadata's own eos), -1 when the pack names none.
static int64_t bb88_pack_eos(const std::string& pack) {
    try {
        const basalt::GgufFile g(pack);
        if (const auto* v = g.get("qwen4exp.ple.eos_token_id")) return (int64_t) v->u;
        if (const auto* v = g.get("tokenizer.ggml.eos_token_id")) return (int64_t) v->u;
    } catch (...) {
    }
    return -1;
}

// ---------------------------------------------------------------- the workers

// M104: the generic ModelAdapter route for a non-qwen4exp architecture (museglimmer first). The pack's
// general.architecture names the adapter; validate + describe give the real geometry (n_vocab, context)
// and the adapter's own stop-token names; the adapter's start loads it (plan/place/attach) into a resident
// ModelSession the mailbox loop drives exactly as the qwen4exp path drives its serve::Session. Greedy
// first (spec 0): one-row decode windows, no drafter state, so the per-request reset is a no-op - the
// pos=0 prefill resizes the session's history to 0 and overwrites the KV from there (museglimmer's
// prefill_chunk). The strict card gate already ran (guard_passed); the mask is the pinned single visible
// device (index 0 under it). No CUDA kernel edits, no stock GPU selection that changes the mask.
static void bb88_run_generic(bb88_bridge* b, const bb88_cfg& c, const bb88_card& card, const bp::GpuCard& info,
                             const std::string& arch, const basalt::inkling_profile::PackPin* ink_pin, basalt::ds41_profile::PackPin* ds41_pack) {
    using namespace basalt::model;
    namespace ds=basalt::ds41_profile;
    ds::PackPin ranking_pin,draft_ranking_pin;
    ds::RamScope ds_ram;
    std::string ds_profile_dir,ds_ranking,ds_draft_ranking;
    if (b->ds41_real_profile) {
        const char* root=std::getenv("BLOOD_BASALT_ROOT");
        if (arch!="deepseek41" || !ds41_pack || !root || !*root || !ds::scope_env()) {
            bb88_set_err(b,"DS41 real profile root/architecture refused");
            bb88_set_state(b,BB88_STATE_FAILED);return;
        }
        ds_profile_dir=std::string(root)+"/data/profiles";
        ds_ranking=ds_profile_dir+"/deepseek41-40x384.prof";
        ds_draft_ranking=ds_profile_dir+"/deepseek41-dspark-3x128.prof";
        if(!ds41_pack->same(b->pack) ||
           !ranking_pin.open_profile(ds_ranking,122900,"4acb3b1defb9a2fc791b7e6a0a86fbec69577903b7df76bcca36e9375bce87c4") ||
           !draft_ranking_pin.open_profile(ds_draft_ranking,3092,"c19861de959fc354187296dfe07f14524781ca712d7a001610c7e71206294bcd")) {
            bb88_set_err(b,"DS41 real pinned profile identity refused");
            bb88_set_state(b,BB88_STATE_FAILED);return;
        }
    }
    basalt::models::register_builtin_models();
    namespace gd = basalt::bridge::generic_draft;
    const bool draft = b->spec_mode != 0;
    if (b->ds41_real_profile && (draft||b->adaptive||b->batch_n!=1||b->tb_n!=1||b->shared_role!=0||
        c.spec!=0||!c.spec_given||c.expert_cache!=ds::slots||b->max_context!=ds::context||
        b->max_new_cap!=ds::cap||b->prefill_chunk!=ds::prefill)) {
        bb88_set_err(b,"DS41 real serial options refused");
        bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    if (b->adaptive ||
        (draft && (bb88_env_value("BLOOD_BB88_GENERIC_DRAFT") != "1" ||
                   (arch != "gemma4" && arch != "mistral5") ||
                   b->batch_n != 1 || b->tb_n != 1 || b->shared_role != 0))) {
        bb88_set_err(b, "generic: spec requires BLOOD_BB88_GENERIC_DRAFT=1, Gemma4 or Mistral5, "
                         "one serial unshared slot and adaptive off");
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    // The .basalt pack is BASALTMF, not raw GGUF: register the GGUF metadata view first (run_session_model's
    // pattern: ModelFile.open + load_meta + register_gguf_view). model_file stays alive for the GgufFile.
    basalt::core::ModelFile model_file;
    {
        std::string merr;
        const bool opened = model_file.open(b->pack, merr, true);
        const auto* meta = opened ? model_file.find("meta") : nullptr;
        if (opened && draft && (!meta || !meta->bytes || meta->bytes > (64ull << 20))) {
            bb88_set_err(b, "generic: missing or oversized draft-pack metadata");
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        if (!opened || !model_file.load_meta(merr) || !model_file.register_gguf_view(merr)) {
            bb88_set_err(b, "generic: cannot load the pack meta: " + merr);
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
    }
    std::unique_ptr<basalt::GgufFile> g;
    try {
        g = std::make_unique<basalt::GgufFile>(b->pack);
    } catch (const std::exception& e) {
        bb88_set_err(b, std::string("generic: cannot open the pack: ") + e.what());
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    const ModelAdapter* adapter = find_adapter(arch);
    if (adapter == nullptr) {
        bb88_set_err(b, "generic: no adapter for architecture '" + arch + "' (" + unavailable_architecture(arch) + ")");
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    if (const std::string verr = adapter->validate(*g); !verr.empty()) {
        bb88_set_err(b, "generic: " + arch + " validation: " + verr);
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    const int draft_cap = draft ? std::min(b->spec_width, gd::pack_capacity(*g, arch)) : 0;
    if (draft && (draft_cap < 1 || (arch == "mistral5" &&
        (!model_file.find("experts") || !model_file.find("experts.layout"))))) {
        bb88_set_err(b, "generic: " + arch + " missing supported native drafter metadata or tensor entries");
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    const ModelDesc desc = adapter->describe(*g);
    namespace ik = basalt::bridge::inkling_start;
    const bool ink_bounded=arch=="inkling2";
    int64_t ink_total=0;
    if(ink_bounded && (!b->inkling_profile||c.spec!=0||!c.spec_given||!c.expert_profile.empty()||
            desc.n_vocab!=basalt::inkling_profile::vocab||desc.n_layers!=24||desc.n_expert!=128||c.expert_cache!=3072||!ik::envelope(b->max_context,b->max_new_cap,c.expert_cache,
            bb88_env_value("BLOOD_M89_EXPERT_CACHE"),draft,b->adaptive,b->batch_n,b->tb_n,b->shared_role,desc,ink_total))) {
        bb88_set_err(b,"generic Inkling2: explicit bounded context/cache or serial greedy profile refused");
        bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    namespace gl = basalt::bridge::glm_chat;
    const auto glm_mode=gl::mode(arch,std::getenv("BLOOD_GLM_CHAT_BOUNDED"));
    const bool glm_bounded=glm_mode==gl::Mode::Bounded;
    if (glm_mode==gl::Mode::Invalid ||
        (glm_bounded && (!gl::exact_cache(std::getenv("BLOOD_M89_EXPERT_CACHE")) || !gl::allowed(b->max_context,b->max_new_cap,c.expert_cache,
                                        draft,b->adaptive,b->batch_n,b->tb_n,b->shared_role,
                                        basalt::platform::available_memory(),card.free_b,desc.context_length)))) {
        bb88_set_err(b,"generic GLM: bounded launch profile or resource floor refused");
        bb88_set_state(b,BB88_STATE_FAILED);
        return;
    }
    if (b->ds41_real_profile && (desc.n_vocab!=ds::vocab || desc.n_layers!=40 ||
        desc.n_embd!=5120 || desc.n_expert!=384 || desc.n_expert_used!=6 ||
        desc.n_ff_exp!=2304 || desc.context_length!=1048576)) {
        bb88_set_err(b,"DS41 real model geometry refused");
        bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    if (desc.n_vocab <= 0) {
        bb88_set_err(b, "generic: " + arch + " describes no vocabulary");
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    // M104: the per-bridge authoritative vocabulary bound - bb88_enqueue validates prompt ids against this
    // (set before the route reaches READY).
    b->vocab = desc.n_vocab;
    // The stock pack_tokens eos (pristine startup.cpp:83): read the pack's tokenizer/vocab.json, parse it
    // with the stop-name filter, and resolve each of the adapter's eos names to its id. The stock allows a
    // name to be missing individually while the remaining EOS are present - skip the names the pack's vocab
    // lacks, and fail only when NONE resolved. No GGUF array items, no hardcoded stop IDs.
    const TokenNames names = adapter->token_names();
    std::vector<uint8_t> text;
    basalt::core::Json vocab;
    std::string vocab_err;
    const auto wanted = [&](const std::string& key) {
        return std::find(names.eos.begin(), names.eos.end(), key) != names.eos.end();
    };
    b->eos_ids.clear();
    if (basalt::core::read_range(model_file.range("tokenizer/vocab.json"), text, vocab_err) &&
        basalt::core::parse_json((const char*) text.data(), text.size(), vocab, vocab_err, wanted)) {
        for (const std::string& name : names.eos)
            for (const auto& [key, value] : vocab.members)
                if (key == name) { b->eos_ids.push_back((int64_t) value.u64()); break; }
    }
    if (b->eos_ids.empty()) {
        bb88_set_err(b, "generic: " + arch + " pack's tokenizer/vocab.json named none of the adapter's stop tokens"
                         + (vocab_err.empty() ? std::string() : " (" + vocab_err + ")"));
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    // M104: the stop IDs must sit inside the model's own vocabulary bound.
    for (int64_t e : b->eos_ids) {
        if (e < 0 || e >= b->vocab) {
            bb88_set_err(b, "generic: " + arch + " stop token id " + std::to_string(e) +
                             " outside the vocabulary [0, " + std::to_string(b->vocab) + ")");
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
    }
    if(ink_bounded&&(b->eos_ids.size()!=1||b->eos_ids[0]!=basalt::inkling_profile::eos)){
        bb88_set_err(b,"Inkling2 exact EOS refused");bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    if (b->ds41_real_profile && (b->eos_ids.size()!=1 || b->eos_ids[0]!=1)) {
        bb88_set_err(b,"DS41 real EOS profile refused");
        bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    // the geometry the generic route runs with: greedy (spec 0), the bridge's max_context bounded by the
    // model's own, one resident session, the pinned single card.
    std::unique_ptr<bp::CommonOptions> own = adapter->make_options();
    if (!own) {
        bb88_set_err(b, "generic: " + arch + " made no options");
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    bp::CommonOptions& o = *own;
    o.model = b->pack;
    o.native_shards = { b->pack };
    o.max_context = b->max_context;
    o.max_new = (int) b->max_new_cap;
    o.spec = draft ? 1 + draft_cap : 0;
    o.spec_given = true;          // explicit: the stock adapter may not pick a different default
    // M109: Mistral5 only supports fp8/int8 KV (stock adapter); other validated paths retain fp16.
    o.kv = arch == "mistral5" ? "fp8" : "fp16";
    o.serve = false;              // the mailbox loop drives the ModelSession directly
    o.batch = 1;
    o.greedy = true;
    // no o.prefill_chunk here: CommonOptions (the generic adapter's options) carries no prefill_chunk -
    // that is qwen4exp Options' own field. The mailbox loop drives the prompt read in b->prefill_chunk
    // pieces (bb88_prefill_plan), and the model's prefill_chunk internally sub-chunks each call.
    o.prompt_cache_every = 0;
    o.expert_cache = c.expert_cache;
    o.gpus = basalt::model::GpuCards{};
    o.gpus.mode = bp::GpuMode::One;
    o.gpu = info.token;
    basalt::model::GpuCards::Card gc;
    gc.device = 0;
    gc.info = info;
    gc.index = card.index;
    gc.label = "GPU " + std::to_string(card.index) + " (" + card.name + ")";
    gc.free = card.free_b;
    o.gpus.cards.push_back(gc);
    if(glm_bounded) gl::options(o);
    ik::RamScope ink_ram;
    if(ink_bounded){
        if(!ink_ram.enter(basalt::platform::ram_reserve,basalt::platform::set_ram_reserve)){
            bb88_set_err(b,"generic Inkling2: RAM reserve refused");bb88_set_state(b,BB88_STATE_FAILED);return;
        }
        ik::options(o,ink_ram.reserve);o.suffix_draft=0;
    }
    if (b->ds41_real_profile && (!ds::bind_options(o,ds_ranking) || !ds_ram.enter())) {
        bb88_set_err(b,"DS41 real options / RAM reserve refused");
        bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    if (const auto code = adapter->finish_flags(o); code && *code != 0) {
        bb88_set_err(b, "generic: " + arch + " flag validation failed: " + std::to_string(*code));
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    if (draft && o.spec != 1 + draft_cap) {
        bb88_set_err(b, "generic: the native adapter declined the requested draft window");
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    // Same spec/draft load fields as stock generate/adapter.cpp::load_request.
    LoadRequest lreq;
    lreq.paths = { b->pack };
    lreq.gpus = o.gpus;
    lreq.max_context = o.max_context;
    lreq.sessions = 1;
    lreq.expert_cache = o.expert_cache;
    lreq.spec = o.spec;
    lreq.draft = draft;
    lreq.kv = o.kv;
    lreq.prompt_skip = true;
    lreq.prompt_cache_every = 0;
    lreq.profile_dir = basalt::platform::install_root() + "/data/profiles";
    // The guarded worker has already verified the selected CUDA device by UUID
    // and PCI. No other card, no model allocation before the actual plan.
    namespace ink=basalt::inkling_profile;
    const auto ink_sample=[&](ik::Room& r){
        basalt::platform::HostMemory hm;size_t free_b=0,total_b=0;int dev=-1;
        if(!basalt::platform::host_available_memory(hm)||cudaGetDevice(&dev)!=cudaSuccess||dev!=0||
            cudaMemGetInfo(&free_b,&total_b)!=cudaSuccess)return false;
        r={hm.physical_available,hm.commit_available,hm.available,hm.pinnable,
            std::min<uint64_t>(card.free_b,free_b),std::min<uint64_t>(card.vram,total_b)};
        return ik::valid(r);
    };
    if(ink_bounded){
        lreq.kv_floor=basalt::core::kKvFloorFull;
        if(!ink_pin||!ink_pin->same(b->pack)||!ink::scope_env()||!ik::bind(o,lreq,c.expert_cache,ink_ram.reserve)){
            bb88_set_err(b,"generic Inkling2: actual load profile refused");bb88_set_state(b,BB88_STATE_FAILED);return;
        }
        ik::Need need;ik::Result check=ik::Result::Query;ik::Room latest;
        try{
            check=ik::gate([&](ik::Room& r){if(!ink_sample(r)||!ink::start_room(r))return false;latest=r;return true;},
                [&](const ik::Room& r,MemoryPlan& plan){
                    o.gpus.cards[0].free=r.card_free;lreq.gpus.cards[0].free=r.card_free;
                    MemoryAsk ask;ask.o=&o;ask.file=&model_file;ask.req=lreq;ask.kv=lreq.kv;ask.context=lreq.max_context;
                    ask.host_available=r.available;ask.host_pinnable=r.pinnable;
                    CardRoom room;room.device=0;room.visible=card.index;room.free=r.card_free;room.total=r.card_total;ask.cards.push_back(room);
                    adapter->plan_memory(ask,plan); // the actual stock Inkling planner, same LoadRequest as start
                    if(plan.reason.empty()&&plan.cards.size()==1)basalt::model::settle(plan); // stock verdict, one card only
                    if(!ink::strict_plan(plan))plan.reason="Inkling2 strict all-resident placement refused";
                },c.expert_cache,ink_total,ink_ram.reserve,need);
        }catch(...){bb88_set_err(b,"generic Inkling2: stock memory plan failed");bb88_set_state(b,BB88_STATE_FAILED);return;}
        if(check!=ik::Result::Ok||!ink::guarded_need(need,latest,ink_ram.reserve)){
            fprintf(stderr,"bb88 Inkling2 pre-start guard refused status=%d\n",int(check));
            bb88_set_err(b,"generic Inkling2: stock plan or physical/commit/VRAM headroom refused");bb88_set_state(b,BB88_STATE_FAILED);return;
        }
        o.gpus.cards[0].free=latest.card_free;lreq.gpus.cards[0].free=latest.card_free;
        fprintf(stderr,"bb88 Inkling2 bounded plan: context=%lld expert_cache=%d host_bytes=%llu gpu_bytes=%llu host_with_reserve=%llu commit_with_reserve=%llu gpu_with_reserve=%llu\n",
            (long long)lreq.max_context,lreq.expert_cache,(unsigned long long)need.host,(unsigned long long)need.gpu,
            (unsigned long long)need.physical,(unsigned long long)need.commit,(unsigned long long)need.card);
    }
    if(ink_bounded&&(!ink_pin->same(b->pack)||!ink::scope_env())){
        bb88_set_err(b,"Inkling2 pinned input/profile changed");bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    gl::RamScope glm_ram;
    if(glm_bounded) {
        if (!gl::bind(o,lreq) || !glm_ram.enter(basalt::platform::ram_reserve,basalt::platform::set_ram_reserve)) {
            bb88_set_err(b,"generic GLM: bounded load request or RAM reserve refused");
            bb88_set_state(b,BB88_STATE_FAILED);
            return;
        }
        fprintf(stderr,"bb88 GLM bounded load: context=%lld max_new=%lld expert_cache=%d resident_bytes=%llu ram_reserve_bytes=%llu vram_reserve_mib=%d spec=%d kv=%s\n",
            (long long)lreq.max_context,(long long)o.max_new,lreq.expert_cache,(unsigned long long)lreq.resident_budget,
            (unsigned long long)basalt::platform::ram_reserve(),lreq.vram_reserve_mib,lreq.spec,lreq.kv.c_str());
    }
    Started started;
    basalt::model::Result r;
    const Bb88HostGateDiag host_load_diag(arch.c_str());
    try {
        if (b->ds41_real_profile) {
            size_t free_b=0,total_b=0;
            // The exact stock planner may scan F32 router payload. This is only
            // reachable with separately approved external stock-plan evidence.
            std::string still_approved;ds::PlanNeed need;
            if (b->quit.load()||!ds::scope_env()||!ds::approval(still_approved)||!ds::external_plan(still_approved)||
                !ds::bind_request(o,lreq,ds_profile_dir)||
                !ds41_pack->same(b->pack)||!ranking_pin.same(ds_ranking)||!draft_ranking_pin.same(ds_draft_ranking)||
                cudaMemGetInfo(&free_b,&total_b)!=cudaSuccess ||
                !ds::live_plan(*adapter,o,lreq,model_file,*ds41_pack,(uint64_t)free_b,(uint64_t)total_b,need)) {
                bb88_set_err(b,"DS41 real live stock plan refused");
                bb88_set_state(b,BB88_STATE_FAILED);return;
            }
            size_t fresh_b=0,fresh_total=0;
            if (b->quit.load()||!ds::scope_env()||!ds41_pack->same(b->pack)||!ranking_pin.same(ds_ranking)||!draft_ranking_pin.same(ds_draft_ranking)||
                cudaMemGetInfo(&fresh_b,&fresh_total)!=cudaSuccess||fresh_b<free_b||fresh_total!=total_b||
                !ds::live_memory(fresh_b,need.host,need.gpu)) {
                bb88_set_err(b,"DS41 real pinned input/profile or resource changed");
                bb88_set_state(b,BB88_STATE_FAILED);return;
            }
        }
        r = adapter->start(lreq, started);
    } catch (const std::exception& e) {
        bb88_set_err(b, std::string("generic: start threw: ") + e.what());
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    if (!r.ok() || !started.model || started.sessions.empty() || !started.sessions[0]) {
        bb88_set_err(b, "generic: " + arch + " start: " + r.message);
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    if(ink_bounded&&(started.model->context()!=ik::context||started.sessions.size()!=1)){
        bb88_set_err(b,"generic Inkling2: loaded context/session count differs from guarded plan");bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    ModelSession* session = started.sessions[0].get();
    int64_t loaded_context = started.model->context();
    if (glm_bounded) {
        auto* owner = dynamic_cast<basalt::models::glm5next::GlmSession*>(session);
        if (started.sessions.size()!=1 || !owner || !gl::allocated_context(*owner)) {
            bb88_set_err(b,"generic GLM: allocated session context does not match bounded launch profile");
            bb88_set_state(b,BB88_STATE_FAILED);
            return;
        }
        loaded_context = static_cast<int64_t>(owner->caches().context());
    }
    auto* ds_owner=b->ds41_real_profile?dynamic_cast<basalt::models::deepseek41::Session*>(session):nullptr;
    if (b->ds41_real_profile && (b->quit.load()||!ds_owner||started.sessions.size()!=1 || loaded_context!=ds::context ||
        ds_owner->bridge_context()!=ds::context || session->max_window()!=1)) {
        bb88_set_err(b,"DS41 real allocated context/session refused");
        bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    if (loaded_context != 0) b->max_context = std::min(b->max_context, loaded_context);
    if (const basalt::model::Result pr = session->prepare(); !pr.ok()) {
        bb88_set_err(b, "generic: session prepare: " + pr.message);
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    if(ink_bounded){ik::Room after;if(session->max_window()!=1||!ink_sample(after)||!ink::runtime_room(after,ink_ram.reserve)){
        bb88_set_err(b,"generic Inkling2: post-prepare headroom or greedy window refused");bb88_set_state(b,BB88_STATE_FAILED);return;
    }}
    if (b->ds41_real_profile) {
        size_t free_b=0,total_b=0;
        if (b->quit.load()||ds_owner->bridge_context()!=ds::context || session->max_window()!=1 ||
            cudaMemGetInfo(&free_b,&total_b)!=cudaSuccess || !ds::ready_floor(free_b)) {
            bb88_set_err(b,"DS41 real post-prepare resource floor refused");
            bb88_set_state(b,BB88_STATE_FAILED);return;
        }
    }
    if(glm_bounded && (basalt::platform::available_memory()<gl::ram_floor ||
                       session->max_window()!=1)) {
        bb88_set_err(b,"generic GLM: post-prepare RAM floor or greedy window refused");
        bb88_set_state(b,BB88_STATE_FAILED);
        return;
    }
    if (draft) {
        if (session->max_window() < 2) {
            bb88_set_err(b, "generic: the loaded session did not attach a native drafter");
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        b->generic_draft = arch == "gemma4" ? gd::Family::Gemma4 : gd::Family::Mistral5;
        b->generic_draft_cap = std::min(draft_cap, session->max_window() - 1);
    }
    if (draft)
        fprintf(stderr, "bb88 generic route: arch=%s n_vocab=%lld context=%lld eos_ids=%zu "
                        "(greedy, spec %d, native_draft_cap %d)\n", arch.c_str(),
                (long long) desc.n_vocab, (long long) loaded_context, b->eos_ids.size(), o.spec,
                b->generic_draft_cap);
    else
        fprintf(stderr, "bb88 generic route: arch=%s n_vocab=%lld context=%lld eos_ids=%zu (greedy, spec 0)\n",
                arch.c_str(), (long long) desc.n_vocab, (long long) loaded_context, b->eos_ids.size());
    // The native position-zero prefill (or one-row anchor for a one-token
    // prompt) resets request-local state. The loaded model and reusable graphs stay.
    host_load_diag.finish("load_prepare",0,true);
    bb88_mailbox_loop(b, *session, [] {}, [](const int32_t*, int) {},arch.c_str());
}

static void bb88_worker_real(bb88_bridge* b, const bb88_cfg& c) {
    namespace flash = basalt::flash_profile;
    basalt::inkling_profile::PackPin ink_pack;
    if(b->inkling_profile&&!ink_pack.open(b->pack)){
        bb88_set_err(b,"Inkling2 exact pack identity refused");bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    flash::PackPin flash_pack;
    flash::PackPin flash_ranking;
    flash::RamScope flash_ram;
    if (b->flash_next_profile && !flash_pack.open(b->pack)) {
        bb88_set_err(b,"FlashNext exact pack identity refused");
        bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    basalt::ds41_profile::PackPin ds41_pack;
    if (b->ds41_real_profile && !ds41_pack.open(b->pack)) {
        bb88_set_err(b,"DS41 real exact pack identity refused");
        bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    bb88_card card;
    std::string msg;
    const bb88_guard_proof* proof = b->has_proof ? &b->proof : nullptr;
    const int grc = bb88_guard_core(c, card, msg, proof);
    // M91: the guard's diagnostic line on stderr - every NVML number it saw, on BOTH the pass and
    // the refusal path, so stderr carries the
    // verdict's inputs without a separate instrumented build. M91R: the proof's presence/validity
    // rides along (the empty-list exemption keys on it).
    fprintf(stderr, "m88 guard %s: %s\n", grc == BB88_RC_OK ? "PASSED" : "REFUSED",
            bb88_guard_diag(card, (unsigned) GetCurrentProcessId(), proof).c_str());
    if (grc != BB88_RC_OK) {
        bb88_set_err(b, msg);
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    // uuid AND pci must name the SAME card: the guard picked by uuid; the pci must agree.
    if (!c.gpu_pci.empty() && bb88_lower(card.pci) != bb88_lower(c.gpu_pci)) {
        bb88_set_err(b, "guard: the uuid card (GPU " + std::to_string(card.index) + ", pci " + card.pci +
                             ") does not match the required pci " + c.gpu_pci);
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    // The mask BEFORE any upstream call: cudart reads CUDA_VISIBLE_DEVICES at the process's first CUDA
    // call and never re-reads it; the mock arm is pure host, so this worker's narrowing is the
    // process's first chance to bind the runtime to the chosen card. Raw Win32 first (process
    // environment block), then upstream's own apply_gpus (same value, idempotent). M89: the mask is
    // the PINNED index - never another card, no runtime switching.
    const std::string mask = kPinUuidStorage;
    SetEnvironmentVariableA("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    SetEnvironmentVariableA("CUDA_VISIBLE_DEVICES", mask.c_str());
    char readback[64] = {0};
    if (GetEnvironmentVariableA("CUDA_VISIBLE_DEVICES", readback, (DWORD) sizeof readback) <= 0 || readback[0] == 0) {
        bb88_set_err(b, "guard: no device mask after narrowing - refused (default no-mask rejection)");
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    // Qwen adapter stop IDs are resolved from the vocab in the native serve hook. The expert-profile lookup
    // is Qwen-specific (qwen::cli::profile_key over the pack meta) and moved into the qwen4exp branch below -
    // the generic route neither uses nor requires it, and must not be blocked by a missing Qwen profile.

    // upstream's own narrowing (NVML-only, no CUDA call): the same mask, via the pinned entries
    bool known = false;
    const std::vector<bp::GpuCard> visible = bp::visible_gpus(known);
    bp::GpuCard info;
    info.token = mask;
    info.smi = card.index;
    info.name = card.name;
    info.vram = card.vram;
    info.cc_major = card.cc_major;
    info.cc_minor = card.cc_minor;
    if (!known || visible.size() != 1 || visible[0].token != mask ||
        visible[0].smi != card.index) {
        bb88_set_err(b, "guard: the explicit mask does not map to exactly the selected NVML card");
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    bp::apply_gpus(visible, {0});
    if (bb88_env_value("CUDA_VISIBLE_DEVICES") != mask) {
        bb88_set_err(b, "guard: exact UUID mask changed during device selection");
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }
    {
        int device_count = -1;
        const cudaError_t ce = cudaGetDeviceCount(&device_count);
        if (ce != cudaSuccess) {
            bb88_set_err(b, std::string("guard: cudaGetDeviceCount failed under the pinned mask: ") +
                                 cudaGetErrorString(ce));
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        if (device_count != 1) {
            bb88_set_err(b, "guard: CUDA_VISIBLE_DEVICES=" + mask + " must expose exactly 1 device, got " +
                                 std::to_string(device_count) + " - refused");
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        cudaDeviceProp prop;
        std::memset(&prop, 0, sizeof prop);
        const cudaError_t e = cudaGetDeviceProperties(&prop, 0);
        if (e != cudaSuccess) {
            bb88_set_err(b, std::string("guard: cudaGetDeviceProperties failed under the pinned mask: ") +
                                 cudaGetErrorString(e));
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        // The pinned NVML uuid string -> its 16 raw bytes ("GPU-" + 4-2-2-2-6 hex groups).
        auto uuid_bytes = [](const std::string& u, unsigned char out[16]) -> bool {
            std::string h;
            const std::string prefix = "GPU-";
            if (u.size() <= prefix.size() || bb88_lower(u.substr(0, prefix.size())) != bb88_lower(prefix)) return false;
            for (size_t i = prefix.size(); i < u.size(); ++i)
                if (u[i] != '-') h += u[i];
            if (h.size() != 32) return false;
            for (int i = 0; i < 16; ++i) {
                const std::string byte = h.substr((size_t) i * 2, 2);
                char* end = nullptr;
                const unsigned long v = std::strtoul(byte.c_str(), &end, 16);
                if (end == byte.c_str() || *end != 0) return false;
                out[i] = (unsigned char) v;
            }
            return true;
        };
        unsigned char want_uuid[16] = {0}, got_uuid[16] = {0};
        if (!uuid_bytes(card.uuid, want_uuid)) {
            bb88_set_err(b, "guard: the pinned card's NVML uuid \"" + card.uuid +
                                 "\" does not parse to 16 bytes - refused");
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        std::memcpy(got_uuid, prop.uuid.bytes, 16);
        if (std::memcmp(want_uuid, got_uuid, 16) != 0) {
            char want_hex[40] = {0}, got_hex[40] = {0};
            for (int i = 0; i < 16; ++i) {
                std::snprintf(want_hex + i * 2, 3, "%02x", want_uuid[i]);
                std::snprintf(got_hex + i * 2, 3, "%02x", got_uuid[i]);
            }
            bb88_set_err(b, std::string("guard: the CUDA device 0 under the pinned mask has uuid bytes ") +
                                 got_hex + ", the pinned card's are " + want_hex + " - refused");
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        // pci normalization, parsed not guessed: NVML busId in domain:bus:device.function form is
        // domain:bus:device.function (4 hex fields); cudaDeviceGetPCIBusId on Windows returns
        // a concatenated domain+bus value - 3 fields whose first is domain(4 hex)+bus(2 hex) merged. Both parse to
        // the numeric (domain, bus, device, function) tuple and are compared as numbers.
        auto parse_pci = [](const std::string& raw, unsigned& dom, unsigned& bus, unsigned& dev,
                            unsigned& func) -> bool {
            std::vector<std::string> parts;
            std::string cur;
            for (char ch : raw) {
                if (ch == ':' || ch == '.') {
                    if (!cur.empty()) parts.push_back(cur);
                    cur.clear();
                } else {
                    cur += ch;
                }
            }
            if (!cur.empty()) parts.push_back(cur);
            char* end = nullptr;
            auto hx = [&](const std::string& s) -> unsigned {
                return (unsigned) std::strtoul(s.c_str(), &end, 16);
            };
            if (parts.size() == 4) {
                dom = hx(parts[0]); bus = hx(parts[1]); dev = hx(parts[2]); func = hx(parts[3]);
                return true;
            }
            if (parts.size() == 3) {
                const std::string& f0 = parts[0];
                if (f0.size() <= 2) {
                    dom = 0; bus = hx(f0);
                } else {
                    dom = hx(f0.substr(0, f0.size() - 2));
                    bus = hx(f0.substr(f0.size() - 2));
                }
                dev = hx(parts[1]); func = hx(parts[2]);
                return true;
            }
            return false;
        };
        unsigned wdom = 0, wbus = 0, wdev = 0, wfunc = 0, gdom = 0, gbus = 0, gdev = 0, gfunc = 0;
        if (!parse_pci(card.pci, wdom, wbus, wdev, wfunc)) {
            bb88_set_err(b, "guard: the pinned pci \"" + card.pci + "\" does not parse - refused");
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        char pci_buf[64] = {0};
        const cudaError_t pe = cudaDeviceGetPCIBusId(pci_buf, (int) sizeof pci_buf, 0);
        if (pe != cudaSuccess) {
            bb88_set_err(b, std::string("guard: cudaDeviceGetPCIBusId failed under the pinned mask: ") +
                                 cudaGetErrorString(pe));
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        if (!parse_pci(pci_buf, gdom, gbus, gdev, gfunc)) {
            bb88_set_err(b, std::string("guard: the CUDA device 0's pci \"") + pci_buf +
                                 "\" does not parse - refused");
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        if (wdom != gdom || wbus != gbus || wdev != gdev || wfunc != gfunc) {
            char want_s[64], got_s[64];
            std::snprintf(want_s, sizeof want_s, "%x:%x:%x:%x", wdom, wbus, wdev, wfunc);
            std::snprintf(got_s, sizeof got_s, "%x:%x:%x:%x", gdom, gbus, gdev, gfunc);
            std::string m = "guard: the CUDA device 0 under the pinned mask is pci (dom:bus:dev:func) ";
            m += got_s;
            m += " (raw \"";
            m += pci_buf;
            m += "\"), the pinned card is ";
            m += want_s;
            m += " (raw \"";
            m += card.pci;
            m += "\") - refused";
            bb88_set_err(b, m);
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        std::string n1 = card.name, n2 = prop.name;
        for (char& ch : n1) ch = (char) std::tolower((unsigned char) ch);
        for (char& ch : n2) ch = (char) std::tolower((unsigned char) ch);
        if (n1 != n2) {
            bb88_set_err(b, std::string("guard: the CUDA device 0 is \"") + prop.name +
                             "\", not the pinned card's \"" + card.name + "\" - refused");
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
    }
    // The worker now has actual CUDA masked UUID/PCI/name verification.
    // Keep only its verified identity for a subsequent read-only NVML query.
    b->vram_pin.bind(card.index,card.uuid,card.pci,card.vram);
    b->guard_passed.store(true);

    // M104: the pack's architecture picks the route. qwen4exp keeps the dedicated serve::Engine/Session path
    // verbatim below; any other registered architecture (museglimmer first) runs the generic ModelAdapter
    // route. The arch is read from the pack's own metadata - never hardcoded, never a caller claim.
    std::string pack_arch;
    {
        // The .basalt pack is BASALTMF, not raw GGUF: register the GGUF metadata view first so
        // GgufFile(path) serves meta.gguf_kv (the run_session_model pattern).
        basalt::core::ModelFile mf;
        std::string merr;
        if (!mf.open(b->pack, merr, true) || !mf.load_meta(merr) || !mf.register_gguf_view(merr)) {
            bb88_set_err(b, "cannot load the pack meta: " + merr);
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        std::unique_ptr<basalt::GgufFile> pg;
        try {
            pg = std::make_unique<basalt::GgufFile>(b->pack);
        } catch (const std::exception& e) {
            bb88_set_err(b, std::string("cannot read the pack architecture: ") + e.what());
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        if (const basalt::MetaValue* av = pg->get("general.architecture"); av != nullptr && !av->s.empty())
            pack_arch = av->s;
        else {
            bb88_set_err(b, "the pack names no general.architecture - cannot pick the model route");
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
    }
    // M121: prefix reuse (M120) is restricted to the qwen4exp path - the generic route's ModelSession
    // state differs (see m120_qwen4exp). Set from the pack's own architecture.
    b->m120_qwen4exp = (pack_arch == "qwen4exp");
    if (b->flash_next_profile && pack_arch!="qwen4exp") {
        bb88_set_err(b,"FlashNext actual architecture refused");
        bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    if (b->inkling_profile!=(pack_arch=="inkling2")) {
        bb88_set_err(b,"Inkling2 actual architecture/profile refused");bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    if (b->ds41_real_profile && pack_arch!="deepseek41") {
        bb88_set_err(b,"DS41 real architecture refused");
        bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    if(b->lora_enabled && pack_arch!="qwen4exp"){
        bb88_set_err(b,"serial LoRA supports qwen4exp only");bb88_set_state(b,BB88_STATE_FAILED);return;
    }
    if (pack_arch != "qwen4exp") {
        bb88_run_generic(b, c, card, info, pack_arch, b->inkling_profile?&ink_pack:nullptr, b->ds41_real_profile?&ds41_pack:nullptr);
        return;
    }
    // M104: the expert-profile lookup is Qwen-specific (qwen::cli::profile_key over the pack meta); it runs
    // only on the qwen4exp path. run_generic does not use it.
    std::string key;
    const std::string prof = bb88_resolve_profile(c.expert_profile, b->pack, key);
    if (!key.empty() && prof.empty()) {
        bb88_set_err(b, "no expert profile for " + key + " under the install roots; serving refuses a start without "
                             "one (engine_run.cpp:132)");
        bb88_set_state(b, BB88_STATE_FAILED);
        return;
    }

    // the Options the serve start carries into run_engine (the bb87 fill, o.serve = true: the load chain
    // runs once; the prompts come per request through the mailbox, so o.tokens stays empty)
    qwen::Options o;
    o.model = b->pack;
    o.max_new = (int) b->max_new_cap;
    o.max_context = b->max_context;
    o.spec = c.spec;
    // M117: the frontend's spec is explicit (m89_chat.blood passes 5 to bb_m89_open_real), so it IS
    // given - stock's --spec 5 carries spec_given=true. The bridge left o.spec_given=false, so
    // run_engine's resolve_model_options (options.cpp:44, !spec_given + dflash2) overwrote o.spec with
    // the built-in default 8, and normalize_speculation_options (options.cpp:220-238, suffix_draft
    // default 3 > 0) then kept 8 (lookup_window = min(8+2, kGlueMaxT=8) = 8). Stock's --spec 5 is
    // given: resolve keeps 5, normalize resizes it to lookup_window(5) = min(5+2, 8) = 7 (the suffix
    // drafter's +2 lookup bonus, capped at kGlueMaxT). So stock runs S=7 (capture T1..7, max_window=7,
    // draft_end cap 6, n_drafted 6, T7) while the bridge ran S=8 (T1..8, max_window 8, cap 7, T8) from
    // the SAME frontend spec=5. With BLOOD_M117_SPEC_GIVEN=1 the bridge marks the spec given, and
    // run_engine's resolve+normalize land on stock's o.spec=7 / S=7 / T7 exactly. Greedy output is
    // unchanged (the verify confirms the argmax regardless of width); only the window width, offered
    // and timing change. Together with M116's draft_end cap (max_window()-1 = 6 here) the bridge's
    // n_drafted reaches 6 and its width profile matches stock's.
    if (c.spec_given) o.spec_given = true;
    if (b->tb_trace) std::fprintf(stderr, "b1 tb options spec=%d given=%d stock_text=%d\n",
        o.spec, (int)o.spec_given, (int)b->tb_stock_text);
    // M119: stock-equivalent prefill plan (opt-in BLOOD_M119_PREFILL_STOCK=1, default off = the bridge's
    // current prefill_chunk=b->prefill_chunk (1024), prefill_given=true). Stock serves with no explicit
    // --prefill, so resolve_model_options (options.cpp:45-48, !prefill_given) sets prefill_auto=true,
    // prefill_auto_max=65536 and o.prefill_chunk=65536; warm_prompt_path (serve.cpp:245-247) then warms at
    // chunk=min(65536, kWarmChunk=16384)=16384 (n1=16385, n2=8449 at stock's max_context), and the prompt
    // path's complement/lend region is sized for 65536-token chunks (stock: 9.76 GiB complement, 5853 lendable
    // slots, borrows 1864 cache slots/3.07 GiB). The bridge forced prefill_chunk=1024/given=true, so its
    // prompt path warmed at 1025/769 tokens and chunked prefill reads at 1024 (a 4096-token prompt = 4
    // prefill_chunk calls), with a 1.92 GiB complement / 1107 lendable / 327 borrowed (0.54 GiB) - about 5x
    // smaller. With M119 on the bridge leaves prefill_given=false (run_engine's resolve lands o.prefill_chunk
    // =65536, prefill_auto=true, exactly stock's !prefill_given path; the Qwen4 expert profile is non-empty so
    // options.cpp:68 does not shrink it to 2048) and sets the mailbox's prefill chunk to max_context, so one
    // prefill_chunk call covers the whole prompt (<= max_context) at the engine's 65536 auto chunk - stock's
    // solo-read shape, no mailbox/engine chunk contract mismatch (mailbox chunk <= engine o.prefill_chunk).
    // The long-context prefill gain (fewer, larger prefill_chunk calls; a prompt path warmed and lent at 65536
    // shapes) is Root's GPU run to measure; decode windows are untouched (prefill is the prompt read). Default
    // off keeps the bridge's 1024-chunk plan verbatim.
    const bool m119_prefill_stock = bb88_env_value("BLOOD_M119_PREFILL_STOCK") == "1";
    if (m119_prefill_stock) b->prefill_chunk = b->max_context;   // the mailbox's prefill plan: one call for the whole prompt
    o.prefill_chunk = b->prefill_chunk;
    o.prefill_given = !m119_prefill_stock;   // M119: let run_engine's resolve_model_options set the stock auto prefill (65536)
    // M122: force the read segmentation (slot_read.cpp:213 window = n_tokens <= o.short_read; default 64,
    // flag_defaults.hpp:46). BLOOD_M122_SHORT_READ=<N> overrides o.short_read for the forced
    // same-segmentation oracle: a huge N sends every read (cold full prefill AND warm short suffix) through
    // read_windows; 0 sends every read through the batched read_prompt/MMQ path. Unset = the default 64.
    { const char* m122_sr = std::getenv("BLOOD_M122_SHORT_READ");
      if (m122_sr != nullptr && m122_sr[0]) { const long long m122_sr_v = std::strtoll(m122_sr, nullptr, 10); if (m122_sr_v >= 0) o.short_read = m122_sr_v; } }
    b->tb_short_read = o.short_read;
    if(b->lora_enabled){o.adapters=basalt::bridge::serial_lora::named(b->lora);o.spec=0;o.spec_given=true;}
    o.greedy = true;
    o.kv = "fp16";       // explicit v0.12 default, match the stock comparator
    o.prompt_cache = 0;  // mailbox rereads each prompt; do not allocate unused stock checkpoints
    o.serve = true;
    // M323/M324: the opt-in segmented (elastic) expert cache for the m170cb bridge lane. The bridge does
    // NOT run the native CLI parser, so o.vram_elastic defaults to false -> the cache opens as ONE
    // cudaMalloc (non-segmented, ExpertCache::segmented() = !segs_.empty() is false) -> kv.cpp:683's
    // `!xc.segmented()` guard returns fail_room() BEFORE the :693 shrink floor. That makes kv.cpp:693 the
    // m248 admission site unreachable in the m170cb lane - and it is the ONLY one of the three m248 sites
    // reachable there, because the m170cb bridge lane (per-slot prefill_chunk + tb_loop) BYPASSES the
    // stock serve session_pool admission, so prompt_preempt_wanted (session_pool.cpp:535/592 ->
    // slot_preempt_room_wanted) and preempt_for (session_pool.cpp:479 -> slot_kv_fits_after) are never
    // called. BLOOD_BB88_VRAM_ELASTIC=1 sets o.vram_elastic (the cache opens in physical segments,
    // cache_size.cpp:549 set_segment_bytes; serve mode + one GPU + segment >= 64 MiB per cache_size.cpp:551),
    // so the kv.cpp:693 shrink floor becomes reachable under a KV-grow shrink pressure (add > room).
    // BLOOD_BB88_VRAM_SEGMENT_MIB sets the segment size (default 256).
    if (bb88_env_value("BLOOD_BB88_VRAM_ELASTIC") == "1") {
        o.vram_elastic = true;
        const char* m324_seg = std::getenv("BLOOD_BB88_VRAM_SEGMENT_MIB");
        o.vram_segment_mib = (m324_seg && m324_seg[0]) ? std::atoi(m324_seg) : 256;
    }
    // M324: the opt-in VRAM reserve for the m170cb bridge lane, so the bounded config can constrain the
    // KV room below the prompt's grow (add > room) and reach the kv.cpp:693 shrink floor. The bridge does
    // not run the native CLI parser, so o.vram_reserve_mib keeps the model default (700 MiB) and the room
    // stays ample (90 GiB free) -> add <= room -> the elastic-shrink pass at kv.cpp:665 maps and breaks
    // before :693. BLOOD_BB88_VRAM_RESERVE_MIB sets o.vram_reserve_mib, shrinking read_kv_vram_room so a
    // ~16000-token prompt's KV grow (add ~0.5 GiB) exceeds the room -> the shrink pass reaches :693.
    // M330 (Luna's read-only audit): the bridge does NOT run the native CLI parser, so o.vram_reserve_given
    // defaults to false, and engine_run.cpp:313-317 resolves the reserve via
    // resolve_vram_reserve(given, asked, default, floor) = given ? asked : default (flag_rules.hpp:28-39).
    // The old hook set o.vram_reserve_mib from BLOOD_BB88_VRAM_RESERVE_MIB but NEVER set o.vram_reserve_given,
    // so given stayed false and the resolver DISCARDED the asked value in favour of the model default (700 on
    // qwen4exp) - BLOOD_BB88_VRAM_RESERVE_MIB=88000 was silently overwritten, the room stayed ample
    // (free ~96 GiB - 700), add <= room, and the M326 normal run logged skip_no_room_pressure=3 (no pressure,
    // the kv.cpp:693 shrink floor never reached). Fix: parse with overflow/range validation, set
    // o.vram_reserve_given=true ONLY for a valid explicit override (so the resolver honours it), leave the
    // unset default unchanged, and FAIL CLOSED with a named diagnosis on an invalid value (malformed /
    // negative / overflow / over the card) rather than silently falling back to the default.
    if (const char* m324_res = std::getenv("BLOOD_BB88_VRAM_RESERVE_MIB")) {
        if (m324_res[0]) {
            // strtoll (overflow saturates to LLONG_MAX -> caught by the range check); atoi would silently wrap.
            char* m324_end = nullptr;
            const long long m324_parsed = std::strtoll(m324_res, &m324_end, 10);
            const bool m324_malformed = (m324_end == m324_res) || (m324_end != nullptr && *m324_end != '\0');
            const bool m324_out_of_range = (m324_parsed < 0) || (m324_parsed > 4194304);   // negative or > 4 TiB in MiB
            if (m324_malformed || m324_out_of_range) {
                const std::string m324_diag = std::string("m170cb bridge: BLOOD_BB88_VRAM_RESERVE_MIB='") + m324_res +
                    "' is invalid (malformed=" + std::to_string((int) m324_malformed) + " out_of_range=" +
                    std::to_string((int) m324_out_of_range) + " parsed=" + std::to_string(m324_parsed) +
                    ") - fail closed, refusing to load with a silently-discarded reserve (the given?asked:default"
                    " resolver at engine_run.cpp:313 would drop it if o.vram_reserve_given stayed false)";
                basalt::log::error("basalt serve", "%s", m324_diag.c_str());
                // fail closed: bb88_worker_real is void, so the named diagnosis goes on the handle (b->err) and
                // the worker aborts BEFORE the engine load (b->m is NOT held here - the option setup reads/writes
                // the b-> fields unguarded - so bb88_set_err's lock is safe, no EDEADLK).
                bb88_set_err(b, m324_diag);
                return;
            }
            o.vram_reserve_mib = (int) m324_parsed;
            o.vram_reserve_given = true;   // THE FIX: honour the explicit override (resolve_vram_reserve given?asked:default)
            basalt::log::info("basalt serve",
                "m170cb bridge: BLOOD_BB88_VRAM_RESERVE_MIB=%lld explicit -> o.vram_reserve_mib=%d given=true"
                " (vram_elastic=%d segment_mib=%d; the resolver honours the asked value, the room shrinks so add > room"
                " reaches the kv.cpp:693 shrink floor)",
                m324_parsed, o.vram_reserve_mib, (int) o.vram_elastic, o.vram_segment_mib);
        }
        // unset / empty string: o.vram_reserve_given stays false, o.vram_reserve_mib stays the model default - unchanged.
    } else {
        basalt::log::info("basalt serve",
            "m170cb bridge: BLOOD_BB88_VRAM_RESERVE_MIB unset -> o.vram_reserve_given=false, model default reserve"
            " (vram_elastic=%d segment_mib=%d)", (int) o.vram_elastic, o.vram_segment_mib);
    }
    // M173/M162: the vision opt-in per the stock spec (arguments.cpp:215: --vision sets o.vision AND
    // o.vision_in_engine). o.vision builds the device's image-position table at load (sessions.cpp:201)
    // - without it the prefill's image path refuses with "qwen4exp: started without --vision" (the
    // M159 real-run failure: Iris's GEN4 run, prefill state 5, gen=[]). o.vision_in_engine = true
    // matches stock --vision exactly (the in-process encoder reads the pack's vision/mmproj in place;
    // the bridge's rows are external via bb88_enqueue_embeds, but the session setup is stock's).
    // The image_pad id: stock resolves it from the pack's vocab at startup (startup.cpp:116); the
    // bridge does not run that resolution, so it is set explicitly - the qwen4exp pack's
    // <|image_pad|> (248056, verified from the pack's own tokenizer/vocab.json, M159);
    // BLOOD_M162_IMAGE_PAD_ID overrides.
    o.vision = !b->flash_next_profile;
    o.vision_in_engine = !b->flash_next_profile;
    if (!b->flash_next_profile) {
        const char* m162_pad = std::getenv("BLOOD_M162_IMAGE_PAD_ID");
        o.image_pad_id = (m162_pad && m162_pad[0]) ? std::strtoll(m162_pad, nullptr, 10) : 248056;
        o.image_pad_given = true;
    }
    // M226: the REAL engine must carry the tb/cb slot count, not a hardcoded 1. run_engine's load
    // chain (Engine::serve slot bookkeeping; session_engine.cpp: one Session per slot) consumes
    // o.batch BEFORE the serve hook runs. With o.batch=1 the engine came up with ONE slot while the
    // serve hook (slot_n = BLOOD_M170_TENSOR_BATCH > BLOOD_M164_BATCH) created N sessions + ran
    // tb_loop(N): the sessions beyond slot 0 failed prepare silently (b->err is a string, never
    // flushed to stderr), the hook returned, the hook-local qserve::Engine + ExpertPool were destroyed
    // (weights freed - GPU1 dropped to context-only - while Blood kept listening on the dangling
    // handle), so the chat POST hung. The 094228 log showed exactly this: "1 slot sessions", then
    // "expert pool: comparison unfinished at shutdown (0 of 1152 CPU decode batches)" with no decode.
    // Set o.batch to the same slot_n the hook uses so the engine's slot count matches the sessions.
    o.batch = b->tb_n > 1 ? b->tb_n : b->batch_n;
    o.gpu = info.token;
    o.expert_cache = c.expert_cache;
    o.expert_profile = prof;
    o.gpus = basalt::model::GpuCards{};
    o.gpus.mode = bp::GpuMode::One;
    basalt::model::GpuCards::Card gc;
    gc.device = 0;
    gc.info = info;
    gc.index = card.index;
    gc.label = "GPU " + std::to_string(card.index) + " (" + card.name + ")";
    gc.free = card.free_b;
    o.gpus.cards.push_back(gc);
    if (b->flash_next_profile) {
        if (key!="qwen4exp-48x512" || !flash_ranking.open_profile(prof) ||
            !flash::bind_options(o) || !flash_ram.enter()) {
            bb88_set_err(b,"FlashNext bounded options/ranking/reserve refused");
            bb88_set_state(b,BB88_STATE_FAILED);return;
        }
    }
    std::vector<bp::GpuCard> chosen_cards;
    chosen_cards.push_back(info);

    // The engine's DynLib loader looks for cublas64_13/cublasLt64_13 beside the exe or on PATH; the
    // bridge's daily use must not depend on the shell it was launched from. Append the CUDA toolkit's
    // bin\x64 under explicit CUDA_PATH to the process PATH.
    {
        char path_buf[4096] = {0};
        const DWORD got = GetEnvironmentVariableA("PATH", path_buf, (DWORD) sizeof path_buf);
        std::string cuda_bin;
        char cuda_path[1024] = {0};
        if (GetEnvironmentVariableA("CUDA_PATH", cuda_path, (DWORD) sizeof cuda_path) > 0 && cuda_path[0] != 0) {
            cuda_bin = std::string(cuda_path) + "\\bin\\x64";
        } else {
            cuda_bin.clear(); // no private or implicit fallback; rely on CUDA_PATH or existing PATH
        }
        if (got > 0 && strstr(path_buf, cuda_bin.c_str()) == nullptr) {
            const std::string new_path = std::string(path_buf) + ";" + cuda_bin;
            SetEnvironmentVariableA("PATH", new_path.c_str());
        }
    }

    try {
        // The direct bridge does not run the native CLI parser. Normalize model flags using the
        // same finalization routine as upstream before entering its loader.
        if (const auto code = qwen::finish_flags(o)) {
            bb88_set_err(b, "v0.12 model flag validation failed: " + std::to_string(*code));
            bb88_set_state(b, BB88_STATE_FAILED);
            return;
        }
        if (b->flash_next_profile) {
            size_t free_b=0,total_b=0;
            if (!flash::scope_env() || !flash_pack.same(b->pack) || !flash_ranking.same(prof) ||
                cudaMemGetInfo(&free_b,&total_b)!=cudaSuccess ||
                !flash::live_plan(o,(uint64_t)free_b,(uint64_t)total_b)) {
                bb88_set_err(b,"FlashNext live stock planner refused");
                bb88_set_state(b,BB88_STATE_FAILED);return;
            }
        }
        if (b->flash_next_profile &&
            (!flash::scope_env() || !flash_pack.same(b->pack) || !flash_ranking.same(prof))) {
            bb88_set_err(b,"FlashNext pinned input identity/profile changed");
            bb88_set_state(b,BB88_STATE_FAILED);return;
        }
        const int rc = qwen::run_engine(o, chosen_cards);
        // run_engine returns only after the mailbox loop ended (release) or the load chain failed.
        if (rc != 0 && !b->hook_reached.load()) {
            bb88_set_err(b, "run_engine exited " + std::to_string(rc) + " before the dispatch hook - the load chain "
                             "named the reason (the engine's log)");
            bb88_set_state(b, BB88_STATE_FAILED);
        }
    } catch (const std::exception& e) {
        std::ostringstream m231_os; m231_os << std::this_thread::get_id();
        std::fprintf(stderr, "m231 worker_real run_engine THREW: %s tid=%s\n", e.what(), m231_os.str().c_str());
        bb88_set_err(b, std::string("run_engine threw: ") + e.what());
        bb88_set_state(b, BB88_STATE_FAILED);
    } catch (...) {
        bb88_set_err(b, "run_engine threw an unknown exception");
        bb88_set_state(b, BB88_STATE_FAILED);
    }
}

static void bb88_worker_mock(bb88_bridge* b) {
    // PURE HOST: no generate::dispatch, no hook, no Engine/Session construction, no session reset, no
    // CUDA call of any kind. The mock's whole world: the mailbox, the bounded ring, its own reset
    // counter and the synthetic tokens. The real dispatch/hook/Engine/Session/reset run only in the
    // REAL arm (bb88_open_real), behind the strict card gate.
    b->hook_reached.store(true);
    bb88_set_state(b, BB88_STATE_IDLE);
    while (true) {
        bb88_request req;
        {
            std::unique_lock<std::mutex> g(b->m);
            b->cv.wait(g, [&] { return b->pending_ready || b->quit.load(std::memory_order_acquire); });
            if (b->quit.load(std::memory_order_acquire)) return;
            req = std::move(b->pending);
            b->pending_ready = false;
            b->pending = bb88_request();
            // B27-plan-bind: the request-bound plan rides with req (written at admission by
            // bb88_enqueue_with_plan); the legacy global submission is adopted only when the request
            // carries no bound plan, and the global slot is cleared at every dequeue. The mock has no
            // M120 prefix reuse - m120_qwen4exp stays false - so the plan is consumed or falls back
            // on the same validation the REAL loop runs.
            if (!req.plan_valid && b->plan_pending_valid) {
                req.plan_valid = b->plan_pending_valid;
                req.plan_calls = b->plan_pending_calls;
                req.plan_chunk = b->plan_pending_chunk;
                req.plan_large = b->plan_pending_large;
            }
            b->plan_pending_valid = false;
            b->cancel.store(0);
            b->stats.requests++;
            b->stats.resets++;   // the mock's own reset (the real Session::reset is REAL-only)
            b->stats.prompt_tokens += (int64_t) req.tokens.size();
            bb88_adopt_geni(b, req);   // M173/M158: the inbox + the layout run for real on the mock too
        }
        bb88_set_state(b, BB88_STATE_RUNNING);
        bool cancelled = false;
        int64_t draft_offered = 0, draft_accepted = 0;
        int64_t width_sum = 0;   // M100: the sum of the real window rows (Tw)
        int spec_windows = 0;
        int64_t spec_blood_local = 0;   // B27-SpecReplyOwner: windows whose decision the Blood m330 export made
        int spec_src_last = 0;          // B27-SpecReplyOwner: the last window's decision source (0/1/2)
        int64_t dw_blood_local = 0;     // B27-DraftWidthOwner: adaptive windows whose width pick the Blood Window decision made
        int dw_src_last = 0;            // B27-DraftWidthOwner: the last adaptive window's width-pick source (0/1/2)
        // M101: the prompt-read plan. The mock has no real prefill_chunk (no device read), so the
        // calls counted are the plan's call count - the SAME plan the REAL arm's loop runs (one call
        // for the large read, ceil((n-1)/prefill_chunk) for the fixed split). SYNTHETIC.
        // B27-PrefillOwner: the Blood-submitted plan is consumed here too (the same validation as the
        // REAL loop); the fallback is the native computation (source 2 when a plan was submitted).
        {
            const int64_t mock_n = (int64_t) req.tokens.size();
            int64_t pf_calls = 0, pf_chunk = 0;
            int plan_src = bb88_plan_consume(req, b, mock_n, &pf_calls, &pf_chunk);
            if (plan_src != 1) {
                if (bb88_prefill_plan(mock_n, b->prefill_chunk, b->prefill_large, &pf_calls, &pf_chunk) == BB88_RC_OK) {
                    plan_src = req.plan_valid ? 2 : 0;
                } else {
                    pf_calls = 0;
                    pf_chunk = 0;
                    plan_src = req.plan_valid ? 2 : 0;
                }
            }
            std::lock_guard<std::mutex> g(b->m);
            b->prefill_calls += pf_calls;
            b->prefill_chunk_last = pf_chunk;
            b->prefill_calls_last = pf_calls;
            b->prefill_plan_last_src = plan_src;
            if (plan_src == 1) b->prefill_plan_blood += 1;
        }
        if (b->spec_mode) {
            // M99 mock spec: synthetic drafts + controlled acceptance over the SAME reply arithmetic
            // the REAL arm runs (bb88_spec_window_reply). The mock has no dflash2 and no verifier, so
            // the drafts are the deterministic mock tokens and the acceptance is a controlled pattern
            // (alternate full / half) - this verifies the window/commit/stats contract and the
            // boundaries on CPU, NOT a real draft rate. The first window is one row (the fold shape),
            // then spec windows of T_cap rows.
            const int64_t n = (int64_t) req.tokens.size();
            int32_t prev = req.tokens[(size_t) (n - 1)];
            int64_t p = n - 1;
            int64_t produced = 0;
            bool eos_hit = false;
            int step = 0;
            const int T_cap = (int) std::min<int64_t>((int64_t) (1 + b->spec_width),
                                                      b->max_context - p > 0 ? b->max_context - p : 1);
            // M100: the mock's adaptive policy (built once, persists across the worker's requests). The
            // mock has no session, so max_t = kMaxT; untimed (the picks follow the synthetic chances).
            if (b->adaptive && !b->policy)
                b->policy = std::make_unique<basalt::spec::DraftPolicy>(basalt::spec::DraftPolicy::kMaxT,
                                                                       0.03, false, 0.0, false);
            {   // the first one-row window.
                int32_t g0 = bb88_mock_token(req, step++);
                bb88_ring_push(b, g0);
                produced = 1;
                ++spec_windows;
                width_sum += 1;
                prev = g0; p += 1;
                if (std::find(b->eos_ids.begin(), b->eos_ids.end(), (int64_t) g0) != b->eos_ids.end())
                    eos_hit = true;
            }
            if (b->adaptive && b->policy) {
                // M100 mock adaptive: synthetic per-draft chances (even windows high, odd low) drive
                // DraftPolicy::window's width pick; the acceptance stays the controlled parity pattern.
                // The stats are real arithmetic over synthetic drafts (no dflash2): offered = width_sum -
                // windows exactly, the identity the contract checks. SYNTHETIC, not a real draft rate.
                while (!eos_hit && produced < req.max_new && !cancelled) {
                    if (b->quit.load(std::memory_order_acquire)) { cancelled = true; break; }
                    if (b->cancel.load(std::memory_order_acquire)) { cancelled = true; break; }
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    const int64_t room = b->max_context - p;
                    if (room < 2) break;
                    const int n_draft = (int) std::min<int64_t>((int64_t) std::max(1, b->spec_width), room - 1);
                    int32_t drafts[1 + basalt::kernels::kVerifyMaxT];
                    float conf[1 + basalt::kernels::kVerifyMaxT];
                    const float hi = (spec_windows % 2 == 0) ? 0.85f : 0.40f;   // synthetic chances
                    for (int i = 0; i < n_draft; ++i) {
                        drafts[i] = bb88_mock_token(req, step + 1 + i);
                        conf[i] = hi - 0.05f * (float) i;
                    }
                    const int T_want = b->policy->window(conf, n_draft);
                    // B27-DraftWidthOwner: the width pick's source for this window (0/1/2).
                    const int dw_src = b->policy->window_src_last();
                    dw_blood_local += (dw_src == 1) ? 1 : 0;
                    dw_src_last = dw_src;
                    int n_ver = std::min(std::max(T_want - 1, 0), n_draft);
                    n_ver = std::min(n_ver, (int) room - 1);
                    const int Tw = 1 + n_ver;
                    int32_t window[1 + basalt::kernels::kVerifyMaxT];
                    window[0] = prev;
                    for (int i = 0; i < n_ver; ++i) window[1 + i] = drafts[i];
                    const int a = (spec_windows % 2 == 0) ? n_ver : (n_ver / 2);   // controlled acceptance
                    int32_t outv[1 + basalt::kernels::kVerifyMaxT];
                    for (int i = 0; i < a; ++i) outv[i] = window[1 + i];              // the accepted drafts
                    outv[a] = bb88_mock_token(req, step + 1000 + spec_windows);       // the bonus token
                    for (int i = a + 1; i < Tw; ++i) outv[i] = bb88_mock_token(req, step + 2000 + i);  // corrections
                    int spec_reply_src = 0;
                    const bb88_spec_win rr = bb88_spec_reply_decide(window, outv, Tw, a, produced,
                                                                      req.max_new, b->eos_ids, &spec_reply_src);
                    spec_blood_local += (spec_reply_src == 1) ? 1 : 0;
                    spec_src_last = spec_reply_src;
                    const double round_ms = (double) Tw;   // synthetic (the mock has no device timing)
                    b->policy->observe_window(conf, Tw, rr.accepted, round_ms);
                    draft_offered += (Tw - 1);
                    draft_accepted += rr.accepted;
                    width_sum += Tw;
                    ++spec_windows;
                    for (int i = 0; i < rr.emit; ++i) bb88_ring_push(b, outv[i]);
                    produced += rr.emit;
                    prev = outv[rr.keep - 1];
                    p += rr.keep;
                    if (rr.eos) { eos_hit = true; break; }
                    step += n_ver + 1;
                }
            } else {
                while (!eos_hit && produced < req.max_new && !cancelled) {
                    if (b->quit.load(std::memory_order_acquire)) { cancelled = true; break; }
                    if (b->cancel.load(std::memory_order_acquire)) { cancelled = true; break; }
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    int T = (int) std::min<int64_t>((int64_t) T_cap, b->max_context - p);
                    if (T < 2) break;
                    const int n_draft = T - 1;
                    int32_t drafts[basalt::kernels::kVerifyMaxT];
                    for (int i = 0; i < n_draft; ++i) drafts[i] = bb88_mock_token(req, step + 1 + i);
                    int32_t window[1 + basalt::kernels::kVerifyMaxT];
                    window[0] = prev;
                    for (int i = 0; i < n_draft; ++i) window[1 + i] = drafts[i];
                    const int Tw = 1 + n_draft;
                    // controlled acceptance: even windows accept every draft, odd windows half.
                    const int a = (spec_windows % 2 == 0) ? n_draft : (n_draft / 2);
                    int32_t outv[1 + basalt::kernels::kVerifyMaxT];
                    for (int i = 0; i < a; ++i) outv[i] = window[1 + i];              // the accepted drafts
                    outv[a] = bb88_mock_token(req, step + 1000 + spec_windows);       // the bonus token
                    for (int i = a + 1; i < Tw; ++i) outv[i] = bb88_mock_token(req, step + 2000 + i);  // corrections
                    int spec_reply_src = 0;
                    const bb88_spec_win rr = bb88_spec_reply_decide(window, outv, Tw, a, produced,
                                                                      req.max_new, b->eos_ids, &spec_reply_src);
                    spec_blood_local += (spec_reply_src == 1) ? 1 : 0;
                    spec_src_last = spec_reply_src;
                    draft_offered += (Tw - 1);
                    draft_accepted += rr.accepted;
                    width_sum += Tw;
                    ++spec_windows;
                    for (int i = 0; i < rr.emit; ++i) bb88_ring_push(b, outv[i]);
                    produced += rr.emit;
                    prev = outv[rr.keep - 1];
                    p += rr.keep;
                    if (rr.eos) { eos_hit = true; break; }
                    step += n_draft + 1;
                }
            }
        } else {
            for (int step = 0; step < req.max_new; ++step) {
                if (b->quit.load(std::memory_order_acquire)) { cancelled = true; break; }
                if (b->cancel.load(std::memory_order_acquire)) { cancelled = true; break; }
                bb88_ring_push(b, bb88_mock_token(req, step));
                // the mock paces itself (5 ms a token): the contract's cancel test needs tokens still in
                // flight when it cancels; the real loop's pace is the device's.
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        {
            std::lock_guard<std::mutex> g(b->m);
            b->draft_offered += draft_offered;
            b->draft_accepted += draft_accepted;
            b->spec_windows += spec_windows;
            b->spec_width_sum += width_sum;
            b->spec_reply_blood += spec_blood_local;   // B27-SpecReplyOwner
            b->spec_reply_last_src = spec_src_last;    // B27-SpecReplyOwner
            b->draft_width_blood += dw_blood_local;    // B27-DraftWidthOwner
            b->draft_width_last_src = dw_src_last;     // B27-DraftWidthOwner
        }
        if (cancelled) {
            b->stats.cancelled++;
            bb88_set_state(b, BB88_STATE_CANCELLED);
        } else {
            bb88_set_state(b, BB88_STATE_DONE);
        }
    }
}

// ---------------------------------------------------------------- the C ABI

extern "C" int bb88_abi_info(char* out, int cap) {
    const char* s = "m88 bridge: the persistent native session over upstream basalt v0.12.0 "
                    "09a63c28966a905ba28752d74fd99a7ce970c961 - separate mock/real entries: bb88_open_mock "
                    "is pure host (mailbox + bounded ring + synthetic tokens, no CUDA, no upstream symbol); "
                    "bb88_open_real is the GPU arm (card gate: uuid/PCI, explicit identity required, idle floor, mask "
                    "narrowed and read back before any CUDA call; the M88 dispatch hook hands the loaded "
                    "serve::Context to a resident Engine+Session on the worker thread; real Session::reset "
                    "per request; serial mailbox open/enqueue/poll/cancel/release)";
    if (cap <= 0) return (int) std::strlen(s) + 1;
    std::snprintf(out, (size_t) cap, "%s", s);
    return BB88_RC_OK;
}

// The MOCK entry: pure host, no pack read, no GPU parameter, no CUDA. The worker is bb88_worker_mock
// (mailbox + bounded ring + synthetic tokens + its own reset counter); the hook stays uninstalled and
// generate::dispatch is never called - the mock touches no upstream qwen4exp symbol at all.
extern "C" int bb88_open_mock(int64_t max_context, int64_t max_new_cap, bb88_bridge** out) {
    if (out == nullptr) return BB88_RC_ERR;
    *out = nullptr;
    // M138: the mock takes a slot in the independent mock counter, NOT the REAL arm's g_busy.
    int expect_m = g_mock_open.load();
    while (expect_m < kMockBridgeMax && !g_mock_open.compare_exchange_weak(expect_m, expect_m + 1)) {}
    if (expect_m >= kMockBridgeMax) return BB88_RC_BUSY;
    bb88_bridge* b = new (std::nothrow) bb88_bridge();
    if (b == nullptr) { g_mock_open.fetch_sub(1); return BB88_RC_ERR; }
    b->max_context = max_context > 0 ? max_context : 4096;
    if (b->max_context > kFixtureContextCap) { delete b; g_mock_open.fetch_sub(1); return BB88_RC_LIMIT; }
    b->max_new_cap = max_new_cap > 0 ? max_new_cap : 64;
    if (b->max_new_cap > kMaxNewCapCap) { delete b; g_mock_open.fetch_sub(1); return BB88_RC_LIMIT; }
    b->mode = BB88_MODE_CPU_MOCK;
    b->prefill_chunk = 1024;
    // M99: the opt-in native speculative mode (the explicit external flag). Default off = the
    // one-row synthetic path; exactly "1" = the mock spec path (synthetic drafts + controlled
    // acceptance over the shared reply arithmetic). BLOOD_BB88_SPEC_WIDTH optionally narrows the
    // verify window's draft count (default 5, the Options.spec default).
    b->spec_mode = bb88_env_value("BLOOD_BB88_SPEC_MODE") == "1";
    { const int w = bb88_config_width(); if (w > 0) b->spec_width = w; }
    // M100: the opt-in adaptive verify width (on top of spec_mode). Exactly "1" = the DraftPolicy picks
    // each window's width; unset = the M99 fixed width.
    b->adaptive = bb88_env_value("BLOOD_BB88_ADAPTIVE") == "1";
    // M101: the opt-in large logical prompt read. Exactly "1" = one prefill_chunk for the whole span;
    // unset = the default fixed split.
    b->prefill_large = bb88_env_value("BLOOD_BB88_PREFILL_MODE") == "1";
    // P2 (serial pre-admission test knob): the mock arm's authoritative vocabulary bound is normally
    // the pack's kVocab (248320). BLOOD_M89_MOCK_VOCAB (a positive whole number) replaces it on the
    // MOCK arm only, so ordinary small-vocabulary prompt refusals are reachable on HTTP without a
    // real pack: bb88_enqueue's vocab gate and bb88_admit_probe's vocab witness both read b->vocab.
    // Unset, empty, malformed, 0 or negative = kVocab unchanged. Set before the worker starts.
    {
        const std::string mock_vocab = bb88_env_value("BLOOD_M89_MOCK_VOCAB");
        if (!mock_vocab.empty()) {
            char* mock_vocab_end = nullptr;
            const long long mock_vocab_v = std::strtoll(mock_vocab.c_str(), &mock_vocab_end, 10);
            if (mock_vocab_end != nullptr && *mock_vocab_end == '\0' && mock_vocab_v >= 1) b->vocab = mock_vocab_v;
        }
    }
    // M164: the continuous-batching slot count (BLOOD_M164_BATCH, 1..8). 1 = the serial mailbox
    // verbatim; >1 = N slots over one (mock) Engine, the cb worker interleaving them.
    b->batch_n = bb88_m164_batch_from_env();
    // M170: the tensor-level batched slot count (BLOOD_M170_TENSOR_BATCH, 1..8). >1 wins over
    // batch_n: the mock tb worker runs the same N-slot lifecycle (synthetic batch rounds).
    b->tb_n = bb88_m170_tb_from_env();
    const int mock_slot_n = b->tb_n > 1 ? b->tb_n : b->batch_n;
    if (mock_slot_n > 1) {
        b->slots.reserve((size_t) mock_slot_n);
        for (int s = 0; s < mock_slot_n; ++s) b->slots.push_back(std::make_unique<bb88_bridge::cb_slot>());
    }
    g_bridge = b;
    b->worker_started = true;
    b->tb_blood = bb88_env_value("BLOOD_M174_BLOOD_SCHED") == "1";
    b->worker = std::thread([b] {
        if (b->tb_blood && b->tb_n > 1) bb88_worker_tb_setup(b);
        else if (b->tb_n > 1) bb88_worker_mock_tb(b);
        else if (b->batch_n > 1) bb88_worker_mock_cb(b);
        else bb88_worker_mock(b);
    });
    *out = b;
    return BB88_RC_OK;
}

// The REAL entry: the GPU arm. The pack must exist; the card gate (uuid/PCI identity, explicit identity required,
// idle floor, mask read back) runs on the worker before any CUDA call; the hook is installed only
// here. limits: bb88_limits (gpu_uuid/gpu_pci/gpu_index/idle_min_free_mib/force/spec/prefill_chunk/
// expert_cache/expert_profile/max_context/max_new_cap).
static int bb88_open_real_impl(const char* pack_path, const bb88_limits* lim, bb88_bridge** out, const basalt::bridge::serial_lora::Config* lora) {
    if (out == nullptr) return BB88_RC_ERR;
    *out = nullptr;
    if (pack_path == nullptr || pack_path[0] == 0) return BB88_RC_ERR;
    // explicit environment authorization: the REAL entry never touches a GPU without it. M89: the
    // value must be EXACTLY "1" (strcmp - not a first-character check), and it must come from the
    // EXTERNAL environment: no component of this bridge sets it for itself.
    if (!bb88_pin_valid() || bb88_env_value("CUDA_VISIBLE_DEVICES") != kPinUuidStorage) return BB88_RC_LIMIT;
    if (bb88_env_value("BLOOD_BB88_REAL_AUTH") != "1") {
        return BB88_RC_LIMIT;   // BLOOD_BB88_REAL_AUTH must be exactly "1" in the external environment
    }
    // The pinned card: BOTH gpu_uuid and gpu_pci must be given AND must match the M89 pin exactly
    // (case-insensitive); the worker re-checks against the live NVML enumeration. gpu_index, when
    // given, must be the explicitly configured host index. force is refused outright - The configured device is reserved, strict only.
    if (lim == nullptr || lim->gpu_uuid == nullptr || lim->gpu_uuid[0] == 0 ||
        lim->gpu_pci == nullptr || lim->gpu_pci[0] == 0) {
        return BB88_RC_LIMIT;
    }
    if (bb88_lower(lim->gpu_uuid) != bb88_lower(kPinUuid) || bb88_lower(lim->gpu_pci) != bb88_lower(kPinPci)) {
        return BB88_RC_LIMIT;
    }
    if (lim->gpu_index != kPinIndex) return BB88_RC_LIMIT;
    if (lim->force) return BB88_RC_LIMIT;
    uint64_t pack_bytes = 0;
    if (!basalt::platform::file_size(pack_path, pack_bytes) || pack_bytes == 0) return BB88_RC_ERR;
    // M157: the shared-engine concurrent lane. With BLOOD_M139_SHARED_ENGINE=*** and a
    // keep-alive server for THIS pack identity already cached, this open is a PROXY (it attaches
    // to the server and forwards every op to it) - a proxy does NOT take the serial g_busy gate,
    // so N bridges (1 server + N-1 proxies) can be open at once on ONE Engine (one weight load).
    // Only the first (server) open takes g_busy, exactly as before. Shared OFF = byte-identical.
    const bool m157_shared_on = bb88_env_value("BLOOD_M139_SHARED_ENGINE") == "1";
    const bool flash_requested = std::getenv("BLOOD_FLASHNEXT_REAL_PROFILE") != nullptr;
    const bool ink_requested = std::getenv("BLOOD_INKLING_REAL_PROFILE") != nullptr;
    const bool ds41_requested = std::getenv("BLOOD_DS41_REAL_PROFILE") != nullptr;
    if (lora && (lim->spec != 0 || m157_shared_on || flash_requested || ink_requested || ds41_requested ||
                 bb88_m164_batch_from_env() != 1 || bb88_m170_tb_from_env() != 1 ||
                 bb88_env_value("BLOOD_M174_BLOOD_SCHED") == "1" || bb88_config_width() != 0 ||
                 bb88_env_value("BLOOD_BB88_SPEC_MODE") == "1" || bb88_env_value("BLOOD_BB88_ADAPTIVE") == "1" ||
                 !basalt::bridge::serial_lora::local_gguf(lora->path))) return BB88_RC_LIMIT;
    if (int(flash_requested)+int(ink_requested)+int(ds41_requested)>1) return BB88_RC_LIMIT;
    namespace ink=basalt::inkling_profile;
    if (pack_bytes==ink::pack_bytes&&!ink_requested) return BB88_RC_LIMIT;
    if (ink_requested){
        std::string proof;
        if(flash_requested||!ink::approval(proof)||!ink::external_plan(proof)||pack_bytes!=ink::pack_bytes||
           lim->spec!=0||lim->max_context!=ink::context||lim->max_new_cap!=ink::cap||lim->prefill_chunk!=ink::prefill||
           lim->expert_cache!=ink::slots||lim->idle_min_free_mib!=40960||(lim->expert_profile&&lim->expert_profile[0])||
           m157_shared_on||!ink::scope_env())return BB88_RC_LIMIT;
    }
    if (pack_bytes==basalt::flash_profile::pack_bytes && !flash_requested) return BB88_RC_LIMIT;
    if (flash_requested) {
        namespace flash=basalt::flash_profile;
        std::string external_stock;
        if (!flash::approval(external_stock) || !flash::external_plan(external_stock) ||
            pack_bytes!=flash::pack_bytes || lim->spec!=0 || lim->max_context!=flash::context ||
            lim->max_new_cap!=flash::cap || lim->prefill_chunk!=flash::prefill ||
            lim->expert_cache!=flash::slots || lim->idle_min_free_mib!=92160 ||
            (lim->expert_profile && lim->expert_profile[0]) ||
            m157_shared_on || !flash::scope_env()) return BB88_RC_LIMIT;
    }
    if(pack_bytes==basalt::ds41_profile::pack_bytes && !ds41_requested)return BB88_RC_LIMIT;
    if(ds41_requested) {
        namespace ds=basalt::ds41_profile;
        std::string external_stock;
        if(!ds::scope_env()||!ds::approval(external_stock)||!ds::external_plan(external_stock)||pack_bytes!=ds::pack_bytes||
           lim->spec!=0||lim->max_context!=ds::context||lim->max_new_cap!=ds::cap||
           lim->prefill_chunk!=ds::prefill||lim->expert_cache!=ds::slots||lim->idle_min_free_mib!=92160||
           (lim->expert_profile&&lim->expert_profile[0])||m157_shared_on||!ds::scope_env())return BB88_RC_LIMIT;
    }
    bool m157_will_proxy = false;
    if (m157_shared_on) {
        std::lock_guard<std::mutex> g(g_shared.m);
        m157_will_proxy = g_shared.present && g_shared.key_path == pack_path &&
                          g_shared.key_size == (int64_t)pack_bytes;
    }
    int expected = 0;
    if (!m157_will_proxy) {
        if (!g_busy.compare_exchange_strong(expected, 1)) return BB88_RC_BUSY;
    }

    bb88_bridge* b = new (std::nothrow) bb88_bridge();
    if (b == nullptr) { g_busy = 0; return BB88_RC_ERR; }
    b->pack = pack_path;
    b->flash_next_profile = flash_requested;
    b->inkling_profile = ink_requested;
    b->ds41_real_profile=ds41_requested;
    if(lora){b->lora=*lora;b->lora_enabled=true;}
    b->max_context = (lim && lim->max_context > 0) ? lim->max_context : 4096;
    if (b->max_context > kFixtureContextCap) { delete b; g_busy = 0; return BB88_RC_LIMIT; }
    b->max_new_cap = (lim && lim->max_new_cap > 0) ? lim->max_new_cap : 64;
    if (b->max_new_cap > kMaxNewCapCap) { delete b; g_busy = 0; return BB88_RC_LIMIT; }
    b->mode = BB88_MODE_REAL;
    b->prefill_chunk = (lim && lim->prefill_chunk > 0) ? lim->prefill_chunk : 1024;
    if (b->prefill_chunk > b->max_context) { delete b; g_busy = 0; return BB88_RC_LIMIT; }

    bb88_cfg c;
    // Resolve the real lane before interpreting zero: native M170 has no draft
    // windows, while the legacy serial and Blood scheduler ABI default remains 5.
    b->batch_n = bb88_m164_batch_from_env();
    b->tb_n = bb88_m170_tb_from_env();
    b->tb_blood = bb88_env_value("BLOOD_M174_BLOOD_SCHED") == "1";
    b->tb_text_cap = b->prefill_chunk;
    const int spec_override = bb88_config_width();
    const bool spec_mode = bb88_env_value("BLOOD_BB88_SPEC_MODE") == "1";
    const bool adaptive = bb88_env_value("BLOOD_BB88_ADAPTIVE") == "1";
    const auto spec = lora ? bb88_tb_text::SpecPlan{0, true, true}
        : (b->flash_next_profile||b->inkling_profile||b->ds41_real_profile)
        ? bb88_tb_text::SpecPlan{0,true,b->batch_n==1 && b->tb_n==1 && !b->tb_blood &&
                                      !spec_mode && !adaptive && spec_override==0 && !m157_shared_on}
        : bb88_tb_text::spec_plan(lim ? lim->spec : -1,
        b->tb_n, b->tb_blood,
        spec_mode, adaptive, spec_override,
        m157_shared_on, bb88_env_value("BLOOD_M117_SPEC_GIVEN") == "1");
    if (!spec.valid) { delete b; if (!m157_will_proxy) g_busy = 0; return BB88_RC_LIMIT; }
    c.spec = spec.requested;
    c.spec_given = spec.given;
    b->tb_stock_text = !b->flash_next_profile && !b->inkling_profile && !b->ds41_real_profile && c.spec == 0 && c.spec_given;
    b->tb_trace = b->tb_n > 1 && !b->tb_blood && bb88_env_value("BLOOD_B1_TB_TRACE") == "1";
    // M99: the opt-in native speculative mode (the explicit external flag, exactly "1"). Default
    // off = the one-row greedy decode windows; on = the native dflash2 speculative path. The verify
    // window's draft count is the Options.spec (c.spec); BLOOD_BB88_SPEC_WIDTH can narrow it.
    b->spec_width = c.spec;
    {
        b->spec_mode = spec_mode;
        if (spec_override > 0) b->spec_width = spec_override;
        // M100: the opt-in adaptive verify width (on top of spec_mode). Exactly "1" = the DraftPolicy
        // picks each window's width from the drafts' chances; unset = the M99 fixed width.
        b->adaptive = adaptive;
        // M101: the opt-in large logical prompt read. Exactly "1" = one prefill_chunk for the whole
        // span (the stock solo read's shape); unset = the default fixed split.
        b->prefill_large = bb88_env_value("BLOOD_BB88_PREFILL_MODE") == "1";
    }
    // M164: the continuous-batching slot count (BLOOD_M164_BATCH, 1..8). >1 = N serve::Session
    // slots over the ONE Engine (weights loaded once); the serve hook runs bb88_cb_loop.
    // M170/M164 lane selection was captured above, before resolving the spec contract.
    const int real_slot_n = b->tb_n > 1 ? b->tb_n : b->batch_n;
    if (real_slot_n > 1) {
        b->slots.reserve((size_t) real_slot_n);
        for (int s = 0; s < real_slot_n; ++s) b->slots.push_back(std::make_unique<bb88_bridge::cb_slot>());
    }
    c.expert_cache = (lim && lim->expert_cache > 0) ? lim->expert_cache : 0;
    c.gpu_index = lim->gpu_index;
    c.idle_min_free_mib = (lim && lim->idle_min_free_mib > 0) ? lim->idle_min_free_mib : 22000;
    c.force = lim ? lim->force : 0;
    if (lim && lim->expert_profile && lim->expert_profile[0]) c.expert_profile = lim->expert_profile;
    if (lim && lim->gpu_uuid && lim->gpu_uuid[0]) c.gpu_uuid = lim->gpu_uuid;
    if (lim && lim->gpu_pci && lim->gpu_pci[0]) c.gpu_pci = lim->gpu_pci;
    // M91R: the bracket proof, deep-copied on the calling thread (the worker reads it later).
    // NULL = no proof: the empty-list exemption above the 32 MiB floor fails closed.
    if (lim && lim->proof) { b->proof = *lim->proof; b->has_proof = true; }

    // the composition root first: the load chain's native-embedding phase looks the architecture up in
    // the adapter registry (register_builtin_models is idempotent per process).
    basalt::models::register_builtin_models();
    // the hook: installed only for the REAL arm; the patched dispatch.cpp reads it at dispatch time.
    basalt::models::qwen4exp::bb88_hook::serve_dispatch = &bb88_serve_hook;
    // M139: the opt-in shared-engine lifecycle (BLOOD_M139_SHARED_ENGINE=*** OFF = the
    // behavior above, byte-identical). Attach AFTER the existing gates: the pack identity
    // (path + real file size) is keyed; a mismatch against a cached Engine is refused here.
    if (bb88_env_value("BLOOD_M139_SHARED_ENGINE") == "1") {
        const int arc = bb88_shared_attach_ex(b->pack.c_str(), -1, (uint64_t)(uintptr_t) b, nullptr);
        // M157: a proxy skipped the g_busy gate (it attaches to the keep-alive server), so a failed
        // attach must NOT free g_busy - the server still holds it. Only the server open took it.
        if (arc != BB88_RC_OK) { delete b; if (!m157_will_proxy) g_busy = 0; return arc; }
    }
    g_bridge = b;
    if (b->shared_role == 2) {
        // a proxy bridge: no worker of its own - its ops forward to the keep-alive server
        b->worker_started = false;
    } else {
        b->worker_started = true;
        b->worker = std::thread([b, c] { bb88_worker_real(b, c); });
    }
    *out = b;
    return BB88_RC_OK;
}

extern "C" int bb88_open_real(const char* pack_path,const bb88_limits* lim,bb88_bridge** out){return bb88_open_real_impl(pack_path,lim,out,nullptr);}
extern "C" int bb88_open_real_lora_v1(const char* pack_path,const bb88_limits* lim,const char* name,uint64_t name_n,const char* path,uint64_t path_n,bb88_bridge** out){
    if(!out)return BB88_RC_ERR;*out=nullptr;
    if(!name||!path||name_n==0||name_n>64||path_n==0||path_n>2047)return BB88_RC_LIMIT;
    basalt::bridge::serial_lora::Config cfg;
    if(!basalt::bridge::serial_lora::config({name,(size_t)name_n},{path,(size_t)path_n},cfg))return BB88_RC_LIMIT;
    return bb88_open_real_impl(pack_path,lim,out,&cfg);
}
// B27-plan-bind: the shared final admission of the serial text enqueue. Every check runs under
// b->m; on success the request - tokens, budget and the OPTIONAL bound Blood plan - lands in
// b->pending in the SAME critical section that raises pending_ready, so the plan is bound to this
// request atomically: no global pending slot between a submit and its enqueue, no cross-request
// pickup, no residue after a refused admission (a refusal writes NOTHING). bb88_enqueue passes no
// plan (the native bb88_prefill_plan computation stands); bb88_enqueue_with_plan passes the
// Blood-submitted one. One admission, two entry points - the checks are not rewritten.
static int bb88_enqueue_admit(bb88_bridge* b, const int32_t* tokens, int n, int max_new,
                              bool plan_valid, int64_t plan_calls, int64_t plan_chunk, int plan_large, int lora_choice = -1) {
    if (max_new < 1 || max_new > (int) b->max_new_cap) return BB88_RC_LIMIT;
    if ((int64_t) n + max_new > b->max_context) return BB88_RC_LIMIT;
    std::lock_guard<std::mutex> g(b->m);
    if(b->vision_box.reserved())return BB88_RC_BUSY;
    const int s = b->state.load();
    if (s == BB88_STATE_LOADING || s == BB88_STATE_RUNNING) return BB88_RC_BUSY;
    if (s == BB88_STATE_FAILED) return BB88_RC_ERR;
    // M104: the per-bridge authoritative vocabulary (kVocab 248320 for the mock/Qwen arm; desc.n_vocab for
    // the generic route, set before READY). Read under the lock after the state check, so the worker's
    // pre-READY write to b->vocab is visible (the seq_cst state load orders it).
    for (int i = 0; i < n; ++i) {
        if (tokens[i] < 0 || (int64_t) tokens[i] >= b->vocab) return BB88_RC_LIMIT;
    }
    const bool generic_draft = b->generic_draft != basalt::bridge::generic_draft::Family::None;
    if(b->lora_enabled){uint64_t checked=0;if(!b->lora_registry.select(lora_choice,checked))return BB88_RC_LIMIT;}
    else if(lora_choice!=-1)return BB88_RC_LIMIT;
    if ((generic_draft||b->lora_enabled||b->flash_next_profile||b->inkling_profile||b->ds41_real_profile) && b->ring_count != 0) return BB88_RC_BUSY;  // drain the preceding terminal reply first
    b->pending.tokens.assign(tokens, tokens + n);
    b->pending.max_new = max_new;
    // B27-plan-bind: the plan rides WITH the request into the mailbox - bound at admission, in this
    // critical section. A bare bb88_enqueue binds no plan (the fields are written false/0 so the
    // binding never depends on b->pending's freshness).
    b->pending.plan_valid = plan_valid;
    b->pending.plan_calls = plan_calls;
    b->pending.plan_chunk = plan_chunk;
    b->pending.plan_large = plan_large;
    b->pending.lora_choice=lora_choice;
    if (generic_draft||b->lora_enabled||b->flash_next_profile||b->inkling_profile||b->ds41_real_profile) b->cancel.store(0);
    b->pending_ready = true;
    b->state.store(BB88_STATE_RUNNING);
    b->cv.notify_all();
    return BB88_RC_OK;
}

extern "C" int bb88_enqueue(bb88_bridge* b, const int32_t* tokens, int n, int max_new) {
    if (b == nullptr || tokens == nullptr || n < 1) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;   // M139: a proxy's op runs on the keep-alive server
    return bb88_enqueue_admit(b, tokens, n, max_new, false, 0, 0, 0);
}

// B27-plan-bind: the typed enqueue-with-plan - the Blood owner's plan (the M101 shape it computed)
// is bound to THIS request inside bb88_enqueue's own admission critical section. Additive export
// next to bb88_enqueue: an old frontend never calls it. The plan fields carry the same validation
// as bb88_prefill_plan_submit (calls/chunk >= 0, large in {0,1}); the admission checks (budget,
// context, state, vocab, ring drain) are the shared ones above. A refused admission leaves no
// pending request and no plan anywhere - the caller answers the rc as before.
extern "C" int bb88_enqueue_with_plan(bb88_bridge* b, const int32_t* tokens, int n, int max_new,
                                      int64_t plan_calls, int64_t plan_chunk, int plan_large) {
    if (b == nullptr || tokens == nullptr || n < 1) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;   // M139: a proxy's op runs on the keep-alive server
    if (plan_calls < 0 || plan_chunk < 0 || (plan_large != 0 && plan_large != 1)) return BB88_RC_ERR;
    return bb88_enqueue_admit(b, tokens, n, max_new, true, plan_calls, plan_chunk, plan_large);
}
extern "C" int bb88_enqueue_lora_v1(bb88_bridge* b, const int32_t* tokens, int n, int max_new, int choice) {
    if (!b || !tokens || n < 1) return BB88_RC_ERR;
    if (choice != 0 && choice != 1) return BB88_RC_LIMIT;
    return bb88_enqueue_admit(b, tokens, n, max_new, false, 0, 0, 0, choice);
}

// Bounded synchronous host call. The worker owns copied bytes; the HTTP thread
// never invokes a Session or retains an output pointer beyond this call.
extern "C" int bb88_encode_image_v1(bb88_bridge* b,uint64_t version,const uint8_t* input,uint64_t n,
    uint8_t* out,uint64_t cap,uint64_t* got) {
    using namespace bb88_dynamic_image;
    if(!got)return BB88_RC_ERR;*got=0;
    if(!b||!out||version!=bb88_dynamic_image::version)return BB88_RC_LIMIT;
    struct Call {
        bb88_bridge* b;bool active=false;
        ~Call(){if(active){std::lock_guard<std::mutex> lock(b->m);--b->dynamic_host_calls;b->cv.notify_all();}}
    } call{b};
    try {
        if(!bounded_input(input,n,cap))return BB88_RC_LIMIT;
        {
            auto lock=bb88_tb_host_lock(b);
            auto& box=b->vision_box;
            if(b->mode!=BB88_MODE_REAL||!b->dynamic_image_ready||b->flash_next_profile||b->inkling_profile||b->ds41_real_profile||b->shared_role!=0||b->batch_n!=1||b->tb_blood||b->quit.load()||b->state.load()==BB88_STATE_FAILED)return BB88_RC_ERR;
            if(box.reserved()||b->pending_ready||b->ring_count!=0||b->state.load()==BB88_STATE_RUNNING||b->cb_active.load()!=0)return BB88_RC_BUSY;
            if(b->state.load()!=BB88_STATE_IDLE&&b->state.load()!=BB88_STATE_DONE&&b->state.load()!=BB88_STATE_CANCELLED)return BB88_RC_BUSY;
            if(!idle_slots(b->slots)||!box.submit(input,n,cap))return BB88_RC_BUSY;
            ++b->dynamic_host_calls;call.active=true;
            b->cv.notify_all();
        }
        std::unique_lock<std::mutex> lock(b->m);auto& box=b->vision_box;
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(120);
        auto done=[&]{return box.phase==Phase::Ready||b->quit.load()||b->state.load()==BB88_STATE_FAILED;};
        while(!done()&&std::chrono::steady_clock::now()<deadline)bb88_tb_text::wait_for_progress(b->cv,lock,done);
        const bool ready=done();
        if(!ready||box.phase!=Phase::Ready){
            box.abandon();
            b->cv.notify_all();return BB88_RC_ERR;
        }
        const int rc=box.consume(out,cap,*got,b->quit.load()||b->state.load()==BB88_STATE_FAILED);
        b->cv.notify_all();return rc;
    }catch(...){if(call.active){std::lock_guard<std::mutex> lock(b->m);b->vision_box.abandon();b->cv.notify_all();}return BB88_RC_ERR;}
}

// Async active-peer image profile: one copied request/ticket; host continues
// polling every peer ring. All new admissions remain reserved until consume or
// abandon; a running abandon keeps the reservation until actual cleanup.
extern "C" int bb88_image_submit_v1(bb88_bridge* b,uint64_t version,const uint8_t* input,uint64_t n,
    uint64_t cap,uint64_t* ticket) {
    using namespace bb88_dynamic_image;
    if(!ticket)return BB88_RC_ERR;*ticket=0;
    if(!b||version!=bb88_dynamic_image::version)return BB88_RC_LIMIT;
    try {
        if(!bounded_input(input,n,cap))return BB88_RC_LIMIT;
        auto lock=bb88_tb_host_lock(b);
        const char* flag=std::getenv("BLOOD_Q4_RESPONSES_IMAGE_ACTIVE_PEERS");
        if(!flag||std::strcmp(flag,"1")||b->mode!=BB88_MODE_REAL||!b->dynamic_image_ready||
           b->flash_next_profile||b->inkling_profile||b->ds41_real_profile||b->shared_role!=0||b->batch_n!=1||b->tb_n<=1||b->tb_blood||
           b->quit.load()||b->state.load()!=BB88_STATE_IDLE||b->slots.size()!=(size_t)b->tb_n)return BB88_RC_ERR;
        if(b->vision_box.reserved()||b->vision_async_id||b->pending_ready||b->ring_count!=0)return BB88_RC_BUSY;
        bool vacant=false;int active=0;
        for(const auto& sl:b->slots){if(!sl)return BB88_RC_ERR;
            if(sl->state==1){++active;
                // This bounded first profile has no existing media owner.
                // Tool continuation remains an application-owner constraint.
                if(!sl->req.geni_blob.empty()||!sl->req.geni_recs.empty()||
                   !sl->req.geni_runs.empty()||!sl->req.geni_run_starts.empty())return BB88_RC_BUSY;
            }
            else if(sl->stock_text_read.open||sl->vision_read.open)return BB88_RC_ERR;
            else if(sl->ring_count==0)vacant=true;}
        if(active!=b->cb_active.load())return BB88_RC_ERR;
        if(!vacant)return BB88_RC_BUSY;
        if(b->vision_async_next==UINT64_MAX)return BB88_RC_ERR;
        if(!b->vision_box.submit(input,n,cap))return BB88_RC_BUSY;
        b->vision_async_id=++b->vision_async_next;*ticket=b->vision_async_id;
        proof_event("submit",*ticket,(uint64_t)active,(uint64_t)b->slots.size(),0);
        b->cv.notify_all();return BB88_RC_OK;
    }catch(...){return BB88_RC_ERR;}
}
extern "C" int bb88_image_poll_v1(bb88_bridge* b,uint64_t version,uint64_t ticket,uint8_t* out,uint64_t cap,uint64_t* got) {
    using namespace bb88_dynamic_image;
    if(!got)return BB88_RC_ERR;*got=0;
    if(!b||!out||version!=bb88_dynamic_image::version||!ticket)return BB88_RC_LIMIT;
    auto lock=bb88_tb_host_lock(b);auto& box=b->vision_box;
    if(ticket!=b->vision_async_id||cap!=box.cap)return BB88_RC_LIMIT;
    if(box.phase==Phase::Queued||box.phase==Phase::Running)return BB88_RC_BUSY;
    if(box.phase!=Phase::Ready)return BB88_RC_ERR;
    const int rc=box.consume(out,cap,*got,b->quit.load()||b->state.load()==BB88_STATE_FAILED);
    b->vision_async_id=0;
    proof_event("consume",ticket,(uint64_t)rc,*got,(uint64_t)box.phase);
    b->cv.notify_all();return rc;
}
extern "C" int bb88_image_abandon_v1(bb88_bridge* b,uint64_t version,uint64_t ticket) {
    if(!b||version!=bb88_dynamic_image::version||!ticket)return BB88_RC_LIMIT;
    auto lock=bb88_tb_host_lock(b);
    if(ticket!=b->vision_async_id)return BB88_RC_LIMIT;
    const auto before=b->vision_box.phase;
    b->vision_box.abandon();b->vision_async_id=0;
    bb88_dynamic_image::proof_event("abandon",ticket,(uint64_t)before,(uint64_t)b->vision_box.phase,(uint64_t)b->vision_box.reserved());
    b->cv.notify_all();return BB88_RC_OK;
}

#if defined(_WIN32)
// Compressed bytes never enter the device worker. One CPU child is allowed
// while the bridge reference stays live; after validated preparation recheck
// exclusivity before publishing the private typed video job.
extern "C" int bb88_encode_video_v1(bb88_bridge* b,uint64_t version,const uint8_t* data,uint64_t size,
    uint32_t frames,uint32_t rows,double fps,uint64_t client,int32_t(*connected)(uint64_t),
    uint8_t* out,uint64_t cap,uint64_t* got,double* times,uint64_t times_cap,uint64_t* groups) {
    using namespace bb88_dynamic_image;
    namespace vp=bb88_video_prepare;
    if(!got||!groups)return BB88_RC_ERR;*got=0;*groups=0;
    if(!b||version!=vp::version||!data||!connected||!out||!times||times_cap<8||times_cap>8||
       size>vp::max_input||cap>bb88_video_device::max_blob||cap<20+2048*4)return BB88_RC_LIMIT;
    vp::Request req;req.bytes=(uint32_t)size;req.frames=frames;req.rows=rows;req.fps=fps;
    if(!vp::request_ok(req)||cap<uint64_t(rows)*2048*4+((frames+1)/2)*20)return BB88_RC_LIMIT;
    struct Call {
        bb88_bridge* b;bool active=false,submitted=false;
        ~Call(){if(active){std::lock_guard<std::mutex> lock(b->m);b->video_preparing=false;--b->dynamic_host_calls;b->cv.notify_all();}}
    } call{b};
    const auto disconnected=[&]{return b->quit.load()||connected(client)!=1;};
    // spec_width is read only by the spec_mode decode branch (the greedy default ignores it),
    // and the serial lane's hardcoded spec=5 (m89_chat.blood open_real) makes spec_width==0
    // unreachable there - the image path serves this exact session shape with no spec gate.
    // Keep the real exclusivity (no speculative windows) instead of the inert width check.
    const auto available=[&]{
        return b->mode==BB88_MODE_REAL&&b->dynamic_image_ready&&!b->flash_next_profile&&!b->inkling_profile&&
            b->generic_draft==basalt::bridge::generic_draft::Family::None&&b->shared_role==0&&b->batch_n==1&&b->tb_n==1&&
            !b->tb_blood&&!b->spec_mode&&b->max_context>0&&rows<(uint64_t)b->max_context&&
            !b->quit.load()&&b->state.load()!=BB88_STATE_FAILED;
    };
    const auto idle=[&]{
        return !b->vision_box.reserved()&&!b->pending_ready&&!b->ring_count&&!b->cb_active.load()&&
            (b->state.load()==BB88_STATE_IDLE||b->state.load()==BB88_STATE_DONE||b->state.load()==BB88_STATE_CANCELLED)&&idle_slots(b->slots);
    };
    try{
        if(bb88_env_value("BLOOD_Q4_COMPRESSED_VIDEO")!="1"||disconnected())return BB88_RC_ERR;
        wchar_t exe[32768],codec[32768];
        DWORD n=GetModuleFileNameW(nullptr,exe,32768),m=GetEnvironmentVariableW(L"BLOOD_VIDEO_FFMPEG_ROOT",codec,32768);
        if(!n||n>=32768||!m||m>=32768)return BB88_RC_ERR;
        std::wstring helper(exe,n);const auto slash=helper.find_last_of(L"\\/");
        if(slash==std::wstring::npos)return BB88_RC_ERR;
        helper.resize(slash+1);helper+=L"blood-video-prep.exe";
        {
            auto lock=bb88_tb_host_lock(b);
            if(!available())return BB88_RC_ERR;
            if(!idle()||b->video_preparing)return BB88_RC_BUSY;
            b->video_preparing=true;++b->dynamic_host_calls;call.active=true;
        }
        vp::Prepared prepared;const std::atomic<bool> cancel{false};
        const auto rc=vp::run(helper,std::wstring(codec,m),req,data,prepared,cancel,20000,disconnected);
        if(rc!=vp::Ok||disconnected())return rc==vp::Invalid||rc==vp::Bounds||rc==vp::Decoder?BB88_RC_LIMIT:BB88_RC_ERR;
        {
            auto lock=bb88_tb_host_lock(b);
            if(!available())return BB88_RC_ERR;
            if(!idle()||disconnected()||!b->vision_box.submit_video(req,std::move(prepared),cap))return BB88_RC_BUSY;
            call.submitted=true;b->cv.notify_all();
        }
        std::unique_lock<std::mutex> lock(b->m);auto& box=b->vision_box;
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(120);
        auto ready=[&]{return box.phase==Phase::Ready||b->quit.load()||b->state.load()==BB88_STATE_FAILED;};
        while(!ready()&&!disconnected()&&std::chrono::steady_clock::now()<deadline)
            b->cv.wait_for(lock,std::chrono::milliseconds(20),ready);
        if(disconnected()||box.phase!=Phase::Ready){
            const bool pending=box.phase==Phase::Running;
            box.abandon();call.submitted=false;b->cv.notify_all();
            return pending?BB88_RC_VIDEO_CANCEL_PENDING:BB88_RC_ERR;
        }
        auto tt=std::move(box.times);
        const bool failed=b->quit.load()||b->state.load()==BB88_STATE_FAILED||tt.empty()||tt.size()>times_cap;
        const int code=box.consume(out,cap,*got,failed);
        call.submitted=false;b->cv.notify_all();
        if(code==BB88_RC_OK){std::copy(tt.begin(),tt.end(),times);*groups=tt.size();}
        return code;
    }catch(...){
        bool pending=false;
        if(call.submitted){std::lock_guard<std::mutex> lock(b->m);pending=b->vision_box.phase==Phase::Running;
            b->vision_box.abandon();b->cv.notify_all();}
        return pending?BB88_RC_VIDEO_CANCEL_PENDING:BB88_RC_ERR;
    }
}
#endif

// ---- M158: the GENI embeddings inbox ----
static uint64_t bb88_fnv1a(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

// The strict stock-blob parse + the token-side pairing (the M153 core, with the run positions):
// record magic 0x31455653, rows >= 1, nx*ny == rows, embd consistent, rows*embd*4 overflow-checked
// against the blob, every float finite, the blob consumed exactly, the pad-run count == the record
// count, each run's length == its record's rows (runs pair with records in order).
static int bb88_geni_validate(const int32_t* tokens, int n, int32_t pad_id,
                              const uint8_t* blob, int64_t blob_len, int64_t vocab,
                              std::vector<bb88_geni_rec>& recs, std::vector<int64_t>& runs,
                              std::vector<int64_t>& starts, std::string& err) {
    recs.clear(); runs.clear(); starts.clear(); err.clear();
    if (!tokens || n < 1) { err = "tokens missing or empty"; return 1; }
    if (pad_id < 0 || pad_id >= vocab) { err = "pad id outside the vocab"; return 1; }
    if (!blob || blob_len < 20) { err = "blob missing or shorter than one header"; return 1; }
    for (int i = 0; i < n; ++i) {
        if (tokens[i] < 0 || (int64_t) tokens[i] >= vocab) {
            err = "token id " + std::to_string(tokens[i]) + " outside [0, vocab)";
            return 1;
        }
    }
    int i = 0;
    while (i < n) {
        if (tokens[i] != pad_id) { ++i; continue; }
        int64_t len = 0;
        while (i + len < n && tokens[i + len] == pad_id) ++len;
        starts.push_back(i);
        runs.push_back(len);
        i += (int) len;
    }
    int64_t off = 0;
    int64_t shared_embd = -1;
    while (off < blob_len) {
        if (blob_len - off < 20) {
            err = recs.empty() ? "truncated: a header does not fit" : "trailing bytes after the last record";
            return 1;
        }
        int32_t hdr[5];
        memcpy(hdr, blob + off, 20);
        if (hdr[0] != 0x31455653) { err = "record magic " + std::to_string(hdr[0]) + " != 0x31455653"; return 1; }
        if (hdr[1] < 1) { err = "record rows < 1"; return 1; }
        if (hdr[2] < 1 || hdr[3] < 1) { err = "record grid < 1"; return 1; }
        if ((int64_t) hdr[2] * hdr[3] != hdr[1]) { err = "grid nx*ny != rows"; return 1; }
        if (hdr[4] < 1) { err = "record embd < 1"; return 1; }
        if (shared_embd < 0) shared_embd = hdr[4];
        else if (hdr[4] != shared_embd) { err = "ragged embd across records"; return 1; }
        int64_t floats = (int64_t) hdr[1] * hdr[4];
        if (floats > (blob_len - off - 20) / 4) { err = "overflow: the record's floats do not fit the blob"; return 1; }
        bb88_geni_rec r;
        r.rows = hdr[1]; r.nx = hdr[2]; r.ny = hdr[3]; r.embd = hdr[4]; r.offset = off;
        const float* data = (const float*)(blob + off + 20);
        for (int64_t k = 0; k < floats; ++k) {
            if (!std::isfinite(data[k])) { err = "NaN/inf in the record's floats at row " + std::to_string(k / hdr[4]); return 1; }
        }
        r.fnv = bb88_fnv1a(data, (size_t) floats * 4);
        recs.push_back(r);
        off += 20 + floats * 4;
    }
    if (off != blob_len) { err = "trailing bytes after the last record"; return 1; }
    if ((int64_t) recs.size() != (int64_t) runs.size()) {
        err = "record/run count mismatch: " + std::to_string(recs.size()) + " records vs " + std::to_string(runs.size()) + " pad runs";
        return 1;
    }
    for (size_t k = 0; k < recs.size(); ++k) {
        if (recs[k].rows != runs[k]) {
            err = "run/rows mismatch at image " + std::to_string(k) + ": run " + std::to_string(runs[k]) + " vs rows " + std::to_string(recs[k].rows);
            return 1;
        }
    }
    return 0;
}

// The request's GENI inbox becomes the bridge's current inbox (per request; the serial mailbox
// holds one request). M173: a bare bb88_enqueue is a fresh text-only conversation - the previous
// request's records must not piggyback on that prefill (the stale spans rotated text cells and the
// model hallucinated the previous request's colors). So the bare enqueue CLEARS the injection state
// (the owned blob stays for bb88_embeds_of readback, but the records/runs/starts/pad/seq that feed
// the prefill injection are reset), and the embeds request replaces them wholesale.
static void bb88_adopt_geni(bb88_bridge* b, bb88_request& req) {
    if (req.geni_blob.empty()) {
        // M173: bare enqueue - clear the stale injection state so a text-only request after a vision
        // request reads no leftover image spans. The owned blob stays for readback.
        b->geni_recs.clear();
        b->geni_runs.clear();
        b->geni_run_starts.clear();
        b->geni_pad = -1;
        b->geni_seq = req.geni_seq;
        b->geni_embd = 0;
        return;
    }
    b->geni_blob = std::move(req.geni_blob);
    b->geni_recs = std::move(req.geni_recs);
    b->geni_runs = std::move(req.geni_runs);
    b->geni_run_starts = std::move(req.geni_run_starts);
    b->geni_pad = req.geni_pad;
    b->geni_seq = req.geni_seq;
    b->geni_embd = b->geni_recs.empty() ? 0 : b->geni_recs[0].embd;
}

extern "C" int bb88_enqueue_embeds(bb88_bridge* b, const int32_t* tokens, int n, int32_t pad_id,
                                   const uint8_t* geni_blob, int64_t blob_len, int max_new) {
    if(b && b->lora_enabled)return BB88_RC_LIMIT;
    if (b == nullptr || tokens == nullptr || n < 1 || !geni_blob || blob_len < 20) return BB88_RC_ERR;
    if (max_new < 1 || max_new > (int) b->max_new_cap) return BB88_RC_LIMIT;
    if ((int64_t) n + max_new > b->max_context) return BB88_RC_LIMIT;
    std::vector<bb88_geni_rec> recs;
    std::vector<int64_t> runs, starts;
    std::string verr;
    int vocab_now;
    {
        std::lock_guard<std::mutex> g(b->m);
        if (b->flash_next_profile || b->inkling_profile || b->ds41_real_profile) return BB88_RC_LIMIT;
        vocab_now = (int) b->vocab;
    }
    int vrc = bb88_geni_validate(tokens, n, pad_id, geni_blob, blob_len, vocab_now, recs, runs, starts, verr);
    if (vrc != 0) {
        // fail-closed: the mailbox is untouched (state and pending stay), the reason is named
        std::lock_guard<std::mutex> g(b->m);
        b->err = "bb88_enqueue_embeds: " + verr;
        return BB88_RC_LIMIT;
    }
    std::lock_guard<std::mutex> g(b->m);
    if(b->vision_box.reserved())return BB88_RC_BUSY;
    const int s = b->state.load();
    if (s == BB88_STATE_LOADING || s == BB88_STATE_RUNNING) return BB88_RC_BUSY;
    if (s == BB88_STATE_FAILED) return BB88_RC_ERR;
    if (b->generic_draft != basalt::bridge::generic_draft::Family::None) {
        b->err = "generic draft supports text-only serial requests";
        return BB88_RC_LIMIT;
    }
    b->pending.tokens.assign(tokens, tokens + n);
    b->pending.max_new = max_new;
    b->pending.geni_blob.assign(geni_blob, geni_blob + blob_len);
    b->pending.geni_recs = std::move(recs);
    b->pending.geni_runs = std::move(runs);
    b->pending.geni_run_starts = std::move(starts);
    b->pending.geni_pad = pad_id;
    b->pending.geni_seq = b->geni_seq + 1;
    b->pending_ready = true;
    b->state.store(BB88_STATE_RUNNING);
    b->cv.notify_all();
    return BB88_RC_OK;
}

extern "C" int bb88_embeds_of(bb88_bridge* b, uint8_t* out, int64_t cap, int64_t* got) {
    if (b == nullptr || got == nullptr) return BB88_RC_ERR;
    std::lock_guard<std::mutex> g(b->m);
    if (b->geni_blob.empty()) { *got = 0; return BB88_RC_ERR; }
    int64_t n = cap < (int64_t) b->geni_blob.size() ? cap : (int64_t) b->geni_blob.size();
    if (n > 0 && out) memcpy(out, b->geni_blob.data(), (size_t) n);
    *got = n;
    return BB88_RC_OK;
}

extern "C" int bb88_geni_layout(bb88_bridge* b, int64_t* out, int cap, int* out_n) {
    if (b == nullptr || out_n == nullptr) return BB88_RC_ERR;
    *out_n = 0;
    std::lock_guard<std::mutex> g(b->m);
    int nrec = (int) b->geni_recs.size();
    if (nrec == 0) return BB88_RC_OK;   // an empty inbox: zero records, not an error
    if (cap < nrec * 7) return BB88_RC_LIMIT;
    for (int k = 0; k < nrec; ++k) {
        const bb88_geni_rec& r = b->geni_recs[(size_t) k];
        int64_t* o = out + (size_t) k * 7;
        o[0] = (size_t) k < b->geni_run_starts.size() ? b->geni_run_starts[(size_t) k] : -1;
        o[1] = (size_t) k < b->geni_runs.size() ? b->geni_runs[(size_t) k] : -1;
        o[2] = r.rows;
        o[3] = r.nx;
        o[4] = r.ny;
        o[5] = r.embd;
        o[6] = r.offset;
    }
    *out_n = nrec;
    return BB88_RC_OK;
}


extern "C" int bb88_poll(bb88_bridge* b, int32_t* out, int cap, int* out_n, int* state, char* err, int err_cap) {
    if (b == nullptr || out_n == nullptr || state == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;   // M139: a proxy's op runs on the keep-alive server
    *out_n = 0;
    auto g = bb88_tb_host_lock(b);
    const int take = std::min(cap, b->ring_count);
    for (int i = 0; i < take; ++i) {
        out[i] = b->ring[(b->ring_head + i) % kRingCap];
    }
    b->ring_head = (b->ring_head + take) % kRingCap;
    b->ring_count -= take;
    *out_n = take;
    *state = b->state.load();
    if (err != nullptr && err_cap > 0) {
        const size_t copy = std::min(b->err.size(), (size_t) err_cap - 1);
        std::memcpy(err, b->err.data(), copy);
        err[copy] = 0;
    }
    g.unlock();
    b->cv.notify_all();   // wake the worker when ring room appeared
    return BB88_RC_OK;
}

extern "C" int bb88_cancel(bb88_bridge* b) {
    if (b == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;   // M139: a proxy's op runs on the keep-alive server
    b->cancel.store(1);
    b->cv.notify_all();
    return BB88_RC_OK;
}

// ---------------------------------------------------------------- M164: the continuous-batching (cb) exports.
// Slot-aware ops over the ONE Engine's N sessions. Each slot is an independent session: its own
// request, its own KV/GDN/PLE (the stock o.batch slot contract), its own token ring (poll
// ownership) and its own cancel. bb88_m164_enqueue binds a request DIRECTLY to a slot (the
// caller - the Blood m164cb role - assigns connection k to slot k); the cb loop interleaves every
// busy slot's window per pass. batch_n==1 (BLOOD_M164_BATCH unset) refuses these (BB88_RC_LIMIT):
// the serial mailbox (bb88_enqueue/poll/cancel) is the batch_n==1 path, verbatim.
extern "C" int bb88_m164_batch_n(const bb88_bridge* b) {
    if (b == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    return b->batch_n;
}
extern "C" int bb88_m164_enqueue(bb88_bridge* b, int slot, const int32_t* tokens, int n, int max_new) {
    if(b && b->lora_enabled)return BB88_RC_LIMIT;
    if (b == nullptr || tokens == nullptr || n < 1 || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (b->batch_n <= 1 || b->tb_n > 1) return BB88_RC_LIMIT;   // only the actual legacy CB owner
    if (slot >= b->batch_n) return BB88_RC_ERR;
    if (max_new < 1 || max_new > (int) b->max_new_cap) return BB88_RC_LIMIT;
    if ((int64_t) n + max_new > b->max_context) return BB88_RC_LIMIT;
    std::lock_guard<std::mutex> g(b->m);
    if ((size_t)slot>=b->slots.size() || !b->slots[(size_t)slot]) return BB88_RC_ERR;
    if(b->vision_box.reserved())return BB88_RC_BUSY;
    bb88_bridge::cb_slot& sl = *b->slots[slot];
    if (sl.state == 1) return BB88_RC_BUSY;                       // the slot still runs its request
    if (sl.state == 2 && sl.ring_count > 0) return BB88_RC_BUSY;  // drain the finished ring first
    // (re)bind the slot to its new request (a done/cancelled/idle slot is reset and reused)
    sl.ring_head = 0; sl.ring_count = 0;
    sl.req.tokens.assign(tokens, tokens + n);
    sl.req.max_new = max_new;
    sl.req_id = b->cb_next_id.fetch_add(1);
    sl.cancel.store(0);
    const int64_t nn = (int64_t) n;
    sl.pos = 0; sl.remaining = nn - 1; sl.p = nn - 1; sl.prev = sl.req.tokens[(size_t)(nn - 1)];
    sl.produced = 0; sl.step = 0; sl.gen.clear(); sl.in_prefill = true;
    sl.state = 1;
    b->cb_active.fetch_add(1);
    b->stats.requests++; b->stats.resets++; b->stats.prompt_tokens += nn;
    b->cv.notify_all();
    return BB88_RC_OK;
}
extern "C" int bb88_m164_poll(bb88_bridge* b, int slot, int32_t* out, int cap, int* out_n, int* slot_state) {
    if (b == nullptr || out_n == nullptr || slot_state == nullptr || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (b->batch_n <= 1 || b->tb_n > 1 || slot >= b->batch_n) return BB88_RC_ERR;
    *out_n = 0;
    std::lock_guard<std::mutex> g(b->m);
    if ((size_t)slot>=b->slots.size() || !b->slots[(size_t)slot]) return BB88_RC_ERR;
    bb88_bridge::cb_slot& sl = *b->slots[slot];
    const int take = std::min(cap, sl.ring_count);
    for (int i = 0; i < take; ++i) out[i] = sl.ring[(sl.ring_head + i) % kRingCap];
    sl.ring_head = (sl.ring_head + take) % kRingCap;
    sl.ring_count -= take;
    *out_n = take;
    *slot_state = sl.state;
    b->cv.notify_all();   // wake the worker when ring room appeared
    return BB88_RC_OK;
}
extern "C" int bb88_m164_cancel(bb88_bridge* b, int slot) {
    if (b == nullptr || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (b->batch_n <= 1 || b->tb_n > 1 || slot >= b->batch_n) return BB88_RC_ERR;
    std::lock_guard<std::mutex> g(b->m);
    if ((size_t)slot>=b->slots.size() || !b->slots[(size_t)slot]) return BB88_RC_ERR;
    b->slots[slot]->cancel.store(1);
    b->cv.notify_all();
    return BB88_RC_OK;
}
extern "C" int bb88_m164_state(bb88_bridge* b, int slot) {
    if (b == nullptr || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (b->batch_n <= 1 || b->tb_n > 1 || slot >= b->batch_n) return BB88_RC_ERR;
    std::lock_guard<std::mutex> g(b->m);
    if ((size_t)slot>=b->slots.size() || !b->slots[(size_t)slot]) return BB88_RC_ERR;
    return b->slots[slot]->state;
}

// ---------------------------------------------------------------- M170: the tensor-level batched (tb) exports.
// The same N-slot ABI as M164's cb exports (own request identity, own KV/GDN/PLE via the slot's
// Session, own ring/poll, own cancel, own state), but the REAL arm's decode pass is stock's
// tensor-level batch: bb88_tb_loop runs every pass's decode-ready slots through ONE
// decode_batch(peers, reqs, n) + ONE decode_kept(peers, kept, n) - the mature batch path
// (batch_driver.hpp:68 / session.cpp:301, the same calls batch_round.cpp makes for its groups).
// BLOOD_M170_TENSOR_BATCH=N>1 enables; tb_n wins over M164's batch_n when both are set.
extern "C" int bb88_tb_batch_n(const bb88_bridge* b) {
    if (b == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    return b->tb_n;
}
// B27-M170: the shared tb admission body of bb88_tb_enqueue / bb88_tb_enqueue_with_plan (one check
// set, two entries - the serial lane's bb88_enqueue_admit shape). Binds the slot to its new request
// and resets the slot's per-request state; has_plan stores the Blood plan on the request itself -
// bound at admission, in this critical section, atomically with the tokens (no global pending slot,
// no cross-request pickup, no residue after a refused admission). A bare (re)bind writes the plan
// fields false/0 so the binding never depends on the slot's freshness.
static int bb88_tb_admit(bb88_bridge* b, int slot, const int32_t* tokens, int n, int max_new,
                         bool has_plan, int64_t plan_calls, int64_t plan_chunk, int plan_large) {
    if (b->lora_enabled) return BB88_RC_LIMIT;
    if (b->tb_n <= 1) return BB88_RC_LIMIT;   // tb mode only (BLOOD_M170_TENSOR_BATCH>1)
    if (slot >= b->tb_n) return BB88_RC_ERR;
    if (max_new < 1 || max_new > (int) b->max_new_cap) return BB88_RC_LIMIT;
    if ((int64_t) n + max_new > b->max_context) return BB88_RC_LIMIT;
    auto g = bb88_tb_host_lock(b);
    if (b->state.load() != BB88_STATE_IDLE || b->quit.load(std::memory_order_acquire)) return BB88_RC_ERR;
    if(b->vision_box.reserved())return BB88_RC_BUSY;
    bb88_bridge::cb_slot& sl = *b->slots[slot];
    if (sl.state == 1) return BB88_RC_BUSY;                       // the slot still runs its request
    if (sl.ring_count > 0) return BB88_RC_BUSY;  // drain the finished ring first
    // (re)bind the slot to its new request (a done/cancelled/idle slot is reset and reused)
    sl.ring_head = 0; sl.ring_count = 0;
    sl.req.tokens.assign(tokens, tokens + n);
    sl.req.max_new = max_new;
    sl.req_id = b->cb_next_id.fetch_add(1);
    sl.cancel.store(0);
    const int64_t nn = (int64_t) n;
    sl.pos = 0; sl.remaining = nn - 1; sl.p = nn - 1; sl.prev = sl.req.tokens[(size_t)(nn - 1)];
    sl.produced = 0; sl.step = 0; sl.gen.clear(); sl.in_prefill = true; sl.stock_text_read.open = false; sl.vision_read.open = false;
    // B27-M170: the plan decision restarts with the request; the plan fields ride with it.
    sl.plan_decided = false; sl.plan_src = 0;
    sl.req.plan_valid = has_plan;
    sl.req.plan_calls = plan_calls;
    sl.req.plan_chunk = plan_chunk;
    sl.req.plan_large = plan_large;
    // M205/M176: a bare enqueue is a fresh text-only request on this slot - the slot's previous GENI
    // inbox (if any) is cleared, so the slot's prefill carries no stale image spans.
    sl.req.geni_blob.clear(); sl.req.geni_recs.clear(); sl.req.geni_runs.clear();
    sl.req.geni_run_starts.clear(); sl.req.geni_pad = -1; sl.req.geni_seq = 0;
    sl.geni_gen += 1;
    sl.state = 1;
    b->cb_active.fetch_add(1);
    b->stats.requests++; b->stats.resets++; b->stats.prompt_tokens += nn;
    b->cv.notify_all();
    return BB88_RC_OK;
}

extern "C" int bb88_tb_enqueue(bb88_bridge* b, int slot, const int32_t* tokens, int n, int max_new) {
    if (b == nullptr || tokens == nullptr || n < 1 || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    return bb88_tb_admit(b, slot, tokens, n, max_new, false, 0, 0, 0);
}

// B27-M170: the typed tb enqueue - the Blood owner's prompt-read plan (the M101 shape the serial
// lane's owner computes with the same m89_plan_shape mirror) is bound to THIS slot's request inside
// bb88_tb_enqueue's own admission critical section. Additive export next to bb88_tb_enqueue: an old
// frontend never calls it. The plan fields carry the same sanity as bb88_enqueue_with_plan
// (calls/chunk >= 0, large in {0,1}); the full M101 validation (fixed-split chunk == prefill_chunk,
// large flag == prefill_large, calls == the derived count) happens at the slot's plan decision (the
// REAL tb_loop's first prefill pass / the mock tb worker), with the serial lane's shared
// bb88_plan_consume and the same source-2 native fallback. A refused admission writes nothing.
extern "C" int bb88_tb_enqueue_with_plan(bb88_bridge* b, int slot, const int32_t* tokens, int n, int max_new,
                                         int64_t plan_calls, int64_t plan_chunk, int plan_large) {
    if (b == nullptr || tokens == nullptr || n < 1 || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (plan_calls < 0 || plan_chunk < 0 || (plan_large != 0 && plan_large != 1)) return BB88_RC_ERR;
    return bb88_tb_admit(b, slot, tokens, n, max_new, true, plan_calls, plan_chunk, plan_large);
}
// M205/M176: the per-slot GENI tb enqueue - binds the slot to its prompt AND the slot's OWN GENI
// inbox (sl.req.geni_*), with the slot's generation (geni_gen) + the request id (req_id) keeping it
// from crossing sessions. The slot's prefill injects the slot's OWN records as PrefillImageSpans -
// never a shared global inbox. A bare enqueue, a cancel and the bridge's release clear the inbox.
extern "C" int bb88_tb_enqueue_embeds(bb88_bridge* b, int slot, const int32_t* tokens, int n, int32_t pad_id,
                                      const uint8_t* geni_blob, int64_t blob_len, int max_new) {
    if(b && b->lora_enabled)return BB88_RC_LIMIT;
    if (b == nullptr || tokens == nullptr || n < 1 || slot < 0 || !geni_blob || blob_len < 20) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (b->tb_n <= 1) return BB88_RC_LIMIT;   // tb mode only (BLOOD_M170_TENSOR_BATCH>1)
    if (slot >= b->tb_n) return BB88_RC_ERR;
    if (max_new < 1 || max_new > (int) b->max_new_cap) return BB88_RC_LIMIT;
    if ((int64_t) n + max_new > b->max_context) return BB88_RC_LIMIT;
    int vocab_now;
    {
        auto g = bb88_tb_host_lock(b);
        vocab_now = (int) b->vocab;
    }
    std::vector<bb88_geni_rec> recs;
    std::vector<int64_t> runs, starts;
    std::string verr;
    int vrc = bb88_geni_validate(tokens, n, pad_id, geni_blob, blob_len, vocab_now, recs, runs, starts, verr);
    if (vrc != 0) {
        // fail-closed: the slot is untouched (state/ring/inbox stay), the reason is named.
        auto g = bb88_tb_host_lock(b);
        b->err = "bb88_tb_enqueue_embeds slot " + std::to_string(slot) + ": " + verr;
        return BB88_RC_LIMIT;
    }
    auto g = bb88_tb_host_lock(b);
    if (b->state.load() != BB88_STATE_IDLE || b->quit.load(std::memory_order_acquire)) return BB88_RC_ERR;
    if(b->vision_box.reserved())return BB88_RC_BUSY;
    bb88_bridge::cb_slot& sl = *b->slots[slot];
    if (sl.state == 1) return BB88_RC_BUSY;
    if (sl.ring_count > 0) return BB88_RC_BUSY;
    sl.ring_head = 0; sl.ring_count = 0;
    sl.req.tokens.assign(tokens, tokens + n);
    sl.req.max_new = max_new;
    sl.req_id = b->cb_next_id.fetch_add(1);
    sl.cancel.store(0);
    const int64_t nn = (int64_t) n;
    sl.pos = 0; sl.remaining = nn - 1; sl.p = nn - 1; sl.prev = sl.req.tokens[(size_t)(nn - 1)];
    sl.produced = 0; sl.step = 0; sl.gen.clear(); sl.in_prefill = true; sl.stock_text_read.open = false; sl.vision_read.open = false;
    // B27-M170: a vision (re)bind carries NO Blood plan - the slot's previous plan never survives
    // into the new request; the vision slot's prefill stays on the native computation.
    sl.plan_decided = false; sl.plan_src = 0;
    sl.req.plan_valid = false; sl.req.plan_calls = 0; sl.req.plan_chunk = 0; sl.req.plan_large = 0;
    // M205/M176: the slot's OWN GENI inbox - the validated records/runs/starts, the pad id, the
    // slot's generation (geni_gen advances; the inbox is only valid for THIS request).
    sl.req.geni_blob.assign(geni_blob, geni_blob + blob_len);
    sl.req.geni_recs = std::move(recs);
    sl.req.geni_runs = std::move(runs);
    sl.req.geni_run_starts = std::move(starts);
    sl.req.geni_pad = pad_id;
    sl.geni_gen += 1;
    sl.req.geni_seq = sl.geni_gen;
    sl.state = 1;
    b->cb_active.fetch_add(1);
    b->stats.requests++; b->stats.resets++; b->stats.prompt_tokens += nn;
    b->cv.notify_all();
    return BB88_RC_OK;
}
// M205/M176: the per-slot GENI readback. The slot's injection layout: per record 7 int64
// {run_start, run_len, rows, nx, ny, embd, offset} from the SLOT's inbox. An empty inbox = zero
// records (not an error). The slot's owned blob, byte-exact, partial with an exact *got; an empty
// inbox = rc ERR, got 0.
extern "C" int bb88_tb_geni_layout(bb88_bridge* b, int slot, int64_t* out, int cap, int* out_n) {
    if (b == nullptr || out_n == nullptr || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (b->tb_n <= 1 || slot >= b->tb_n) return BB88_RC_ERR;
    *out_n = 0;
    auto g = bb88_tb_host_lock(b);
    const bb88_bridge::cb_slot& sl = *b->slots[slot];
    int nrec = (int) sl.req.geni_recs.size();
    if (nrec == 0) return BB88_RC_OK;
    if (cap < nrec * 7) return BB88_RC_LIMIT;
    for (int k = 0; k < nrec; ++k) {
        const bb88_geni_rec& r = sl.req.geni_recs[(size_t) k];
        int64_t* o = out + (size_t) k * 7;
        o[0] = (size_t) k < sl.req.geni_run_starts.size() ? sl.req.geni_run_starts[(size_t) k] : -1;
        o[1] = (size_t) k < sl.req.geni_runs.size() ? sl.req.geni_runs[(size_t) k] : -1;
        o[2] = r.rows;
        o[3] = r.nx;
        o[4] = r.ny;
        o[5] = r.embd;
        o[6] = r.offset;
    }
    *out_n = nrec;
    return BB88_RC_OK;
}
extern "C" int bb88_tb_embeds_of(bb88_bridge* b, int slot, uint8_t* out, int64_t cap, int64_t* got) {
    if (b == nullptr || got == nullptr || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (b->tb_n <= 1 || slot >= b->tb_n) return BB88_RC_ERR;
    auto g = bb88_tb_host_lock(b);
    const bb88_bridge::cb_slot& sl = *b->slots[slot];
    if (sl.req.geni_blob.empty()) { *got = 0; return BB88_RC_ERR; }
    int64_t n = cap < (int64_t) sl.req.geni_blob.size() ? cap : (int64_t) sl.req.geni_blob.size();
    if (n > 0 && out) memcpy(out, sl.req.geni_blob.data(), (size_t) n);
    *got = n;
    return BB88_RC_OK;
}
extern "C" int bb88_tb_poll(bb88_bridge* b, int slot, int32_t* out, int cap, int* out_n, int* slot_state) {
    if (b == nullptr || out_n == nullptr || slot_state == nullptr || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (b->tb_n <= 1 || slot >= b->tb_n) return BB88_RC_ERR;
    *out_n = 0;
    auto g = bb88_tb_host_lock(b);
    bb88_bridge::cb_slot& sl = *b->slots[slot];
    const int take = std::min(cap, sl.ring_count);
    for (int i = 0; i < take; ++i) out[i] = sl.ring[(sl.ring_head + i) % kRingCap];
    sl.ring_head = (sl.ring_head + take) % kRingCap;
    sl.ring_count -= take;
    *out_n = take;
    *slot_state = sl.state;
    b->cv.notify_all();   // wake the worker when ring room appeared
    return BB88_RC_OK;
}
extern "C" int bb88_tb_cancel(bb88_bridge* b, int slot) {
    if (b == nullptr || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (b->tb_n <= 1 || slot >= b->tb_n) return BB88_RC_ERR;
    auto g = bb88_tb_host_lock(b);
    bb88_bridge::cb_slot& sl = *b->slots[slot];
    sl.cancel.store(1);
    // M205/M176: a cancelled slot's GENI inbox is cleared - the reuse starts fresh.
    sl.req.geni_blob.clear(); sl.req.geni_recs.clear(); sl.req.geni_runs.clear();
    sl.req.geni_run_starts.clear(); sl.req.geni_pad = -1; sl.req.geni_seq = 0;
    b->cv.notify_all();
    return BB88_RC_OK;
}
extern "C" int bb88_tb_state(bb88_bridge* b, int slot) {
    if (b == nullptr || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (b->tb_n <= 1 || slot >= b->tb_n) return BB88_RC_ERR;
    auto g = bb88_tb_host_lock(b);
    return b->slots[slot]->state;
}

// M172: the tensor-batch instrumentation - out[0]=tb_passes (decode_batch calls issued / synthetic
// rounds), out[1]=tb_width_sum (total rows across them), out[2]=tb_width_max (the widest single
// pass). The ACTUAL batch pass width evidence: with N busy slots a real pass carries width >= 2.
extern "C" int bb88_tb_stats(bb88_bridge* b, uint64_t* out) {
    if (b == nullptr || out == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    auto g = bb88_tb_host_lock(b);
    out[0] = b->tb_passes; out[1] = b->tb_width_sum; out[2] = b->tb_width_max;
    return BB88_RC_OK;
}

// M323: the per-call-site m248 admission diagnostics (DLL-wide statics, no bridge handle needed).
// out[0..7] = {floor_calls, preempt_calls, shortfall_calls, skip_not_segmented, skip_kv_floor0,
// skip_no_room_pressure, call_count, last_status}. A real run's m248=0 is explained precisely: the
// skip_* count the stock guard that short-circuited the site before any Blood call (unexercised
// workload), floor/preempt/shortfall count the Blood dispatches that ran, call_count is the M297
// success-only total, last_status the typed dispatch status.
extern "C" int bb88_m248_diag(uint64_t* out) {
    if (out == nullptr) return BB88_RC_ERR;
    auto d = basalt::core::m248::m248_diag();
    // M323: the full report astra-m248-final §2 distinction (27 fields).
    out[0] = d.kv_fit_side_entries; out[1] = d.preempt_room_entries; out[2] = d.kv_fits_after_entries;   // scheduler entries (the 3 sites)
    out[3] = d.wrapper_floor; out[4] = d.wrapper_preempt; out[5] = d.wrapper_shortfall; out[6] = d.enabled_true;   // wrapper reached + enabled
    out[7] = d.mode0_dispatch; out[8] = d.mode1_dispatch; out[9] = d.mode2_dispatch;   // mode dispatch attempts
    out[10] = d.st_ok; out[11] = d.st_dllfail; out[12] = d.st_blooderr; out[13] = d.st_truncated;   // typed status breakdown (dispatch thread)
    out[14] = d.st_exc; out[15] = d.st_unsupported; out[16] = d.st_trap; out[17] = d.st_threadfail;
    out[18] = d.floor_calls; out[19] = d.preempt_calls; out[20] = d.shortfall_calls;   // success-only counts
    out[21] = d.skip_not_segmented; out[22] = d.skip_kv_floor0; out[23] = d.skip_no_room_pressure; out[24] = d.skip_no_entry;   // skip reasons
    out[25] = basalt::core::m248::call_count();   // the M297 success-only total (cross-ref stats[14])
    out[26] = (uint64_t) basalt::core::m248::last_status();   // the query-thread last_status (initial Ok - the worker status is out[10..17])
    // M325 (Astra P0): the round_begin phased host scheduling call counter - proves Blood's round scheduling
    // actually ran on the real lane (out[27] = the success-only dispatch count, out[28] = the query-thread last status).
    out[27] = basalt::core::astra_round::call_count();
    out[28] = (uint64_t) basalt::core::astra_round::last_status();
    return BB88_RC_OK;
}

// ---- M174: the BLOOD-scheduler primitives. The host-side per-slot state machine (admission,
// batch formation, per-slot states/ownership/finish/cancel, width counters, rings) lives in Blood
// (m174cb.blood); C++ keeps only the unavoidable Engine/ModelSession CUDA/ABI primitives. ----

// One tensor-level batch pass across the n windows Blood formed. flat = Blood's concatenated
// window tokens; window i: slots[i] = the slot, tokens = flat+offs[i] with lens[i] rows at pos[i],
// seeds[i] = the slot's prompt[0] (the mock formula's input). A lens==1 window is a decode row
// (greedy: next_token = &out[i]); a lens>1 window is a stock reading window (headless: no pick).
// REAL: ONE decode_batch + ONE decode_kept across the sessions' rows (stock's mature batch path).
// MOCK: the decode windows draw via the same formula as the C++ mock tb, per-slot step counted.
// Returns the pass width (n) or an RC.
extern "C" int bb88_tb_exec(bb88_bridge* b, const int* slots, const int32_t* flat, const int* offs,
                            const int* lens, const int64_t* pos, const int64_t* seeds, const int* phases,
                            int32_t* out, int n) {
    if (b == nullptr || slots == nullptr || flat == nullptr || offs == nullptr || lens == nullptr ||
        pos == nullptr || seeds == nullptr || phases == nullptr || out == nullptr || n < 1 || n > 64) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if(b->mode==BB88_MODE_REAL && !b->tb_blood)return BB88_RC_LIMIT; // M174 only, never the native worker
    if (b->tb_n <= 1) return BB88_RC_LIMIT;
    for (int i = 0; i < n; ++i) if (slots[i] < 0 || slots[i] >= b->tb_n || lens[i] < 1 ||
                                    (phases[i] != 0 && phases[i] != 1)) return BB88_RC_ERR;
    // M177: the phase is EXPLICIT per window (phases[i]: 0 = a decode row, greedy next_token =
    // &out[i]; 1 = a stock reading window, headless next_token = null). It is NOT inferred from
    // lens - a prompt read whose last chunk is exactly ONE token (remaining==1, or chunk==1) is a
    // reading window (phase 1), not a decode row, even though its lens is 1. Blood knows the phase
    // (it formed the window) and says so.
    if (b->mode == BB88_MODE_CPU_MOCK) {
        for (int i = 0; i < n; ++i) {
            if (phases[i] == 0) {   // a decode row draws; a reading window is headless (no pick)
                out[i] = (int32_t)((1000 + seeds[i] * 131 + (int64_t) b->tb_mock_step[slots[i]] * 17) % 240000);
                b->tb_mock_step[slots[i]] += 1;
            }
        }
        return n;
    }
    // REAL: stock's tensor-level batch across the windows.
    if (b->tb_own_sessions.empty()) return BB88_RC_ERR;
    std::vector<basalt::model::ModelSession*> ss;
    std::vector<basalt::model::DecodeRequest> rq;
    ss.reserve((size_t) n); rq.reserve((size_t) n);
    for (int i = 0; i < n; ++i) {
        qserve::Session* session = b->tb_own_sessions[(size_t) slots[i]].get();
        ss.push_back(session);
        basalt::model::DecodeRequest d;
        d.tokens = flat + offs[i];
        d.n_tokens = lens[i];
        d.pos = pos[i];
        d.row_tokens = nullptr;
        d.next_token = (phases[i] == 0) ? &out[i] : nullptr;   // decode row -> greedy out; reading -> headless
        d.sampling = nullptr;
        rq.push_back(d);
    }
    const auto r = ss[0]->decode_batch(ss.data(), rq.data(), n);
    if (!r.ok()) { bb88_set_err(b, "tb_exec decode_batch: " + r.message); return BB88_RC_ERR; }
    std::vector<int> kept((size_t) n, 1);
    const auto kr = ss[0]->decode_kept(ss.data(), kept.data(), n);
    if (!kr.ok()) { bb88_set_err(b, "tb_exec decode_kept: " + kr.message); return BB88_RC_ERR; }
    return n;
}

// Blood binds a slot to a new request: the mock per-slot step resets; REAL resets the session's
// draft state (the serial mailbox's per-request session.reset() hook - session.cpp:56), so a
// reused slot starts its adaptation clean. The prompt read itself rebuilds the slot's KV/GDN from
// position 0 (stock's reading windows), so no explicit KV clear is needed.
extern "C" int bb88_tb_begin(bb88_bridge* b, int slot) {
    if (b == nullptr || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if(b->mode==BB88_MODE_REAL && !b->tb_blood)return BB88_RC_LIMIT; // M174 only, never the native worker
    if (b->tb_n <= 1 || slot >= b->tb_n) return BB88_RC_ERR;
    b->tb_mock_step[slot] = 0;
    if (b->mode == BB88_MODE_REAL && !b->tb_own_sessions.empty()) b->tb_own_sessions[(size_t) slot]->reset();
    return BB88_RC_OK;
}

// The slot's prompt read is exhausted: end_prompt (the stock transition from reading to decode).
extern "C" int bb88_tb_end_prompt(bb88_bridge* b, int slot) {
    if (b == nullptr || slot < 0) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if(b->mode==BB88_MODE_REAL && !b->tb_blood)return BB88_RC_LIMIT; // M174 only, never the native worker
    if (b->tb_n <= 1 || slot >= b->tb_n) return BB88_RC_ERR;
    if (b->mode == BB88_MODE_REAL && !b->tb_own_sessions.empty()) b->tb_own_sessions[(size_t) slot]->end_prompt();
    return BB88_RC_OK;
}

// The old 6-counter ABI: writes EXACTLY the 48 bytes of bb88_stats (6 int64). The M99 draft counters
// are separate members (b->draft_offered/accepted/spec_windows), reached only through the
// length-checked bb88_spec_stats_of below - so an old frontend's 48-byte buffer is never overrun.
static_assert(sizeof(bb88_stats) == 48, "stable six-counter ABI");
static_assert(sizeof(bb88_spec_stats) == 32, "four-counter spec ABI");
static_assert(sizeof(bb88_prefill_stats) == 16, "two-counter prefill ABI");
extern "C" int bb88_stats_of(bb88_bridge* b, bb88_stats* out) {
    if (b == nullptr || out == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;   // M139: a proxy's op runs on the keep-alive server
    std::lock_guard<std::mutex> g(b->m);
    *out = b->stats;   // 6 x int64 = 48 bytes, verbatim
    return BB88_RC_OK;
}

// P2 (serial admission snapshot): the read-only admission witnesses, sampled in ONE lock - the
// same values bb88_enqueue decides against, read without side effects (no drain, no state change,
// no cancel). state = the atomic bridge state (0-5), ring_count = the undrained token ring depth,
// vocab = the per-bridge authoritative vocabulary bound (the value bb88_enqueue validates prompt
// ids against), pending_ready = the mailbox's pending request, cancel = the cooperative cancel
// flag. Additive export next to the 48-byte stats ABI (untouched): an old frontend never calls
// it; the serial lane's Blood owner reads it through the m89 shim, and bb88_enqueue stays the
// authoritative final gate (it re-checks under its own lock).
extern "C" int bb88_admit_probe(bb88_bridge* b, int* out_state, int* out_ring_count,
                                int64_t* out_vocab, int* out_pending_ready, int* out_cancel) {
    if (b == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;   // M139: a proxy's op runs on the keep-alive server
    std::lock_guard<std::mutex> g(b->m);
    if (out_state)         *out_state = b->state.load();
    if (out_ring_count)    *out_ring_count = b->ring_count;
    if (out_vocab)         *out_vocab = b->vocab;
    if (out_pending_ready) *out_pending_ready = b->pending_ready ? 1 : 0;
    if (out_cancel)        *out_cancel = b->cancel.load();
    return BB88_RC_OK;
}

// M99/M100: the speculative draft counters, length-checked. cap = the caller's out buffer's int64 slots.
// cap < BB88_SPEC_STATS_FIELDS (4): BB88_RC_LIMIT, writes NOTHING (a short/old buffer is never overrun).
// cap >= 4: writes the 4 fields (32 bytes). Cumulative over the bridge's lifetime; 0 when the mode is off.
extern "C" int bb88_spec_stats_of(bb88_bridge* b, bb88_spec_stats* out, int cap) {
    if (b == nullptr || out == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;   // M139: a proxy's op runs on the keep-alive server
    if (cap < BB88_SPEC_STATS_FIELDS) return BB88_RC_LIMIT;
    std::lock_guard<std::mutex> g(b->m);
    out->draft_offered = b->draft_offered;
    out->draft_accepted = b->draft_accepted;
    out->spec_windows = b->spec_windows;
    out->spec_width_sum = b->spec_width_sum;
    return BB88_RC_OK;
}

// M101: the prompt-read plan's counters, length-checked. cap = the caller's out buffer's int64 slots.
// cap < BB88_PREFILL_STATS_FIELDS (2): BB88_RC_LIMIT, writes NOTHING. cap >= 2: writes the 2 fields
// (16 bytes). prefill_calls is cumulative over the bridge's lifetime; prefill_chunk is the last
// request's plan chunk size (the whole span for the large read, prefill_chunk otherwise).
extern "C" int bb88_prefill_stats_of(bb88_bridge* b, bb88_prefill_stats* out, int cap) {
    if (b == nullptr || out == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;   // M139: a proxy's op runs on the keep-alive server
    if (cap < BB88_PREFILL_STATS_FIELDS) return BB88_RC_LIMIT;
    std::lock_guard<std::mutex> g(b->m);
    out->prefill_calls = b->prefill_calls;
    out->prefill_chunk = b->prefill_chunk_last;
    return BB88_RC_OK;
}

// B27-PrefillOwner: the prompt-read plan's consumption witness, length-checked. cap = the caller's
// out buffer's int64 slots; cap < 6: BB88_RC_LIMIT, writes NOTHING. cap >= 6: writes 6 fields -
// [version=1, calls_last, chunk_last, last_source, blood_consumed, prefill_large]. calls_last /
// chunk_last describe the LAST request's consumed plan; last_source: 0 = the native plan (the
// default), 1 = a Blood-submitted plan the mailbox loop consumed, 2 = the native fallback (a
// submitted plan that did not validate, or an M120 prefix reuse whose committed length is
// native-only knowledge); blood_consumed is cumulative over the bridge's lifetime; prefill_large
// mirrors the bridge's own config (the BLOOD_BB88_PREFILL_MODE the open resolved). Additive next
// to the 16-byte prefill stats ABI (untouched).
extern "C" int bb88_prefill_plan_of(bb88_bridge* b, int64_t* out, int cap) {
    if (b == nullptr || out == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (cap < 6) return BB88_RC_LIMIT;
    std::lock_guard<std::mutex> g(b->m);
    out[0] = 1;
    out[1] = b->prefill_calls_last;
    out[2] = b->prefill_chunk_last;
    out[3] = b->prefill_plan_last_src;
    out[4] = b->prefill_plan_blood;
    out[5] = b->prefill_large;
    return BB88_RC_OK;
}

// B27-SpecReplyOwner: the spec-reply decision witness, length-checked like bb88_prefill_plan_of.
// out layout (3 int64): [version, last_src, blood_windows]. version 1 is this layout; last_src =
// the last request's last window's source (0 native default, 1 Blood consumed, 2 native fallback),
// blood_windows = the cumulative count of windows decided by the Blood m330 export. cap < 3:
// BB88_RC_LIMIT, writes NOTHING (an old/short buffer is never overrun).
extern "C" int bb88_spec_reply_of(bb88_bridge* b, int64_t* out, int cap) {
    if (b == nullptr || out == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (cap < 3) return BB88_RC_LIMIT;
    std::lock_guard<std::mutex> g(b->m);
    out[0] = 1;
    out[1] = b->spec_reply_last_src;
    out[2] = b->spec_reply_blood;
    return BB88_RC_OK;
}

// B27-DraftWidthOwner: the adaptive verify width's window-pick witness, length-checked like
// bb88_spec_reply_of. out layout (3 int64): [version, last_src, blood_windows]. version 1 is this
// layout; last_src = the last adaptive window's width-pick source (0 native default, 1 the Blood
// m193 sol_common_spec_v1 Window decision consumed, 2 the native fallback: opt-in on but the Blood
// decision unavailable or not exactly the native pick), blood_windows = the cumulative count of
// adaptive windows whose width pick the Blood Window export made. cap < 3: BB88_RC_LIMIT, writes
// NOTHING (an old/short buffer is never overrun).
extern "C" int bb88_draft_width_of(bb88_bridge* b, int64_t* out, int cap) {
    if (b == nullptr || out == nullptr) return BB88_RC_ERR;
    if (b->shared_proxy_to != nullptr) b = b->shared_proxy_to;
    if (cap < 3) return BB88_RC_LIMIT;
    std::lock_guard<std::mutex> g(b->m);
    out[0] = 1;
    out[1] = b->draft_width_last_src;
    out[2] = b->draft_width_blood;
    return BB88_RC_OK;
}

extern "C" int bb88_release(bb88_bridge* b) {
    if (b == nullptr) return BB88_RC_ERR;
    // M139 shared-engine roles first.
    if (b->shared_role == 1) {
        // the keep-alive server: detach; the worker (and on the REAL arm the Engine with its
        // weights) stays ALIVE across this release - the no-reload point. Not joined, not deleted;
        // bb88_shared_teardown frees it. The serial gate frees so the next REAL open can attach
        // (hit) and proxy to this keep-alive server.
        bb88_shared_detach(nullptr);
        if (g_bridge == b) g_bridge = nullptr;
        if (g_busy.load() == 1) g_busy = 0;
        return BB88_RC_OK;
    }
    if (b->shared_role == 2) {
        // a proxy bridge: detach; it dies here. A REAL proxy has no worker (open_real skips it);
        // a MOCK proxy was opened with one - join it before the delete so no thread dangles.
        bb88_shared_detach(nullptr);
        if (g_bridge == b) g_bridge = nullptr;
        if (b->worker_started) {
            b->quit.store(1);
            b->cv.notify_all();
            if (b->worker.joinable()) b->worker.join();
        }
        if (b->mode == BB88_MODE_CPU_MOCK) g_mock_open.fetch_sub(1);
        // M157: a proxy (REAL or MOCK) never took the serial g_busy gate - a REAL proxy attaches to
        // the keep-alive server, a MOCK proxy counts under g_mock_open - so releasing it does not
        // free g_busy; the server (or the next open) still owns it.
        delete b;
        return BB88_RC_OK;
    }
    if (b->worker_started) {
        b->quit.store(1);
        b->cv.notify_all();
        if (b->worker.joinable()) b->worker.join();   // the load chain unwinds; the Engine/Session die
    }
    // A dynamic image synchronous host call may still be returning on quit.
    // Join the device worker first, then wait for the accepted call to release
    // its bridge reference (as for other APIs, callers must not start after release).
    {std::unique_lock<std::mutex> lock(b->m);b->cv.wait(lock,[&]{return b->dynamic_host_calls==0;});}
    if (g_bridge == b) g_bridge = nullptr;
    // M138: give the mock count back; the REAL arm keeps its single-bridge gate exactly as before.
    if (b->mode == BB88_MODE_CPU_MOCK) g_mock_open.fetch_sub(1);
    else if (g_busy.load() == 1) g_busy = 0;
    delete b;
    return BB88_RC_OK;
}

// This API does not select a device, touch a Session, or forward to another
// bridge. The normal frontend retains its own handle for this whole call.
// Pin data was published before guard_passed; no mailbox lock or CUDA call.
extern "C" int bb88_vram_status_v1(bb88_bridge* b,uint64_t version,uint64_t* out,uint64_t cap) {
    if(!b||!out||version!=bb88_vram::version||cap!=bb88_vram::fields)return BB88_RC_LIMIT;
    const auto ready=[&]{
        const int state=b->state.load(std::memory_order_acquire);
        return b->mode==BB88_MODE_REAL&&b->guard_passed.load(std::memory_order_acquire)&&
            b->hook_reached.load(std::memory_order_acquire)&&!b->quit.load(std::memory_order_acquire)&&
            state>=BB88_STATE_IDLE&&state<=BB88_STATE_CANCELLED;
    };
    if(!ready()||!b->vram_pin.ok())return BB88_RC_GUARD;
    try {
        const auto lib=basalt::platform::DynLib::open_nvml();
        bb88_vram::Values got{};
        if(!lib||!bb88_vram::query(bb88_vram::resolve(lib),b->vram_pin,got)||!ready())return BB88_RC_GUARD;
        std::memcpy(out,got.data(),sizeof(uint64_t)*bb88_vram::fields);
        return BB88_RC_OK;
    }catch(...){return BB88_RC_GUARD;}
}

// M91R: collect a fresh NVML bracket snapshot of the pinned card. The pre_ and post_ halves are
// filled identically from this single read - the shim (bb_m89_load) calls collect twice, once
// immediately before and once immediately after the LoadLibraryExW of bb88_bridge.dll, and keeps
// the pre half from its first call, the post half from its second. Every NVML read's rc feeds
// *_rc_all (a failed read invalidates the whole bundle). No CUDA call.
extern "C" int bb88_guard_proof_collect(bb88_guard_proof* out) {
    if (out == nullptr) return BB88_RC_ERR;
    std::memset(out, 0, sizeof *out);
    if (!bb88_pin_valid() || bb88_env_value("CUDA_VISIBLE_DEVICES") != kPinUuidStorage || bb88_env_value("BLOOD_BB88_REAL_AUTH") != "1") return BB88_RC_GUARD;
    out->version = (uint64_t) BB88_GUARD_PROOF_VERSION;
    const unsigned own = (unsigned) GetCurrentProcessId();
    out->own_pid = own;
    char auth[16] = {0};
    GetEnvironmentVariableA("BLOOD_BB88_REAL_AUTH", auth, (DWORD) sizeof auth);
    out->auth_one = (std::strcmp(auth, "1") == 0) ? 1 : 0;
    char mask[160] = {0};
    GetEnvironmentVariableA("CUDA_VISIBLE_DEVICES", mask, (DWORD) sizeof mask);
    out->mask_uuid = (std::strcmp(mask, kPinUuid) == 0) ? 1 : 0;

    const basalt::platform::DynLib lib = basalt::platform::DynLib::open_nvml();
    if (!lib) return BB88_RC_GUARD;
    auto init = lib.sym<int (*)(void*)>("nvmlInit_v2");
    auto shut = lib.sym<int (*)(void*)>("nvmlShutdown");
    auto count = lib.sym<int (*)(unsigned*)>("nvmlDeviceGetCount_v2");
    auto handle = lib.sym<int (*)(unsigned, void**)>("nvmlDeviceGetHandleByIndex_v2");
    auto uuid_f = lib.sym<int (*)(void*, char*, unsigned)>("nvmlDeviceGetUUID");
    // M93: v2 memory - used = ALLOCATED, reserved separate (v1's used is reserved+allocated; the
    // M91R guard's ~1262 MiB at idle was the driver reservation, not a CUDA context).
    auto mem_f = lib.sym<int (*)(void*, nvmlMemory_v2_t*)>("nvmlDeviceGetMemoryInfo_v2");
    auto util_f = lib.sym<int (*)(void*, nvmlUtilization_t*)>("nvmlDeviceGetUtilizationRates");
    auto procs3_f = lib.sym<int (*)(void*, unsigned*, nvmlProcessInfo_t*)>("nvmlDeviceGetComputeRunningProcesses_v3");
    auto procs2_f = lib.sym<int (*)(void*, unsigned*, nvmlProcessInfo_v2_t*)>("nvmlDeviceGetComputeRunningProcesses_v2");
    if (!init || !count || !handle || init(nullptr) != 0) {
        if (shut) shut(nullptr);
        return BB88_RC_GUARD;
    }
    unsigned n = 0;
    int rc_all = 1;
    if (count(&n) != 0) rc_all = 0;
    void* pin_h = nullptr;
    nvmlMemory_v2_t mem;
    std::memset(&mem, 0, sizeof mem);
    mem.version = (2u << 24) | (unsigned) sizeof mem;   // NVML_STRUCT_VERSION(Memory, 2)
    nvmlUtilization_t ut;
    std::memset(&ut, 0, sizeof ut);
    std::vector<unsigned> pids;
    int procs_rc = -1;
    int own_other = 0;
    for (unsigned i = 0; i < n; ++i) {
        void* h = nullptr;
        if (handle(i, &h) != 0) { rc_all = 0; continue; }
        char u[96] = {0};
        std::string cu;
        if (uuid_f && uuid_f(h, u, (unsigned) sizeof u) == 0) cu = u;
        if (cu == kPinUuid) {
            pin_h = h;
            if (!mem_f || mem_f(h, &mem) != 0) rc_all = 0;
            if (!util_f || util_f(h, &ut) != 0) rc_all = 0;
            unsigned pc = BB88_GUARD_PROOF_PIDS;
            nvmlProcessInfo_t pi3[BB88_GUARD_PROOF_PIDS];
            std::memset(pi3, 0, sizeof pi3);
            if (procs3_f) {
                procs_rc = procs3_f(h, &pc, pi3);
                if (procs_rc == 0) {
                    for (unsigned j = 0; j < pc && j < BB88_GUARD_PROOF_PIDS; ++j) pids.push_back(pi3[j].pid);
                } else if (procs2_f) {
                    unsigned pc2 = BB88_GUARD_PROOF_PIDS;
                    nvmlProcessInfo_v2_t pi2[BB88_GUARD_PROOF_PIDS];
                    std::memset(pi2, 0, sizeof pi2);
                    procs_rc = procs2_f(h, &pc2, pi2);
                    if (procs_rc == 0) {
                        for (unsigned j = 0; j < pc2 && j < BB88_GUARD_PROOF_PIDS; ++j) pids.push_back(pi2[j].pid);
                    } else rc_all = 0;
                } else rc_all = 0;
            } else rc_all = 0;
        } else {
            // a non-pinned card: is our own pid a compute app on it (the mask-leak signal)?
            unsigned pcx = 64;
            nvmlProcessInfo_t pix[64];
            std::memset(pix, 0, sizeof pix);
            if (procs3_f && procs3_f(h, &pcx, pix) == 0) {
                for (unsigned j = 0; j < pcx && j < 64; ++j)
                    if (pix[j].pid == own) own_other = 1;
            }
        }
    }
    if (shut) shut(nullptr);
    if (!pin_h) return BB88_RC_GUARD;
    const uint64_t used_mib = mem.used >> 20, free_mib = mem.free >> 20, total_mib = mem.total >> 20;
    const uint64_t reserved_mib = mem.reserved >> 20;   // M93: driver reservation, v2 separate field
    const int util = (int) ut.gpu;
    const int procs = (procs_rc == 0) ? (int) pids.size() : 0;
    // both halves from this single read (the shim assembles pre from its first call, post from
    // its second; a single-read caller - the contract runner - gets pre == post == now)
    out->pre_rc_all = rc_all;
    out->pre_used_mib = used_mib; out->pre_free_mib = free_mib; out->pre_total_mib = total_mib;
    out->pre_reserved_mib = reserved_mib;
    out->pre_util = util; out->pre_procs = procs;
    out->post_rc_all = rc_all;
    out->post_used_mib = used_mib; out->post_free_mib = free_mib; out->post_total_mib = total_mib;
    out->post_reserved_mib = reserved_mib;
    out->post_util = util; out->post_procs = procs;
    int foreign = 0;
    for (size_t i = 0; i < pids.size() && (int) i < BB88_GUARD_PROOF_PIDS; ++i) {
        out->post_pids[i] = pids[i];
        if (pids[i] != own) foreign = 1;
    }
    out->post_foreign = foreign;
    out->post_own_other = own_other;
    return rc_all ? BB88_RC_OK : BB88_RC_GUARD;
}

// M91R: the pure proof validation (no NVML, no CUDA) - exported so the contract runner and any
// CPU-side test can exercise the exemption's prerequisite without a GPU.
extern "C" int bb88_guard_proof_validate(const bb88_guard_proof* p, uint32_t own_pid) {
    return bb88_guard_proof_validate_impl(p, own_pid);
}

// M219/M222: the load-path Blood call counters, read-only - the ACTUAL runtime invocations (not a
// deterministic expectation) so the real-load A/B can prove Blood ran. Layout (11 u64):
// [m204 json parse, m203 header/section/part, m193 dense.index plan, m197 experts layout,
//  m200 muse meta, m210 LoadPlan, m213 task blood, m213 task stock, m216 dispatch,
//  m218 kv floor policy, m222 conversation boundary].
extern "C" int bb88_blood_load_stats(uint64_t* out, uint64_t cap) {
    // M242: the layout grew 11 -> 14 (the KV-policy batch appended at the END, so the first 11
    // fields keep their meaning and the frozen app-m238 reader stays compatible):
    // [11]=m220 KV admission, [12]=m225 ElasticArray, [13]=m228 conversation pool.
    // M254: 14 -> 15, [14]=m248 host admission (the request KV admission floor/preempt/shortfall
    // the three stock serve call sites - kv.cpp/prompt_read.cpp/slots.cpp - route to Blood under
    // BLOOD_M248_KV_ADMISSION). M254 TK tier: 15 -> 17, [15]=m230 expert-cache RAM tier policy +
    // [16]=m233 expert-cache host replacement/admission policy (the M230 -> M233 -> M234 dependency
    // chain, consumed by the stock core::policy). M259 TK tier batch 2: 17 -> 20, [17]=m236 tier
    // placement/RAM budget + [18]=m237 dual-card bus split/peer placement + [19]=m241 peer block
    // sizing (the M236 -> M237 -> M241 chain via the M240 dep, consumed by the stock core::policy
    // tier_policy entries). M262 TK tier batch 3: 20 -> 23, [20]=m243 peer promotion + [21]=m245
    // slot/home capacity sizing + [22]=m247 the remaining non-CUDA tier policy decisions (the
    // M243 -> M245 -> M247 chain). M265 DeepSeek41 batch: 23 -> 25, [23]=m249 deepseek41 context
    // policy + [24]=m253 deepseek41 prefill plan (the M249 -> M253 -> M255 -> M256 chain; M255/M256
    // extend the m253 bridge, so one counter covers them). M266 Qwen4exp model-side: 25 -> 27,
    // [25]=m258 prefill peer-balance + [26]=m261 prefill grouped-plan/Alloc (the M258 -> M261 chain).
    // M269 Qwen4exp model-side: 27 -> 29, [27]=m264 + [28]=m267. M276: 29 -> 30, [29]=m272 ahead/handoff
    // (the independent m272 counter). The first 29 keep their meaning.
    const uint64_t vals[30] = {
        basalt::core::m204::call_count(),
        basalt::core::m203::call_count(),
        basalt::core::m193::call_count(),
        basalt::core::m197::call_count(),
        basalt::core::m200::call_count(),
        basalt::core::m210::call_count(),
        basalt::core::m213::blood_call_count(),
        basalt::core::m213::stock_call_count(),
        basalt::core::m216::call_count(),
        basalt::core::m218::call_count(),
        basalt::core::m222::call_count(),
        basalt::core::m220::call_count(),
        basalt::core::m225::call_count(),
        basalt::core::m228::call_count(),
        basalt::core::m248::call_count(),
        basalt::core::m230::call_count(),
        basalt::core::m233::call_count(),
        basalt::core::m236::call_count(),
        basalt::core::m237::call_count(),
        basalt::core::m241::call_count(),
        basalt::core::m243::call_count(),
        basalt::core::m245::call_count(),
        basalt::core::m247::call_count(),
        basalt::core::m249::call_count(),
        basalt::core::m253::call_count(),
        basalt::core::m258::call_count(),
        basalt::core::m261::call_count(),
        basalt::core::m264::call_count(),
        basalt::core::m267::call_count(),
        basalt::core::m272::call_count(),
    };
    const uint64_t n = cap < 30 ? cap : 30;
    for (uint64_t i = 0; i < n; ++i) out[i] = vals[i];
    return (int) n;
}