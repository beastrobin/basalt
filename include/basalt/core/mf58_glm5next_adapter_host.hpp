#pragma once
// Production modes 0/1/2 only. Modes 3-6 remain compatibility ABI probes, not migrated consumers.
// MF58: the GLM5Next adapter.cpp host state in pure Blood (blood_m193.dll mf58_glm5next_adapter_host), consumed by the
// stock glm5next adapter.cpp (the Adapter class: max_slots, gpu_modes, finish_flags, arch, tokenizer_spec, pretokenizer,
// tool_form) under BLOOD_MF58_GLM5NEXT_ADAPTER_HOST=1. Blood is the decision-maker for the GLM5Next adapter.cpp host
// state (BEYOND MF48's model.cpp host metadata + MF8's cache.cpp + MF20's prefill_plan.hpp/cache_buf.cpp + MF25/33/37's
// forward.cpp/session.cpp + MF57's pack.cpp). The GLM5Next adapter.cpp: the max_slots (no batch window -> 1 slot; batch
// window -> more slots); the gpu_modes validate (card_count==2 && prompt_stages==0 && layer_splits==0 && peer -> ok; else
// fail); the finish_flags (kv_floor != 0 -> log the floor + nullopt; else nullopt no log); the arch validate (glm5-next ->
// ok; else fail); the tokenizer_spec validate (tokenizer.ggml.tokens + glm5next -> ok; else fail); the pretokenizer
// validate (glm4 + case -> ok; else fail); the tool_form validate (call_open + param_open + param_close -> ok; else fail).
// The stock consumer is src/models/glm5next/adapter.cpp. Guarded versioned ABI (Mf57To59CheckedAbi from mf57_59_checked_abi.hpp
// -- same header MF48/MF53/MF54/MF57 use), runtime default OFF (BLOOD_MF58_GLM5NEXT_ADAPTER_HOST), macro ON/OFF/ZERO,
// thread registration + both native/Blood traps, bounded error 512 bytes, per-mode output 8 bytes. No GPU/real model/
// production/BF16/CUDA/download/push. GLM weights verified but do not load (synthetic metadata fixtures only).
// Don't duplicate MF48/MF8/MF20/MF25/MF33/MF37/MF57. Pure Blood output actually consumed (the blood result is used when
// Ok; else stock).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf58 {

/// True when BLOOD_MF58_GLM5NEXT_ADAPTER_HOST=1. Default off (ZERO) keeps the stock GLM5Next adapter.cpp host state.
bool blood_mf58_enabled();

/// The typed run status of the last mf58_glm5next_adapter_host call (guarded versioned ABI): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported / Disabled / ThreadFail / Trap / InvalidOutput mean "fall back to
/// stock". thread_local Mf58Status (each thread's last_status is its own).
enum class Mf58Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported, Disabled, ThreadFail, Trap, InvalidOutput, AbiMismatch };
Mf58Status last_status();
uint64_t call_count();

/// adapter.cpp:50 max_slots: !has_batch_window -> 1 (no batch window -> 1 slot); else 2 (batch window -> more slots).
int64_t blood_max_slots_validate(uint64_t has_batch_window);

/// adapter.cpp:69 gpu_modes: card_count==2 && prompt_stages==0 && layer_splits==0 && peer -> 1 (ok); else 0 (fail).
int64_t blood_gpu_modes_validate(uint64_t card_count, uint64_t prompt_stages, uint64_t layer_splits, uint64_t peer);

/// adapter.cpp:57-62 finish_flags: kv_floor != 0 -> 1 (log the floor + nullopt); else 0 (nullopt no log). The flags are
/// always nullopt; the kv_floor is held already.
int64_t blood_finish_flags_validate(uint64_t kv_floor_nonzero);

/// adapter.cpp:39 arch: arch_is_glm5next -> 1 (ok); else 0 (fail).
int64_t blood_arch_validate(uint64_t arch_is_glm5next);

/// adapter.cpp:64 tokenizer_spec: key_is_tokens && arch_is_glm5next -> 1 (ok); else 0 (fail).
int64_t blood_tokenizer_spec_validate(uint64_t key_is_tokens, uint64_t arch_is_glm5next);

/// adapter.cpp:71 pretokenizer: name_is_glm4 && case_true -> 1 (ok); else 0 (fail).
int64_t blood_pretokenizer_validate(uint64_t name_is_glm4, uint64_t case_true);

/// adapter.cpp:82-95 tool_form: call_open_ok && param_open_ok && param_close_ok -> 1 (ok); else 0 (fail).
int64_t blood_tool_form_validate(uint64_t call_open_ok, uint64_t param_open_ok, uint64_t param_close_ok);

}  // namespace basalt::core::mf58