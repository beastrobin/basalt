# Opt-in build registration for source-proven Windows native candidate.
# New runtime decisions still require exact environment value 1.
if(NOT WIN32)
  message(FATAL_ERROR "BLOOD_NATIVE_CANDIDATE is Windows-only")
endif()
foreach(_target IN ITEMS core_host core tokenizer tiers expert_tier model_qwen4exp model_deepseek41 model_mistral5
    model_glm5next model_ernie55 model_inkling2 model_qwen35 model_gemma4 museglimmer_vision_prep
    models serve_shared engine_session spec)
  if(NOT TARGET ${_target})
    message(FATAL_ERROR "BLOOD_NATIVE_CANDIDATE requires all default model targets; missing ${_target}")
  endif()
endforeach()
set(_blood_candidate_sources
  src/core/b3_conversation_policy.cpp
  src/core/sol_slot_kv.cpp
  src/core/m306_blood_restore.cpp
  src/core/m309_blood_expert_cache.cpp
  src/core/m312_blood_expert_cache_admit.cpp
  src/core/m310_blood_tier_reclaim.cpp
  src/core/m311_blood_fetch_scratch.cpp
  src/core/mf35_deepseek41_session_host_orchestration.cpp
  src/core/mf36_mistral5_session_host_lifecycle.cpp
  src/core/mf37_glm5next_host_scheduling_metadata.cpp
  src/core/mf38_deepseek41_session_step_host_lifecycle.cpp
  src/core/mf39_mistral5_work_layout_batch_scratch_prompt_routing.cpp
  src/core/mf40_gemma4_session_batch_adapter_planning.cpp
  src/core/mf41_ernie55_pack_loader_metadata.cpp
  src/core/mf42_inkling2_cpu_experts_adapter_lifecycle.cpp
  src/core/mf43_qwen35_block_drafter_meta.cpp
  src/core/mf44_ernie55_session_ring_lifecycle.cpp
  src/core/mf45_inkling2_dflash2_dspark_host_planning.cpp
  src/core/mf57_glm5next_pack_host.cpp
  src/core/mf58_glm5next_adapter_host.cpp
  src/core/mf59_glm5next_prompt_moe_host.cpp
  src/core/mf60_ernie55_session_host.cpp
  src/core/mf61_ernie55_dspark_host.cpp
  src/core/mf65_ernie55_session_init_card_host.cpp)
get_target_property(_blood_prior core_host SOURCES)
foreach(_src IN LISTS _blood_candidate_sources)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}" OR _src IN_LIST _blood_prior)
    message(FATAL_ERROR "Missing or duplicate native Blood unit: ${_src}")
  endif()
endforeach()
target_sources(core_host PRIVATE ${_blood_candidate_sources})
# Header inline decisions require consistent macro across linked consumers.
target_compile_definitions(core_host PUBLIC BLOOD_M306_RESTORE_PREDICATES=1)
target_compile_definitions(core_host PRIVATE BLOOD_SOL_QWEN_SLOT_KV=1)
target_compile_definitions(model_qwen4exp PRIVATE BLOOD_SOL_QWEN_SLOT_KV=1)
# Optional numeric diagnostics compile only into their two actual owners.
set_property(SOURCE src/program/serve/protocol.cpp APPEND PROPERTY COMPILE_DEFINITIONS BLOOD_B3_OWNER_TRACE=1)
# Source-private because these are the only actual policy consumer and ABI wrapper.
set_property(SOURCE src/models/mistral5/session_state.cpp src/core/mf_mistral_kv_owner.cpp APPEND PROPERTY COMPILE_DEFINITIONS BLOOD_MF_MISTRAL_KV_OWNER=1)
set_property(SOURCE src/models/glm5next/forward.cpp src/core/glm_forward_state.cpp APPEND PROPERTY COMPILE_DEFINITIONS BLOOD_GLM_FORWARD_STATE=1)
set_property(SOURCE src/program/serve/session_engine.cpp src/program/serve/request_finish.cpp APPEND PROPERTY COMPILE_DEFINITIONS BLOOD_B4_FAMILY_TRACE=1)
set_property(SOURCE blood-engine/m139-shared-engine/src/bb88_bridge_m139.cpp APPEND PROPERTY COMPILE_DEFINITIONS BLOOD_B3_OWNER_TRACE=1)
target_compile_definitions(core_host PRIVATE BLOOD_B3_CONVERSATION_POLICY=1 BLOOD_M311_FETCH_SCRATCH=1
  BLOOD_MF39_MISTRAL5_WORK_LAYOUT_BATCH_SCRATCH_PROMPT_ROUTING=1 BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING=1
  BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META=1 BLOOD_MF44_ERNIE55_SESSION_RING_LIFECYCLE=1)
target_compile_definitions(core_host PRIVATE BLOOD_M312_EXPERT_CACHE_ADMIT=1
  BLOOD_MF67_69_GLM_HOST=1 BLOOD_GLM_RING_ROUTE=1
  BLOOD_MF57_GLM5NEXT_PACK_HOST=1
  BLOOD_MF58_GLM5NEXT_ADAPTER_HOST=1
  BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST=1
  BLOOD_MF60_ERNIE55_SESSION_HOST=1
  BLOOD_MF61_ERNIE55_DSPARK_HOST=1
  BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST=1)
target_compile_definitions(tiers PRIVATE BLOOD_M309_EXPERT_CACHE=1 BLOOD_M312_EXPERT_CACHE_ADMIT=1)
target_compile_definitions(expert_tier PRIVATE BLOOD_M310_TIER_RECLAIM=1 BLOOD_M311_FETCH_SCRATCH=1 BLOOD_M315_DIRECT_LOAD=1)
# These five wrappers have exactly one owner in the ordinary target graph.
# Their runtime consumers are compiled in the SAME respective targets.
get_target_property(_m324_prior tokenizer SOURCES)
set(_m324_source src/core/m324_blood_merges_parse.cpp)
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_m324_source}" OR _m324_source IN_LIST _m324_prior)
  message(FATAL_ERROR "Missing or duplicate M324 v3 tokenizer unit")
endif()
target_sources(tokenizer PRIVATE ${_m324_source})
target_compile_definitions(tokenizer PRIVATE BLOOD_M316_MERGE_TABLE=1 BLOOD_M317_VOCAB_UNSPELL=1 BLOOD_M324_MERGES_PARSE=1)
# B2 loader decisions use the core consumer target. Never register duplicate units.
get_target_property(_b2_prior core SOURCES)
set(_b2_sources
  src/core/m320_blood_loader_file_open.cpp
  src/core/m321_blood_loader_staging.cpp
  src/core/m322_blood_filedreads_consumer.cpp
  src/core/m323_blood_loader_task_dispatch.cpp
  src/core/m325_blood_staged_batch.cpp
  src/core/sol_filereads_buffered.cpp)
foreach(_src IN LISTS _b2_sources)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}" OR _src IN_LIST _b2_prior)
    message(FATAL_ERROR "Missing or duplicate B2 loader unit: ${_src}")
  endif()
endforeach()
target_sources(core PRIVATE ${_b2_sources})
target_compile_definitions(core PRIVATE BLOOD_M318_DIRECT_READ=1 BLOOD_M319_LOADER_READ=1
  BLOOD_M320_LOADER_FILE_OPEN=1 BLOOD_M321_LOADER_STAGING=1
  BLOOD_M322_FILEREADS_CONSUMER=1 BLOOD_M323_LOADER_TASK_DISPATCH=1 BLOOD_M325_STAGED_BATCH=1 BLOOD_SOL_FILEREADS_BUFFERED=1)
target_compile_definitions(model_deepseek41 PRIVATE BLOOD_MF35_DEEPSEEK41_SESSION_HOST_ORCHESTRATION=1
  BLOOD_MF38_DEEPSEEK41_SESSION_STEP_HOST_LIFECYCLE=1)
target_compile_definitions(model_mistral5 PRIVATE BLOOD_MF36_MISTRAL5_SESSION_HOST_LIFECYCLE=1 BLOOD_MF39_MISTRAL5_WORK_LAYOUT_BATCH_SCRATCH_PROMPT_ROUTING=1)
# session_internal.hpp has inline decisions; enable consistently across all Gemma model TUs.
target_compile_definitions(model_gemma4 PRIVATE BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING=1)
target_compile_definitions(model_glm5next PRIVATE BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA=1
  BLOOD_MF67_69_GLM_HOST=1 BLOOD_GLM_RING_ROUTE=1
  BLOOD_MF57_GLM5NEXT_PACK_HOST=1 BLOOD_MF58_GLM5NEXT_ADAPTER_HOST=1 BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST=1)
target_compile_definitions(model_ernie55 PRIVATE BLOOD_MF41_ERNIE55_PACK_LOADER_METADATA=1
  BLOOD_MF44_ERNIE55_SESSION_RING_LIFECYCLE=1
  BLOOD_MF60_ERNIE55_SESSION_HOST=1 BLOOD_MF61_ERNIE55_DSPARK_HOST=1 BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST=1)
target_compile_definitions(model_inkling2 PRIVATE BLOOD_MF42_INKLING2_CPU_EXPERTS_ADAPTER_LIFECYCLE=1
  BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING=1)
target_compile_definitions(model_qwen35 PRIVATE BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META=1)
# Fresh build-local sidecars must exist at link; configure need not build them.
cmake_path(ABSOLUTE_PATH BLOOD_NATIVE_SIDECAR_DIR NORMALIZE OUTPUT_VARIABLE _sidecar)
cmake_path(ABSOLUTE_PATH CMAKE_BINARY_DIR NORMALIZE OUTPUT_VARIABLE _build)
cmake_path(IS_PREFIX _build "${_sidecar}" NORMALIZE _inside_build)
if(NOT _inside_build OR _sidecar STREQUAL _build)
  message(FATAL_ERROR "BLOOD_NATIVE_SIDECAR_DIR must be dedicated subdirectory of this build")
endif()
target_link_libraries(museglimmer_vision_prep PUBLIC "${_sidecar}/m299_video.lib")
# Source-built M139 target: native libraries from this configure only.
add_library(bb88_bridge SHARED
  blood-engine/m139-shared-engine/src/bb88_bridge_m139.cpp
  blood-engine/m139-shared-engine/src/bb88_video_prepare.cpp
  blood-engine/m139-shared-engine/v012-bridge-m139.def)
target_include_directories(bb88_bridge PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/blood-engine/m88/src"
  "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/include"
  ${_gpu_include_directories} "${CMAKE_BINARY_DIR}/generated")
target_compile_definitions(bb88_bridge PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(bb88_bridge PRIVATE models serve_shared engine_session spec ${_gpu_runtime_target} advapi32 dxgi bcrypt)
# B27-DraftWidthOwner: the product CPU candidate build carries the opt-in generic Blood speculation
# host module (src/spec/sol_common_spec.cpp + BLOOD_SOL_COMMON_SPEC on the spec unit), so the runtime
# opt-in BLOOD_SOL_COMMON_SPEC=1 reaches the bridge's DraftPolicy window picks. The top-level option's
# default stays OFF; an explicit -DBLOOD_SOL_COMMON_SPEC=ON configure is left alone (no duplicate unit).
if(NOT BLOOD_SOL_COMMON_SPEC)
  target_sources(spec PRIVATE src/spec/sol_common_spec.cpp)
  target_compile_definitions(spec PRIVATE BLOOD_SOL_COMMON_SPEC)
endif()
# CPU-only private subprocess; no CUDA or model runtime libraries.
add_executable(blood-video-prep blood-engine/m139-shared-engine/src/bb88_video_prep_main.cpp
    blood-engine/m139-shared-engine/src/bb88_video_prepare.cpp)
target_compile_definitions(blood-video-prep PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(blood-video-prep PRIVATE vision_core platform advapi32 bcrypt)
set_target_properties(blood-video-prep PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/blood-bin")
set_target_properties(bb88_bridge PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/blood-bin"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/blood-bin"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/blood-bin")
# Declared target manifest; separately verify actual generator compile graph.
set(_manifest "native-candidate=ON\nsource-root=${CMAKE_CURRENT_SOURCE_DIR}\nsidecar-root=${_sidecar}\n")
foreach(_target IN ITEMS core_host core tokenizer tiers expert_tier model_qwen4exp model_deepseek41 model_mistral5
    model_glm5next model_ernie55 model_inkling2 model_qwen35 model_gemma4 bb88_bridge blood-video-prep)
  get_target_property(_sources ${_target} SOURCES)
  get_target_property(_defs ${_target} COMPILE_DEFINITIONS)
  get_target_property(_public ${_target} INTERFACE_COMPILE_DEFINITIONS)
  string(APPEND _manifest "${_target}|sources=${_sources}|definitions=${_defs}|interface=${_public}\n")
endforeach()
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/blood-native-targets-$<CONFIG>.txt" CONTENT "${_manifest}")
