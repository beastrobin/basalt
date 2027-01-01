# basalt: a local inference engine for one NVIDIA GPU.
cmake_minimum_required(VERSION 3.24)
# The compute capability defaults by target architecture (120 on x86-64, 121 on Arm64), which is known only after
# project(): cmake/target_arch.cmake sets it there when the caller named none.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(_basalt_cuda_arch_default ON)
endif()
# The generator, its build tool and nvcc, before project() runs any of them (cmake/requirements.cmake).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/requirements.cmake)
basalt_check_build_tools()
# Set the default after reading the toolchain and before enabling the languages.
list(APPEND CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
project(basalt VERSION 0.12.0 LANGUAGES C CXX CUDA)
list(REMOVE_ITEM CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
if("${CMAKE_PROJECT_TOP_LEVEL_INCLUDES}" STREQUAL "")
  unset(CMAKE_PROJECT_TOP_LEVEL_INCLUDES)
endif()
basalt_check_host_compiler()
include(cmake/target_arch.cmake)
# The version reaches the sources that print it as a header (on the include path of the targets that hold them), not
# as a definition on every compile command: a new version recompiles those sources alone.
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/basalt_version.h
     CONTENT "#define BASALT_VERSION \"@PROJECT_VERSION@\"\n" @ONLY)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTING "Build the tests and parity programs" OFF)
option(BASALT_BUILD_BENCH "Build microbenchmark executables when BUILD_TESTING is ON" OFF)
option(BLOOD_NATIVE_CANDIDATE "Register checked native host bridges and fresh M139 target" OFF)
set(BLOOD_NATIVE_SIDECAR_DIR "${CMAKE_BINARY_DIR}/blood-sidecars" CACHE PATH
    "Fresh build-local m287_mmproj and m299_video DLL/import libraries")
if(BLOOD_NATIVE_CANDIDATE AND (NOT DEFINED BASALT_PYTHON_ENV OR BASALT_PYTHON_ENV))
  message(FATAL_ERROR "BLOOD_NATIVE_CANDIDATE requires -DBASALT_PYTHON_ENV=OFF")
endif()

# Covers the project's own C++ and CUDA sources only; off by default so a newer compiler's new warning cannot break a user build.
option(WERROR "Treat compiler warnings as errors" OFF)
# Optional peer architectures: building the peer-tier kernels for sm_89 (Ada) in addition to sm_120
# allows a non-Blackwell card to serve as the expert tier, but adds build time.
option(PEER_ADA "Compile peer kernels for sm_89 (Ada) in addition to sm_120" OFF)
option(PEER_AMPERE "Compile peer kernels for sm_86 and sm_80 (Ampere) in addition to sm_120" OFF)
option(BASALT_NVTX "NVTX ranges and marks in domain basalt (header-only, no cost without a tool attached)" ON)
# Test-only failure injection in the async loan return (env BASALT_TEST_LOAN_FAIL_BATCH); off in shipped builds.
option(BASALT_TEST_INJECTION "Compile the loan-return failure-injection test hook" OFF)
if(BASALT_TEST_INJECTION)
  add_compile_definitions(BASALT_TEST_INJECTION=1)
endif()
# M315: the Blood direct VRAM/SSD load / copy scheduling gate. Off by default (the stock ExpertTier::direct_dispatch
# + fetch_direct_ssd + oldest_slot host arithmetic). With it ON the consumer compiles the blood_m193.dll
# m315_direct_load_schedule path; the runtime env BLOOD_M315_DIRECT_LOAD=1 is still required per call, and a missing
# DLL, a Blood error or a native trap fails closed to the stock path.
option(BLOOD_M315_DIRECT_LOAD "Compile the M315 Blood direct-load scheduling gate (runtime env still required)" OFF)
if(BLOOD_M315_DIRECT_LOAD)
  add_compile_definitions(BLOOD_M315_DIRECT_LOAD=1)
endif()
# M316: the Blood tokenizer merges.txt -> open-addressed merge table load planning gate. Off by default (the
# stock Tokenizer::load merges construction). With it ON the consumer compiles the blood_m193.dll
# m316_merge_table_plan path; the runtime env BLOOD_M316_MERGE_TABLE=1 is still required per call, and a missing
# DLL, a Blood error or a native trap fails closed to the stock table construction.
option(BLOOD_M316_MERGE_TABLE "Compile the M316 Blood merge-table load planning gate (runtime env still required)" OFF)
if(BLOOD_M316_MERGE_TABLE)
  add_compile_definitions(BLOOD_M316_MERGE_TABLE=1)
endif()
# M317: the Blood vocab.json byte-alphabet unspell + pure/special/max_id construction gate. Off by default (the
# stock Tokenizer::load vocab construction). With it ON the consumer compiles the blood_m193.dll
# m317_vocab_unspell path; the runtime env BLOOD_M317_VOCAB_UNSPELL=1 is still required per call, and a missing
# DLL, a Blood error or a native trap fails closed to the stock vocab construction.
option(BLOOD_M317_VOCAB_UNSPELL "Compile the M317 Blood vocab byte-alphabet unspell gate (runtime env still required)" OFF)
if(BLOOD_M317_VOCAB_UNSPELL)
  add_compile_definitions(BLOOD_M317_VOCAB_UNSPELL=1)
endif()
# M318: the Blood FileReads direct-read piece-splitting plan + completion state-transition gate. Off by default
# (the stock FileReads::read_direct). With it ON the consumer compiles the blood_m193.dll m318_direct_read_plan /
# m318_complete_step path; the runtime env BLOOD_M318_DIRECT_READ=1 is still required per call, and a missing DLL,
# a Blood error or a native trap fails closed to the stock read_direct state machine.
option(BLOOD_M318_DIRECT_READ "Compile the M318 Blood direct-read state machine gate (runtime env still required)" OFF)
if(BLOOD_M318_DIRECT_READ)
  add_compile_definitions(BLOOD_M318_DIRECT_READ=1)
endif()
# M319: the Blood Loader file-cache read trajectory (read_staged / read_direct) gate. Off by default (the stock
# Loader::Impl read_staged / read_direct). With it ON the consumer compiles the blood_m193.dll
# m319_loader_read_resolve path; the runtime env BLOOD_M319_LOADER_READ=1 is still required per call, and a
# missing DLL, a Blood error or a native trap fails closed to the stock read trajectory.
option(BLOOD_M319_LOADER_READ "Compile the M319 Blood loader read-trajectory gate (runtime env still required)" OFF)
if(BLOOD_M319_LOADER_READ)
  add_compile_definitions(BLOOD_M319_LOADER_READ=1)
endif()
# A CUDA toolkit installed without its nvtx3 headers builds with NVTX off.
if(BASALT_NVTX)
  find_path(BASALT_NVTX_INCLUDE_DIR nvtx3/nvToolsExt.h HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} NO_DEFAULT_PATH)
  if(NOT BASALT_NVTX_INCLUDE_DIR)
    message(STATUS "basalt: NVTX off, the CUDA toolkit has no nvtx3/nvToolsExt.h")
  endif()
endif()
if(BUILD_TESTING)
  enable_testing()
endif()

# With Ninja a static library's archive waits for its own files only, not for the archives it names. Ninja starts the
# files with the longest chain of steps behind them first; without the false steps between archives those are the kernels
# (their stack sizes are measured before the engine links), in the order their libraries are declared, and the C++
# files fill the end of the build. Not for Makefiles: `make -j` without a number would start every compile at once.
if(CMAKE_GENERATOR MATCHES "Ninja")
  set(CMAKE_OPTIMIZE_DEPENDENCIES ON)
endif()

# Every test is registered through one of these so it carries a label: `cpu` tests run with no GPU or driver present,
# `gpu` tests need a device. `ctest -L cpu` is what the hosted CI runs.
function(_basalt_labelled_test label)
  add_test(${ARGN})
  cmake_parse_arguments(_t "" "NAME" "" ${ARGN})
  set_property(TEST ${_t_NAME} APPEND PROPERTY LABELS ${label})
endfunction()
function(basalt_cpu_test)
  _basalt_labelled_test(cpu ${ARGN})
endfunction()
function(basalt_gpu_test)
  _basalt_labelled_test(gpu ${ARGN})
endfunction()

# the toolkit libraries (cudart, cuBLAS) come from the CUDA compiler's own toolkit: without a root, FindCUDAToolkit can take
# them from a distribution package's library root instead (Debian's nvidia-cuda-toolkit), an older cuBLAS beside a newer nvcc
if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDAToolkit_ROOT} AND CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
  set(CUDAToolkit_ROOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
endif()
# the CUDA language gives the .cu compile rules but not the imported targets, so the runtime is brought in explicitly
# for the host-side programs that call it themselves
find_package(CUDAToolkit REQUIRED)
# Main kernels (NVFP4 tensor cores, TMA, Blackwell instructions) compile for sm_120 only.
# When PEER_ADA or PEER_AMPERE is enabled, peer kernels (Q8_1/Q2_0 expert rows, standard CUDA) additionally
# compile for sm_89 (Ada) or sm_86 / sm_80 (Ampere) so a non-Blackwell card can serve as the expert tier.
# cmake/target_arch.cmake has checked CMAKE_CUDA_ARCHITECTURES: one capability, 12.0 or 12.1 (BASALT_CUDA_CC).
message(STATUS "basalt: CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
# The CUDA runtime is linked statically everywhere (CUDA code takes it so by default, CMAKE_CUDA_RUNTIME_LIBRARY), so a
# program never needs a cudart library at run time; only the driver's own library loads. cuBLAS is reached through
# `cublas_library` (cmake/cublas.cmake), never linked.
set(_gpu_runtime_target CUDA::cudart_static)
set(_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# MSVC reports __cplusplus as 199711L unless /Zc:__cplusplus is given. cuda.h applies alignas(TENSOR_MAP_ALIGN) to
# CUtensorMap only when __cplusplus says C++11 or later, so without the option the type keeps the 8-byte alignment
# of its single array member and the TMA descriptors inside a __grid_constant__ kernel-argument struct fault on a
# misaligned address. The option has to be global: the alignment is decided in the translation unit that reads the
# header, which is not necessarily one that links the target carrying a compile option.
if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:C>:/Zc:__cplusplus>)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>)
  # nvcc takes host-compiler options through -Xcompiler, and this reaches every CUDA target.
  string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:__cplusplus")
endif()
# CCCL in CUDA 13.2 and later rejects cl.exe's traditional preprocessor (C1189); nvcc's default Windows host is cl.exe.
if(WIN32)
  file(TO_CMAKE_PATH "${CMAKE_CUDA_HOST_COMPILER}" _cuda_host)
  get_filename_component(_cuda_host "${_cuda_host}" NAME)
  string(TOLOWER "${_cuda_host}" _cuda_host)
  if(_cuda_host STREQUAL "" OR _cuda_host MATCHES "^cl(\\.exe)?$")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:preprocessor")
  endif()
endif()

include(${CMAKE_CURRENT_LIST_DIR}/cmake/cuda_host_flags.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/host_tuning.cmake)

# The `warnings` and `platform` targets, one file shared with the standalone `tools/vision` configuration.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/platform.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/cublas.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/python_env.cmake)

# BASALT_MODELS: which models this build contains (all by default).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/models.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/flag_table.cmake)

# The application manifest, for every program that names a file path in its command line. Windows decodes argv and
# the CRT's narrow opens in the machine's ANSI code page unless the image says otherwise, so the same pack path
# opens at one call site and fails at another. The manifest says the process code page is UTF-8 and that long paths
# are in use; it is listed as a source, so CMake hands it to its own manifest step, which embeds it in the
# RT_MANIFEST resource. Nothing changes on Linux, where a path is bytes.
set(_basalt_manifest ${CMAKE_CURRENT_SOURCE_DIR}/src/platform/basalt.exe.manifest)
function(basalt_embed_manifest target)
  if(MSVC)
    target_sources(${target} PRIVATE ${_basalt_manifest})
    # a manifest edit has to relink the program, and the link command is the only thing that reads the file
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${_basalt_manifest})
  endif()
endfunction()

# The vector-extension flags per file, in each compiler's spelling. MSVC has no per-feature ISA switches: /arch:
# turns on the whole rung (and a TU built with it may use those instructions anywhere in itself, exactly as the
# GNU flags do), so the run-time probe still decides which of these objects runs.
#
# /arch:AVX512 predefines __AVX__, __AVX2__ and __AVX512F/BW/VL/DQ__ but leaves __F16C__, __AVX512VNNI__ and
# __AVX512VBMI__ undefined, while accepting the intrinsics of all three. The sources branch on those macros (the
# ggml dot products pick their VNNI form by __AVX512VNNI__), so they are defined to match what the GNU flags give:
# without it a file compiles down its no-VNNI path and runs slower than the same build on Linux. __BMI2__ is left
# alone because -mavx2 and -mavx512* do not enable BMI2 either, so that branch is out on both platforms.
if(MSVC)
  # /arch:AVX512 also permits conflict detection instructions in the dispatched objects.
  set_property(SOURCE src/kernels/cpu/expert_layout.cpp APPEND PROPERTY COMPILE_DEFINITIONS BASALT_REQUIRE_AVX512CD)
  set(_isa_avx512_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1;-D__AVX512VBMI__=1")
  set(_isa_avx512_novbmi_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1")
  set(_isa_avx2_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avx2_bmi2_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnni_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnniint8_flags "/arch:AVX2;-D__F16C__=1;-D__AVXVNNIINT8__=1")
  set(_isa_avx1_flags "/arch:AVX")
else()
  set(_isa_avx512_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set(_isa_avx512_novbmi_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mno-avx512vbmi;-mf16c;-mfma")
  # A per-feature -mavx2 does not disable AVX-512 inherited from a global -march=native. Keep every lower-ISA
  # file below EVEX: the compiler may otherwise use AVX-512 forms anywhere in the file, including its fallback code.
  set(_isa_avx2_flags "-mavx2;-mfma;-mf16c;-mno-avx512f")
  set(_isa_avx2_bmi2_flags "-mavx2;-mfma;-mf16c;-mbmi2;-mno-avx512f")
  set(_isa_avxvnni_flags "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2;-mno-avx512f")
  set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")
  set(_isa_avx1_flags "-mavx;-mno-avx512f")
endif()

include(${CMAKE_CURRENT_LIST_DIR}/cmake/long_compiles.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/model_libs.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/artifact_tools.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/core_libs.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/programs.cmake)

if(BUILD_TESTING)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests_runs_kernels.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests_host.cmake)
endif()
include(${CMAKE_CURRENT_LIST_DIR}/cmake/cpu_prefill_libs.cmake)
if(BLOOD_NATIVE_CANDIDATE)
  include(${CMAKE_CURRENT_LIST_DIR}/cmake/blood_native_candidate.cmake)
endif()
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests_prefill_cpu.cmake)
# Sources compiled together, and the standard library as one precompiled header: after every target.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/batches.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/precompiled_header.cmake)
