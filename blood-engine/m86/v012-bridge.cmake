# CMake's declared target dependencies are the source of truth, not a hand-maintained list.
add_library(bb88_bridge SHARED "${BB_REPO}/m88/src/bb88_bridge.cpp")
target_include_directories(bb88_bridge PRIVATE "${BB_REPO}/m88/src" "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/include" ${_gpu_include_directories} "${CMAKE_BINARY_DIR}/generated")
target_compile_definitions(bb88_bridge PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(bb88_bridge PRIVATE models serve_shared engine_session spec ${_gpu_runtime_target} advapi32 dxgi)
target_sources(bb88_bridge PRIVATE "${BB_REPO}/m86/v012-bridge.def")
add_executable(bb88_contract "${BB_REPO}/m88/src/bb88_contract_main.c")
target_include_directories(bb88_contract PRIVATE "${BB_REPO}/m88/src")
target_link_libraries(bb88_contract PRIVATE bb88_bridge advapi32)
