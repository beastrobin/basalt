#include <cstdint>
#include <cstddef>
extern "C" {
__declspec(dllexport) int32_t blood_thread_enter(){return 0;}
__declspec(dllexport) void blood_thread_leave(){}
__declspec(dllexport) int32_t blood_last_trap_code(){return 0;}
__declspec(dllexport) int32_t blood_cdylib_last_trap(){return 0;}
#ifndef NO_VERSION
#ifdef OLD_VERSION
__declspec(dllexport) uint32_t mf60_ernie55_session_host_abi(){return 2;}
__declspec(dllexport) uint32_t mf61_ernie55_dspark_host_abi(){return 1;}
#else
__declspec(dllexport) uint32_t mf60_ernie55_session_host_abi(){return 1;}
__declspec(dllexport) uint32_t mf61_ernie55_dspark_host_abi(){return 2;}
#endif
#endif
// Intentionally writes nothing despite successful result. Actual poisoned
// scalar output guard must reject every call, including expected zeros.
__declspec(dllexport) uint64_t mf60_ernie55_session_host(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t){return 0;}
__declspec(dllexport) uint64_t mf61_ernie55_dspark_host(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t){return 0;}
}
