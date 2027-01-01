#pragma once
// Optional numeric family host policy evidence. The owners count successful
// checked policy calls; no runtime request, token, model, or path is logged.
#if defined(BLOOD_B4_FAMILY_TRACE) && BLOOD_B4_FAMILY_TRACE
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace basalt::core {
namespace mf57 { uint64_t call_count(); }
namespace mf58 { uint64_t call_count(); }
namespace mf59 { uint64_t call_count(); }
namespace mf60 { uint64_t call_count(); }
namespace mf61 { uint64_t call_count(); }
namespace mf65 { uint64_t calls(); }
namespace mf67_69 { uint64_t calls(); }
namespace glm_ring { uint64_t calls(); }
namespace glm_forward_state { uint64_t calls(); }
}
namespace basalt::program::serve {
inline void b4_family_trace(const char* phase) {
    const char* e = std::getenv("BLOOD_B4_FAMILY_TRACE");
    if (!e || std::strcmp(e, "1") != 0) return;
    std::fprintf(stderr,
        "b4 family phase=%s mf57=%llu mf58=%llu mf59=%llu mf60=%llu mf61=%llu mf65=%llu mf67_69=%llu glm_ring=%llu glm_forward_state=%llu\n",
        phase,
        (unsigned long long)basalt::core::mf57::call_count(),
        (unsigned long long)basalt::core::mf58::call_count(),
        (unsigned long long)basalt::core::mf59::call_count(),
        (unsigned long long)basalt::core::mf60::call_count(),
        (unsigned long long)basalt::core::mf61::call_count(),
        (unsigned long long)basalt::core::mf65::calls(),
        (unsigned long long)basalt::core::mf67_69::calls(),
        (unsigned long long)basalt::core::glm_ring::calls(),
        (unsigned long long)basalt::core::glm_forward_state::calls());
    std::fflush(stderr);
}
}
#else
namespace basalt::program::serve {
inline void b4_family_trace(const char*) {}
}
#endif
