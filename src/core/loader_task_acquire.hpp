// Shared actual Loader::run worker acquisition. C++ owns the two monotonic
// atomic counters, task identity and queue bounds. Blood only chooses a path
// using one acquired next-load snapshot; a refused ABI consumes that same
// stock observation, with no mutation preceding the choice.
#pragma once
#include "basalt/core/m323_blood_loader_task_dispatch.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace basalt::core::loader_task_acquire {
inline size_t take_ram(std::atomic<size_t>& ram_next, size_t size,
                       size_t early_end, bool early_only) {
    size_t i = ram_next.load();
    for (;;) {
        if (i >= size || (early_only && i >= early_end)) return size;
        if (ram_next.compare_exchange_weak(i, i + 1)) return i;
    }
}
inline bool valid_worker(uint64_t wi, uint64_t n, uint64_t k) {
    // Actual values originate in int worker count/index and constexpr int k=3.
    return n != 0 && n <= 0x7fffffffULL && wi < n && k != 0 && k <= 0x7fffffffULL;
}
inline uint64_t stock_path(uint64_t wi, uint64_t n, uint64_t k,
                           size_t device_tasks, bool is_device_round,
                           size_t next_load) {
    if (!is_device_round || device_tasks == 0) return 0;
    if (k <= n / 2 && wi >= n - k && next_load < device_tasks) return 1;
    return 2;
}
inline size_t take(uint64_t wi, uint64_t n_workers, uint64_t k_ram_first,
                   size_t device_tasks, size_t early_end, bool is_device_round,
                   size_t size, std::atomic<size_t>& next,
                   std::atomic<size_t>& ram_next) {
    // Defensive rejection is the queue's normal none sentinel. No counter
    // mutations for corrupt worker or round geometry.
    if (!valid_worker(wi, n_workers, k_ram_first)) return size;
    if (is_device_round && (device_tasks > size || early_end < device_tasks || early_end > size))
        return size;
    const auto consume = [&](uint64_t path) -> size_t {
        if (path == 0) return next.fetch_add(1);
        if (path == 1)
            if (const size_t i = take_ram(ram_next, size, early_end, true); i < size) return i;
        if (const size_t i = next.fetch_add(1); i < device_tasks) return i;
        return take_ram(ram_next, size, early_end, false);
    };
#if defined(BLOOD_M323_LOADER_TASK_DISPATCH) && BLOOD_M323_LOADER_TASK_DISPATCH
    if (m323::blood_enabled()) {
        const size_t snapshot = next.load();
        m323::TaskDispatchPlan plan;
        if (m323::loader_task_dispatch_plan(wi, n_workers, k_ram_first,
                device_tasks, is_device_round, snapshot, plan))
            return consume(plan.path);
        return consume(stock_path(wi, n_workers, k_ram_first,
                                  device_tasks, is_device_round, snapshot));
    }
#endif
    // Preserve stock's short-circuit atomic observation when disabled.
    if (!is_device_round || device_tasks == 0) return consume(0);
    const bool ram_first = k_ram_first <= n_workers / 2 && wi >= n_workers - k_ram_first;
    return consume(ram_first && next.load() < device_tasks ? 1 : 2);
}
} // namespace basalt::core::loader_task_acquire
