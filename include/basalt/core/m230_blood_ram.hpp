#pragma once
// M230: the expert cache's RAM tier class planning + place admission + victim eviction policy in pure
// Blood (blood_m193.dll m230_ram_policy), consumed by the stock core::policy helpers under
// BLOOD_M230_RAM_POLICY=1. Blood is the decision-maker for the size classes of a RAM tier that spills
// to the pack file (least_waste_classes), how many places of each capacity a layer gets
// (compute_ram_class_counts), the bytes of those places (tiered_class_span_bytes), the places themselves
// (plan_ram_class_slots), which place a blob takes (pick_tightest_place) and which pinned expert a new
// one evicts (pick_fitting_victim). C keeps the irreplaceable ExpertTier state (ram_idx_ / stamp_ /
// visited_ / place_off_ / free_places_), the device memory, the file reads and the CUDA handles.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core::m230 {

/// True when BLOOD_M230_RAM_POLICY=1. Default off keeps the stock C++ policy.
bool blood_ram_policy_enabled();

struct RamClassPlan {
    std::vector<uint64_t> slot_caps;
    uint64_t total_bytes = 0;
};

/// least_waste_classes: the at most max_classes capacities (ascending) that hold every blob of sizes
/// ({bytes, count}) with the least total padding, each blob in the smallest capacity that fits it; the
/// fewest capacities among equals.
std::vector<uint64_t> blood_least_waste_classes(const std::vector<std::pair<uint64_t, uint64_t>>& sizes,
                                                size_t max_classes);
/// compute_ram_class_counts: how many places of each capacity a layer gets.
std::vector<size_t> blood_compute_ram_class_counts(const std::vector<uint64_t>& class_caps,
                                                   const std::vector<uint64_t>& all_layer_bytes,
                                                   const std::vector<uint64_t>& off_gpu_bytes,
                                                   const std::vector<uint64_t>& held_bytes);
/// tiered_class_span_bytes: the bytes of those places.
uint64_t blood_tiered_class_span_bytes(const std::vector<uint64_t>& class_caps,
                                       const std::vector<uint64_t>& all_layer_bytes,
                                       const std::vector<uint64_t>& off_gpu_bytes,
                                       const std::vector<uint64_t>& held_bytes, bool want_spare);
/// plan_ram_class_slots: the places themselves (the largest held experts take the widest ones).
RamClassPlan blood_plan_ram_class_slots(const std::vector<uint64_t>& class_caps,
                                        const std::vector<uint64_t>& all_layer_bytes,
                                        const std::vector<uint64_t>& off_gpu_bytes,
                                        const std::vector<uint64_t>& held_bytes, bool want_spare);
/// pick_tightest_place: the index in `places` of the smallest capacity (caps_table[place]) that holds
/// `need_bytes`, the first among equals; places.size() when none does.
size_t blood_pick_tightest_place(const std::vector<int32_t>& places, uint64_t need_bytes,
                                 const std::vector<uint64_t>& caps_table);
/// pick_fitting_victim: the least recently used pinned expert (idx[e] >= 0) whose place
/// (caps_table[idx[e]]) holds `need_bytes`, not in `busy`; the tightest place among equals, then the
/// lowest id. -1 when none.
int blood_pick_fitting_victim(const std::vector<int32_t>& idx, const std::vector<uint64_t>& used,
                              const std::vector<int32_t>& busy, uint64_t need_bytes,
                              const std::vector<uint64_t>& caps_table);

/// How many times the Blood RAM policy ran.
uint64_t call_count();

}  // namespace basalt::core::m230