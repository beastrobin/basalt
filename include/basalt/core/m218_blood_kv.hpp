#pragma once
// M218: the KV cache floor capacity / allocation policy in pure Blood (blood_m193.dll
// m218_kv_floor), consumed by the stock KV floor code under BLOOD_M218_KV_FLOOR=1. The Blood policy
// does the --kv-pool value parse (on / full / a token count with a k or M suffix), the KV a floor
// holds (kv_floor_size), the first-conversation adjustment (KvFloorPlan::bytes), the largest floor
// that fits a room (KvFloorPlan::fit, a binary search), the room a floor may take (kv_floor_room)
// and the refusal (kv_floor_refusal). The conv(p) page mapping is the model family's; the bridge
// evaluates it into a conv[0..context] table (and a first table) and Blood does the policy. C keeps
// the actual KV pool / VMM allocation; this is the host capacity policy only.
#include "basalt/core/kv_floor.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m218 {

/// True when BLOOD_M218_KV_FLOOR=1. Default off keeps the stock C++ policy.
bool blood_kv_enabled();

/// parse_kv_floor in Blood: "on" -> 0, "full" -> kKvFloorFull, a token count (a plain integer or one
/// with a k or M suffix) -> that count. False + err for anything else (fail closed).
bool blood_kv_parse(const std::string& v, int64_t& floor, std::string& err);

/// KvFloorPlan::bytes in Blood (the floor's KV with the first-conversation adjustment), over the
/// plan's conv[0..context] table (and first table when the plan has one).
uint64_t blood_kv_bytes(const KvFloorPlan& plan, int64_t floor);

/// KvFloorPlan::fit in Blood (the largest floor whose bytes fit `room`, a binary search).
int64_t blood_kv_fit(const KvFloorPlan& plan, uint64_t room);

/// kv_floor_room in Blood: min(budget, free > after ? free - after : 0).
uint64_t blood_kv_room(uint64_t budget, uint64_t free, uint64_t after);

/// kv_floor_refusal in Blood: "" when `floor` fits every card's room; else the refusal (the first
/// card it does not fit, with the numbers, and the largest count of tokens that fits every card).
std::string blood_kv_refusal(int64_t floor, const std::vector<KvFloorCard>& cards);

/// How many times the Blood KV floor policy ran.
uint64_t call_count();

}  // namespace basalt::core::m218