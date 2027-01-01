#pragma once
// M220: the KV pool's host admission / ownership / capacity-boundary policy in pure Blood
// (blood_m193.dll m220_kv_admission), consumed by the stock KV pool / reservoir code under
// BLOOD_M220_KV_ADMISSION=1. Blood is the decision-maker for the reservoir's page admission (hold:
// the pages a floor needs and how many it lacks; take: a free page or a new one; give: kept under the
// floor or released over it), the pooled session's slot admission (back: the bytes each cache wants,
// the growth the pool must take, whether the pool has the room; trim: the bytes given back) and the
// floor hold's room / admission. C keeps the irreplaceable GPU allocation / IO (the reservoir's VMM
// page create / release, the caches' VMM maps, the pool's take / give reservation, the free-page
// handles, the ElasticArray growth arithmetic).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m220 {

/// True when BLOOD_M220_KV_ADMISSION=1. Default off keeps the stock C++ admission policy.
bool blood_kv_admission_enabled();

struct ReservoirHold { uint64_t pages = 0, lack = 0, new_floor = 0; bool ok = false; };
struct ReservoirTake { bool create = false; uint64_t new_owned = 0; };
struct ReservoirGive { bool keep = false; uint64_t new_owned = 0; };
struct BackAdmit {
    uint64_t grow = 0;
    bool rejected = false;
    std::vector<uint64_t> want_bytes;   // per array: the bytes it wants for `positions`
};
struct HoldRoom { uint64_t room = 0; bool admitted = false; };

/// reservoir hold: the pages a floor of `bytes` needs at `granule`, how many it lacks over `owned`,
/// the new floor and whether the hold is allowed (the floor not already held, a granule and bytes given).
ReservoirHold blood_reservoir_hold(uint64_t bytes, uint64_t granule, uint64_t owned, uint64_t floor);
/// reservoir take: a free page (the latest given first) or a new one (`create`), and the new owned count.
ReservoirTake blood_reservoir_take(uint64_t free_count, uint64_t owned);
/// reservoir give: kept under the floor (`keep`, a free page) or released over it, and the new owned count.
ReservoirGive blood_reservoir_give(uint64_t owned, uint64_t floor);
/// pooled back admission: the bytes each cache wants for `positions` (want_bytes), the growth the pool
/// must take (`grow`, the unmapped bytes beside it when backing from nothing) and whether the pool has
/// the room (`rejected`). `growth[i]` is the ElasticArray growth the caller computed for want_bytes[i].
BackAdmit blood_back_admit(int64_t backed, int64_t positions, uint64_t unmapped, uint64_t pool_free,
                           const std::vector<uint64_t>& per_cell, const std::vector<uint64_t>& fixed,
                           const std::vector<uint64_t>& capacity, const std::vector<uint64_t>& growth,
                           const std::vector<uint8_t>& host_vmm);
/// pooled trim: the bytes given back to the pool (the freed bytes plus the unmapped bytes when trimming to nothing).
uint64_t blood_trim_give(uint64_t freed, int64_t positions, uint64_t unmapped);
/// hold_kv_floor room / admission: the room a floor may take (the pool budget or the card's free less
/// what the start still places, the reservoir's owned pages counted in) and whether the floor fits it.
HoldRoom blood_hold_room(uint64_t floor_bytes, uint64_t budget, uint64_t free, uint64_t reservoir_owned,
                         uint64_t after);

/// How many times the Blood admission policy ran.
uint64_t call_count();

}  // namespace basalt::core::m220