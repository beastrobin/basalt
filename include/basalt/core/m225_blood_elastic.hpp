#pragma once
// M225: the ElasticArray's host resize / growth / trim / reservation policy in pure Blood
// (blood_m193.dll m225_elastic_policy), consumed by the stock ElasticArray under
// BLOOD_M225_ELASTIC_POLICY=1. Blood is the decision-maker for the reservation an open lays down (the
// bytes rounded up to the granule, the step), the span a grow maps (rounded up to the step, capped by
// the reservation), the growth a grow needs beyond what is backed, the bytes a trim can reclaim (the
// whole exclusive extents past the kept range), the trim's decision (how many extents come off the
// back, where backed_ lands) and the ensure chunking (the per-extent cap, the page count, the fresh
// bytes). C keeps the irreplaceable VMM reserve / map / unmap / create, the cudaMalloc, the device
// synchronize, the page handles and the extents_ vector.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m225 {

/// True when BLOOD_M225_ELASTIC_POLICY=1. Default off keeps the stock C++ policy.
bool blood_elastic_enabled();

struct OpenReservation { uint64_t res = 0, step = 0; bool ok = false; };
struct TrimPolicy { uint64_t n_trim = 0, new_backed = 0; };
struct EnsureChunk { uint64_t max_chunk = 0, chunk_cap = 0, pages = 0, fresh = 0; };
struct Extent { uint64_t off = 0, bytes = 0, exclusive = 0; };   // exclusive: the page is this array's alone (use_count 1)

/// open_reservation: the bytes rounded up to the granule and the step (granules x step_granules); ok
/// when a granule is given and the bytes leave room to round up.
OpenReservation blood_open_reservation(uint64_t bytes, uint64_t granule, uint64_t step_granules);
/// span: the bytes a grow maps (rounded up to the step, capped by the reservation); 0 for a plain
/// array, no base, no granule / step, no bytes, or bytes past the reservation.
uint64_t blood_span(uint64_t bytes, uint64_t reserved, uint64_t gran, uint64_t step, bool has_base, bool plain);
/// growth: the span a grow needs beyond what is backed.
uint64_t blood_growth(uint64_t bytes, uint64_t backed, uint64_t reserved, uint64_t gran, uint64_t step,
                      bool has_base, bool plain);
/// reclaimable: the whole exclusive extents past the kept range `bytes` (from the back, while the
/// extent lies past it and its page is exclusive).
uint64_t blood_reclaimable(uint64_t n, uint64_t bytes, bool unusable, bool plain, bool has_base,
                           const std::vector<Extent>& extents);
/// trim_policy: how many extents come off the back (those whose offset lies past `bytes`) and where
/// backed_ lands (the last kept extent's end, 0 when every extent came off).
TrimPolicy blood_trim_policy(uint64_t n, uint64_t bytes, uint64_t backed, bool unusable, bool plain,
                             bool has_base, const std::vector<Extent>& extents);
/// ensure_chunk: the per-extent cap, the chunk cap (the granule with a reservoir or shareable, else the
/// 8 MiB cap rounded to the step), the page count and the fresh bytes a grow of `n` needs from the
/// device (0 for host VMM, else the pages past the reservoir's free ones x the granule, or n).
EnsureChunk blood_ensure_chunk(uint64_t n, uint64_t gran, uint64_t step, bool has_reservoir, bool shareable,
                               bool host_vmm, uint64_t free_pages);

/// How many times the Blood elastic policy ran.
uint64_t call_count();

}  // namespace basalt::core::m225