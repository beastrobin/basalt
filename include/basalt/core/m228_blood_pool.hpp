#pragma once
// M228: the conversation checkpoint pool's slot reclaim / eviction / ownership host policy in pure
// Blood (blood_m193.dll m228_pool_policy), consumed by the stock CheckpointPool under
// BLOOD_M228_POOL_POLICY=1. Blood is the decision-maker for which block a take owns (an exactly-sized
// block, a locked one first, else the smallest reserved piece that holds it, locked first, splitting
// off the taken range and leaving the rest as a piece when at least kMinBytes remains), what a give
// coalesces and keeps (joined with the free pieces beside it in its reserved block; a non-reserved
// block kept while fewer than kMaxBlocks are kept beyond the reserved ones, else dropped), the bytes
// release_pooled reclaims, and how many checkpoint states fit the reserved pieces. C keeps the
// irreplaceable operator new / delete, the page pin / unpin, the memset, the blocks / reserved /
// locked / out maps and the mutex.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m228 {

/// True when BLOOD_M228_POOL_POLICY=1. Default off keeps the stock C++ policy.
bool blood_pool_enabled();

/// A pool block as the take / give policy sees it.
struct BlockFull { uint64_t ptr = 0, bytes = 0; bool locked = false, reserved = false; };
/// A pool block as the release / reserved-states policy sees it.
struct BlockLean { uint64_t bytes = 0; bool reserved = false; };

enum TakeAction : uint64_t { kTakeNew = 0, kTakeExact = 1, kTakePiece = 2 };
enum GiveAction : uint64_t { kGiveDrop = 0, kGivePool = 1 };

struct TakeOwnership {
    uint64_t action = kTakeNew;     // kTakeNew / kTakeExact / kTakePiece
    uint64_t block_index = 0;
    uint64_t take_bytes = 0;        // the bytes taken from the piece (kAlign-rounded) or the block
    bool split = false;             // the rest of a reserved piece stays a pool piece
    uint64_t result_ptr = 0;        // the block ptr to return (0 for a fresh allocation)
};
struct GiveCoalesce {
    uint64_t lo = 0, hi = 0;        // the coalesced range (lo .. hi) to keep as one piece
    uint64_t action = kGiveDrop;    // kGivePool / kGiveDrop
    bool reserved_piece = false;
};
struct ReleasePooled { uint64_t reclaim_bytes = 0, n_reclaimed = 0; };

/// take_ownership: which block a take of `bytes` owns and the split.
TakeOwnership blood_take_ownership(uint64_t bytes, uint64_t kMinBytes, uint64_t kAlign,
                                   const std::vector<BlockFull>& blocks);
/// give_coalesce: what a give of `ptr` / `bytes` coalesces and keeps. `in_reserved` / `r_start` /
/// `r_bytes` say whether `ptr` lies in a reserved block [r_start, r_start + r_bytes) (the block it is
/// joined with the free pieces beside it in); a non-reserved block is kept while fewer than kMaxBlocks
/// are kept beyond the reserved ones, else dropped.
GiveCoalesce blood_give_coalesce(uint64_t ptr, uint64_t bytes, bool is_piece, uint64_t kMaxBlocks,
                                 uint64_t kMinBytes, uint64_t kAlign, bool in_reserved, uint64_t r_start,
                                 uint64_t r_bytes, const std::vector<BlockFull>& blocks);
/// release_pooled: the bytes the non-reserved blocks reclaim.
ReleasePooled blood_release_pooled(const std::vector<BlockLean>& blocks);
/// states_in_piece: how many simultaneous allocations of `bytes` fit in one free reserved piece.
uint64_t blood_states_in_piece(uint64_t piece_bytes, uint64_t bytes, uint64_t kMinBytes, uint64_t kAlign);
/// reserved_states: the states the pool's reserved pieces hold.
uint64_t blood_reserved_states(uint64_t bytes, uint64_t kMinBytes, uint64_t kAlign,
                               const std::vector<BlockLean>& blocks);

/// How many times the Blood pool policy ran.
uint64_t call_count();

}  // namespace basalt::core::m228