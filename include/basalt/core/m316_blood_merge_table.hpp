// M316: Blood-backed tokenizer merges.txt -> open-addressed merge table load planning. The pure-integer
// table-construction planning of Tokenizer::load's merges.txt section (src/program/tokenizer/bpe.cpp:412-476):
// size the open-addressed merge table (cap = 1024 rounded up to a power of two >= n_merges*2, mask = cap-1),
// and per merge line in rank order compute the pair key (li << 32) | ri, the home slot
// ((key * 0x9E3779B97F4A7C15) >> 24) & mask, and the linear-probe placement (a repeated pair keeps its last
// rank). C keeps the text/table parsing that feeds it (line splitting, unspell through the byte alphabet, the
// by_bytes StringIdMap id lookups, the n_merges newline count) and writes merges_[slot] = {key, rank, result}
// from the plan. The occupancy table lives in the caller's out buffer, so a real vocabulary's table never
// touches the Blood stack.
//
// Opt-in: BLOOD_M316_MERGE_TABLE=1 (compile macro AND runtime env, both exactly 1; default dark). A Blood
// error, a native trap inside the DLL, or a missing DLL fails closed to the stock table construction. The
// first-use DLL load is synchronized (std::call_once) and typed.
#pragma once

#include <cstdint>
#include "basalt/core/tokenizer_blood_abi.hpp"
#include <vector>

namespace basalt::core::m316 {
using tokenizer_blood::Status;

// One merge line's resolved token ids (rank order).
struct RankIn {
    int64_t li = 0;     // left token id (by_bytes.find of the unspelled left piece)
    int64_t ri = 0;     // right token id
    int64_t mi = 0;     // result token id (the merged pair's token)
};

// One merge line's planned placement.
struct RankPlan {
    uint64_t slot = 0;    // the open-addressed slot Blood placed it in
    uint64_t key = 0;     // pair_key(li, ri) = (li << 32) | ri
    uint64_t rank = 0;    // the line's rank (0-based)
    uint64_t result = 0;  // mi
};

struct Result {
    bool ok = false;
    bool consumed = false;
    uint64_t code = 0;
    uint64_t cap = 0;   // the table size (power of two >= n_merges*2, min 1024)
    uint64_t mask = 0;  // cap - 1
    std::vector<RankPlan> ranks;
};

// Plan the merge table: n_merges (the stock newline-based count for cap sizing) and the per-rank resolved ids.
bool merge_table_plan(uint64_t n_merges, const std::vector<RankIn>& ranks, Result& r);

// Runtime opt-in gate: reads BLOOD_M316_MERGE_TABLE on every call (not a one-shot static).
bool blood_enabled();
Status last_status();
void mark_consumed(Result& r);

// Success-only counter: incremented only when the Blood plan was consumed (ok).
std::uint64_t m316_calls();

}  // namespace basalt::core::m316