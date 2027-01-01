// M324: Blood-backed tokenizer merges.txt line parsing + byte-alphabet unspell + by_bytes vocabulary
// lookup, feeding the M316 merge-table plan. Ports the pure host-state work of Tokenizer::load's
// merges.txt section that M316 deliberately left in C++ (src/program/tokenizer/bpe.cpp:496-554): the line
// splitting (first space = pair separator, a second space = bad pair, trailing CR trimmed for CRLF), the
// byte-alphabet unspell of the left / right pieces (the from_cp[324] alphabet), the merged piece
// (unspelled left ++ unspelled right), and the by_bytes StringIdMap lookups (pure-token-wins collision
// resolution) that turn those byte strings into the left / right / result token ids (li, ri, mi) with the
// vocabulary-membership checks. C keeps feeding it: reading merges.txt / vocab.json off the pack, the
// raw_ vocab construction (M317 or stock), writing the ranks into m316_ranks, and the M316 table plan.
//
// Opt-in: BLOOD_M324_MERGES_PARSE=1 (compile macro AND runtime env, both exactly 1; default dark). A Blood
// error, a native trap inside the DLL, or a missing DLL fails closed to the stock C++ merges parsing. The
// first-use DLL load is synchronized (std::call_once) and typed.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m324 {

enum class Status { Ok, Disabled, Unsupported, DllFail, ThreadFail, Trap, BloodErr, BadPlan, Exc };
Status last_status();

// One vocab entry handed to Blood: its id, its raw (unspelled) bytes in the vocab_raw buffer, and whether
// it is a pure byte-alphabet entry (have == 2 in bpe.cpp terms; a pure token wins a bytes collision).
struct VocabEntry {
    uint64_t id = 0;
    uint64_t raw_off = 0;
    uint64_t raw_len = 0;
    uint64_t pure = 0;
};

// One merge line's resolved token ids (rank order), exactly the m316::RankIn shape M316 consumes.
struct RankOut {
    uint64_t li = 0;
    uint64_t ri = 0;
    uint64_t mi = 0;
};

struct Result {
    bool ok = false;
    uint64_t code = 0;
    uint64_t n_merges = 0;   // the stock newline-based count
    uint64_t n_ranks = 0;    // the parsed merge lines
    uint64_t bad_rank = 0;   // the rank that failed a membership check (all-ones = none)
    std::vector<RankOut> ranks;
};

// Parse merges_txt against the vocab: Blood splits the lines, unspells through the byte alphabet, looks
// up li / ri / mi in the by_bytes map (pure-wins), and returns the ranks + the membership failures.
bool merges_parse_plan(const std::vector<VocabEntry>& vocab, const std::string& vocab_raw,
                       const std::string& merges_txt, Result& r);

// Runtime opt-in gate: reads BLOOD_M324_MERGES_PARSE on every call (not a one-shot static).
bool blood_enabled();

// Success-only counter: incremented only when the Blood plan was consumed (ok).
std::uint64_t m324_calls();
// Count only after the actual stock canonical-byte validator accepted the rank plan.
void consumed();
void rejected();

}  // namespace basalt::core::m324