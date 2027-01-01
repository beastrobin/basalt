// M317: Blood-backed vocab.json entry -> raw bytes (byte-alphabet unspell) + pure / special / max_id planning.
// The pure-integer byte-level core of Tokenizer::load's vocab.json section (src/program/tokenizer/bpe.cpp
// :297-362): the GPT-2 byte-alphabet unspell (a printable byte 33-126 / 161-172 / 174-255 stands for itself,
// the others for U+0100 upward in byte order, reversed back to bytes), the pure / impure classification, and the
// per-entry raw / have / special / max_id planning. C keeps the JSON tokenizing (json::Scan over vocab_json into
// (key, id) pairs, the types_json integer array) and the raw_ / special_ / have / literal-set writes (including
// the dynamic growth and the trim to max_id+1, and the by_bytes StringIdMap that M316's merges lookups
// consume).
//
// Opt-in: BLOOD_M317_VOCAB_UNSPELL=1 (compile macro AND runtime env, both exactly 1; default dark). A Blood
// error, a native trap inside the DLL, or a missing DLL fails closed to the stock vocab construction. The
// first-use DLL load is synchronized (std::call_once) and typed.
#pragma once

#include <cstdint>
#include "basalt/core/tokenizer_blood_abi.hpp"
#include <string>
#include <vector>

namespace basalt::core::m317 {
using tokenizer_blood::Status;

// One vocab.json entry as C hands it to Blood: the key bytes (a range into the text buffer), the token id and
// the token type (types[uid], or -1 when the id is outside types).
struct EntryIn {
    uint64_t key_off = 0;
    uint64_t key_len = 0;
    uint64_t id = 0;
    uint64_t ty = 0;   // 0 / -1-as-u64 for "no type"
};

// One entry's planned raw bytes + classification.
struct EntryPlan {
    uint64_t pure = 0;     // 1: every code point in the byte alphabet (have=2), 0: impure (have=1)
    uint64_t special = 0;  // 1: a type 3 / 4 added token (keeps its literal key text)
    std::vector<uint8_t> raw;
};

struct Result {
    bool ok = false;
    bool consumed = false;
    uint64_t code = 0;
    uint64_t n_entries = 0;
    uint64_t max_id = 0;   // ~0 (i.e. -1) for an empty vocabulary
    std::vector<EntryPlan> entries;
};

// Plan the vocab table: the concatenated key text buffer, the per-entry (key range / id / type).
bool vocab_unspell_plan(const std::string& text, const std::vector<EntryIn>& entries, Result& r);

// Runtime opt-in gate: reads BLOOD_M317_VOCAB_UNSPELL on every call (not a one-shot static).
bool blood_enabled();
Status last_status();
void mark_consumed(Result& r);

// Success-only counter: incremented only when the Blood plan was consumed (ok).
std::uint64_t m317_calls();

}  // namespace basalt::core::m317