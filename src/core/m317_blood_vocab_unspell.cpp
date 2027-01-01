// src/core/m317_blood_vocab_unspell.cpp - the M317 vocab.json byte-alphabet unspell Blood ABI bridge. Loads
// blood_m193.dll once (std::call_once, thread-safe, typed), packs the concatenated key text buffer and the
// per-entry (key range / id / type) into the flat in buffer the pure Blood m317_vocab_unspell export expects,
// allocates the out buffer (header + per-entry plan + the raw-byte region), and hands back max_id and each
// entry's unspelled (or literal, for a special token) raw bytes plus its pure / special classification. The
// stock src/program/tokenizer/bpe.cpp Tokenizer::load vocab section consumes it under
// BLOOD_M317_VOCAB_UNSPELL=1; C keeps the json::Scan tokenizing, the types_json array and the raw_ / special_ /
// have / literal-set writes. A missing DLL, a Blood error or a native trap inside the DLL fails closed to the
// stock vocab construction. Success-only.
#include "basalt/core/m317_blood_vocab_unspell.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {
void wr_u64(uint8_t* b, size_t off, uint64_t v) { memcpy(b + off, &v, 8); }
uint64_t rd_u64(const uint8_t* b, size_t off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }

std::atomic<uint64_t> g_m317_calls{0};
#ifdef _WIN32
typedef uint64_t (*M317Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M317Fn g_m317 = nullptr;
std::once_flag g_m317_once;

void m317_load_once() {
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) return;
    g_m317 = (M317Fn) GetProcAddress(h, "m317_vocab_unspell");
}

uint64_t m317_call_raw(M317Fn fn, const uint8_t* in, size_t in_n, uint8_t* out, size_t out_n,
                       uint8_t* err, size_t err_n) {
    __try {
        return fn(in, in_n, out, out_n, err, err_n);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return 0xFFFFFFFFFFFFFFFFull;
    }
}

bool m317_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
    std::call_once(g_m317_once, m317_load_once);
    if (g_m317 == nullptr) return false;
    std::vector<uint8_t> errbuf(512, 0);
    const uint64_t rc = m317_call_raw(g_m317, in.data(), in.size(), out.data(), out.size(),
                                      errbuf.data(), errbuf.size());
    if (rc != 0) return false;
    g_m317_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}
#endif
}  // namespace

namespace basalt::core::m317 {

std::uint64_t m317_calls() { return g_m317_calls.load(std::memory_order_relaxed); }

bool blood_enabled() {
    const char* e = std::getenv("BLOOD_M317_VOCAB_UNSPELL");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

bool vocab_unspell_plan(const std::string& text, const std::vector<EntryIn>& entries, Result& r) {
#ifdef _WIN32
    const size_t n = entries.size();
    const size_t text_len = text.size();
    // Worst-case unspelled output: each key byte contributes at most 4 raw bytes (a 4-byte code point via
    // put_utf8), so the raw region is sum(key_len) * 4 plus slack.
    size_t key_total = 0;
    for (size_t i = 0; i < n; ++i) key_total += entries[i].key_len;
    const size_t raw_region = key_total * 4 + 64;
    // in[]: header (16) + per-entry (n * 32) + text (text_len).
    std::vector<uint8_t> inbuf(16 + n * 32 + text_len, 0);
    wr_u64(inbuf.data(), 0, n);
    wr_u64(inbuf.data(), 8, text_len);
    for (size_t i = 0; i < n; ++i) {
        const size_t b = 16 + i * 32;
        wr_u64(inbuf.data(), b, entries[i].key_off);
        wr_u64(inbuf.data(), b + 8, entries[i].key_len);
        wr_u64(inbuf.data(), b + 16, entries[i].id);
        wr_u64(inbuf.data(), b + 24, entries[i].ty);
    }
    if (text_len > 0) memcpy(inbuf.data() + 16 + n * 32, text.data(), text_len);
    // out[]: header (32) + per-entry plan (n * 32) + raw region.
    std::vector<uint8_t> outbuf(32 + n * 32 + raw_region, 0);
    if (!m317_run(inbuf, outbuf)) return false;
    r.ok = true;
    r.code = rd_u64(outbuf.data(), 0);
    r.n_entries = rd_u64(outbuf.data(), 8);
    r.max_id = rd_u64(outbuf.data(), 16);
    const size_t plan_base = 32;
    const size_t raw_base = plan_base + n * 32;
    r.entries.clear();
    r.entries.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t b = plan_base + i * 32;
        const uint64_t raw_off = rd_u64(outbuf.data(), b);
        const uint64_t raw_len = rd_u64(outbuf.data(), b + 8);
        r.entries[i].pure = rd_u64(outbuf.data(), b + 16);
        r.entries[i].special = rd_u64(outbuf.data(), b + 24);
        r.entries[i].raw.assign(outbuf.data() + raw_base + raw_off,
                                outbuf.data() + raw_base + raw_off + raw_len);
    }
    return true;
#else
    (void) text;
    (void) entries;
    (void) r;
    return false;
#endif
}

}  // namespace basalt::core::m317