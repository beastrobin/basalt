// src/core/m204_blood_json.cpp - the M204 model-meta JSON Blood ABI bridge. Loads blood_m193.dll
// once, runs the pure Blood m204_parse_json export over the meta text, and marshals the flat
// recursive type tree back into a stock `Json` (applying the parse_json `keep` filter to the
// top-level object members there, as the stock parser does). The stock parse_json consumes it under
// BLOOD_M204_BLOOD_JSON=1; a missing DLL is fatal (fail closed), never a silent fallback.
#include "basalt/core/m204_blood_json.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

using basalt::core::Json;

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace {
typedef uint64_t (*M204Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M204Fn g_m204 = nullptr;
std::atomic<uint64_t> g_m204_calls{0};
bool g_m204_tried = false;

bool m204_load(std::string& err) {
    if (g_m204 != nullptr) return true;
    if (g_m204_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m204_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M204_BLOOD_JSON=1 but blood_m193.dll did not load"; return false; }
    g_m204 = (M204Fn)GetProcAddress(h, "m204_parse_json");
    if (g_m204 == nullptr) { err = "blood_m193.dll is missing m204_parse_json"; return false; }
    return true;
}

// A cursor over the Blood flat type tree.
struct Marsh {
    const uint8_t* buf;
    size_t n;
    size_t cur = 0;
};

bool rd_u64(Marsh& m, uint64_t& v) {
    if (m.cur + 8 > m.n) return false;
    memcpy(&v, m.buf + m.cur, 8);
    m.cur += 8;
    return true;
}
bool rd_bytes(Marsh& m, const uint8_t*& p, size_t len) {
    if (m.cur + len > m.n) return false;
    p = m.buf + m.cur;
    m.cur += len;
    return true;
}

// Rebuild a stock Json from the flat tree. `depth` is the node's nesting depth (the root is 0);
// the keep filter applies to the top-level object's members, exactly as the stock parser's
// `if (depth || !keep || keep(key))` does.
bool marshal(Marsh& m, Json& out, int depth, const std::function<bool(const std::string&)>& keep) {
    uint64_t tag = 0;
    if (!rd_u64(m, tag)) return false;
    switch (tag) {
        case 0:
            out.type = Json::Type::Null;
            return true;
        case 1: {
            uint64_t b = 0;
            if (!rd_u64(m, b)) return false;
            out.type = Json::Type::Bool;
            out.b = (b != 0);
            return true;
        }
        case 2: {
            uint64_t neg = 0, u = 0;
            if (!rd_u64(m, neg) || !rd_u64(m, u)) return false;
            out.type = Json::Type::Int;
            out.neg = (neg != 0);
            out.u = u;
            return true;
        }
        case 3: {
            uint64_t bits = 0;
            if (!rd_u64(m, bits)) return false;
            double d = 0;
            memcpy(&d, &bits, 8);
            out.type = Json::Type::Float;
            out.f = d;
            return true;
        }
        case 4: {
            uint64_t len = 0;
            const uint8_t* p = nullptr;
            if (!rd_u64(m, len) || !rd_bytes(m, p, (size_t) len)) return false;
            out.type = Json::Type::String;
            out.s.assign((const char*) p, (size_t) len);
            return true;
        }
        case 5: {
            uint64_t count = 0;
            if (!rd_u64(m, count)) return false;
            out.type = Json::Type::Array;
            out.count = count;
            const uint64_t kept = count < Json::kJsonArrayKeep ? count : Json::kJsonArrayKeep;
            out.items.reserve((size_t) kept);
            for (uint64_t i = 0; i < kept; ++i) {
                Json it;
                if (!marshal(m, it, depth + 1, keep)) return false;
                out.items.push_back(std::move(it));
            }
            return true;
        }
        case 6: {
            uint64_t mc = 0;
            if (!rd_u64(m, mc)) return false;
            out.type = Json::Type::Object;
            for (uint64_t i = 0; i < mc; ++i) {
                uint64_t kl = 0;
                const uint8_t* kp = nullptr;
                if (!rd_u64(m, kl) || !rd_bytes(m, kp, (size_t) kl)) return false;
                std::string key((const char*) kp, (size_t) kl);
                Json child;
                if (!marshal(m, child, depth + 1, keep)) return false;
                if (depth == 0 && keep && !keep(key)) continue;  // top-level keep filter
                out.members[std::move(key)] = std::move(child);
            }
            return true;
        }
        default:
            return false;
    }
}
}  // namespace

namespace basalt::core::m204 {

bool blood_json_enabled() {
    const char* e = std::getenv("BLOOD_M204_BLOOD_JSON");
    return e != nullptr && std::string(e) == "1";
}

bool blood_parse_json(const char* text, size_t n, Json& out, std::string& err,
                      const std::function<bool(const std::string&)>& keep) {
    if (!m204_load(err)) return false;
    // the flat tree carries tags + lengths + the kept array items, so it can exceed the source;
    // size it generously.
    const size_t out_sz = n * 6 + (4 << 20);
    std::vector<uint8_t> outbuf(out_sz, 0);
    std::vector<uint8_t> errbuf(512, 0);
    g_m204_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m204((const uint8_t*) text, n, outbuf.data(), outbuf.size(), errbuf.data(),
                               errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood json parse failed";
        return false;
    }
    Marsh m{outbuf.data(), outbuf.size(), 0};
    Json parsed;
    if (!marshal(m, parsed, 0, keep)) {
        err = "json: blood type-tree marshal error";
        return false;
    }
    out = std::move(parsed);
    return true;
}

uint64_t call_count() { return g_m204_calls.load(std::memory_order_relaxed); }

}  // namespace basalt::core::m204

#else
namespace basalt::core::m204 {
bool blood_json_enabled() { return false; }
bool blood_parse_json(const char*, size_t, Json&, std::string& err,
                      const std::function<bool(const std::string&)>&) {
    err = "BLOOD_M204_BLOOD_JSON=1 but this build has no blood_m193.dll";
    return false;
}
uint64_t call_count() { return 0; }
}  // namespace basalt::core::m204
#endif