#pragma once
// Exact Flash-Next NVFP4-DQ8 approved metadata cohort; no filesystem paths or weight digests.
// Hashes bind only the bounded metadata/tokenizer/index ranges, not tensor contents.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
namespace basalt::flash_profile {
inline constexpr uint64_t GiB=1ull<<30, pack_bytes=132367747589ull, experts_bytes=67948118016ull;
inline constexpr uint64_t host_floor=64*GiB, physical_start=144*GiB, card_start=90*GiB, card_floor=16*GiB;
inline constexpr int context=2048, cap=64, slots=12288, all_experts=24576, prefill=1024, reserve_mib=16384, vocab=248320;
inline constexpr const char* profile="flashnext-dq8-2048-v1";
struct Part { const char* name; uint64_t offset, size; const char* digest; };
inline constexpr Part parts[] = {
    {"header", 0ull, 65536ull, "49cba263f5e1ae43e7e42041cffc7c307ef95386e53d01716e75c2184c164726"},
    {"meta", 132359651328ull, 8096261ull, "e2dfc9b63c86e678dea6837cd07746f3bf0cb2eeb13d9b64ade315e8a3eea476"},
    {"experts.layout", 69510103040ull, 1506ull, "d235deba3304a90659cf748d429d6e641259c19ac4781a7ec69900464bef98d7"},
    {"dense.index", 1558183936ull, 93552ull, "07c7eddb0414b9efc540fac14e403cfb8b78f5ebde5aeb92ca9f65d99ebe569b"},
    {"tokenizer/tokenizer.json", 10485760ull, 531ull, "47f715795cdd20c65e7c6198a58d8a9b70618e210d4f1368fcb3705abf062aa0"},
    {"tokenizer/chat_template.jinja", 2097152ull, 8952ull, "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"},
    {"tokenizer/vocab.json", 12582912ull, 5737005ull, "4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4"},
    {"tokenizer/merges.txt", 4194304ull, 3353258ull, "4ba698529766c7a2f5052083ea10cdf2485577f5237a332ee291054eb11e3332"},
    {"tokenizer/token_type.json", 8388608ull, 744960ull, "5088c8c298fc06af8382ddb3b76c888703ac2634e82263b97eedcc2ad202738b"},
};
inline constexpr size_t part_count=sizeof(parts)/sizeof(parts[0]);
// From src/program/community_row.cpp; shared frontend/native exact-byte digest.
inline std::string sha256_hex(const std::string& data) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string m = data;
    m += (char) 0x80;
    while (m.size() % 64 != 56) m += (char) 0;
    const uint64_t bits = (uint64_t) data.size() * 8;
    for (int i = 7; i >= 0; --i) m += (char) ((bits >> (8 * i)) & 0xff);
    const auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    for (size_t off = 0; off < m.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t) (unsigned char) m[off + 4 * i] << 24) | ((uint32_t) (unsigned char) m[off + 4 * i + 1] << 16) |
                   ((uint32_t) (unsigned char) m[off + 4 * i + 2] << 8) | (uint32_t) (unsigned char) m[off + 4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t v[8];
        std::copy(h, h + 8, v);
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
            const uint32_t t1 = v[7] + s1 + ((v[4] & v[5]) ^ (~v[4] & v[6])) + K[i] + w[i];
            const uint32_t s0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
            const uint32_t t2 = s0 + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            std::copy_backward(v, v + 7, v + 8);
            v[4] += t1;
            v[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    }
    std::string out;
    char b[16];
    for (uint32_t x : h) {
        std::snprintf(b, sizeof b, "%08x", (unsigned) x);
        out += b;
    }
    return out;
}
inline bool match(size_t i, const char* p, size_t n) {
    if(i>=part_count || !p || n!=parts[i].size) return false;
    try { return sha256_hex(std::string(p,n))==parts[i].digest; } catch(...) {return false;}
}
inline bool add(uint64_t& n,uint64_t x) {
    if(x>std::numeric_limits<uint64_t>::max()-n)return false;
    n+=x;return true;
}
inline bool rooms(uint64_t physical,uint64_t commit,uint64_t card,uint64_t host_need,uint64_t gpu_need) {
    if(physical<physical_start || card<card_start || card<card_floor || !commit || commit==~uint64_t{0})return false;
    const uint64_t reserved_host=std::max(host_need,experts_bytes+8*GiB);
    uint64_t phys=reserved_host,comm=reserved_host,gpu=gpu_need;
    if(!add(phys,host_floor)||!add(comm,host_floor)||!add(comm,std::max(gpu_need,card-card_floor))||!add(gpu,card_floor))return false;
    return physical>=phys && commit>=comm && card>=gpu;
}
// Launch-time operator approval only. Not security attestation: an actual fresh stock
// planner is independently consumed by the worker before any model allocation.
inline bool approval(std::string& proof) {
    try {
        const char* p=std::getenv("BLOOD_FLASHNEXT_REAL_PROFILE");
        const char* j=std::getenv("BLOOD_FLASHNEXT_STOCK_PLAN_JSON");
        const char* d=std::getenv("BLOOD_FLASHNEXT_STOCK_PLAN_SHA256");
        if(!p || std::string_view(p)!=profile || !j || !d)return false;
        const size_t n=std::strlen(j);
        if(!n || n>16384 || std::strlen(d)!=64)return false;
        proof.assign(j,n);
        return sha256_hex(proof)==d;
    } catch(...) {return false;}
}
}
