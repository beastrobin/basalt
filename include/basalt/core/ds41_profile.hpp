#pragma once
// Exact DeepSeek4.1 1214 UD-IQ1_M approved metadata cohort; no filesystem paths or weight digests.
// Hashes bind only the bounded metadata/tokenizer/index ranges, not tensor contents.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
namespace basalt::ds41_profile {
inline constexpr uint64_t GiB=1ull<<30, pack_bytes=259957052610ull, experts_bytes=132214947840ull;
inline constexpr uint64_t router_gguf_offset=140794396672ull,router_gguf_bytes=7589572620ull;
inline constexpr uint64_t one_each=344309760ull, cache_bytes=44071649280ull, host_base=88143298560ull, host_margin=8*GiB;
inline constexpr uint64_t host_floor=64*GiB, physical_start=160*GiB, card_start=90*GiB, card_floor=16*GiB;
inline constexpr int context=2048, cap=64, slots=5120, all_experts=15360, prefill=1024, reserve_mib=16384, vocab=129280;
inline constexpr const char* profile="ds41-1214-iq1m-2048-v1";
struct Part { const char* name; uint64_t offset, size; const char* digest; };
inline constexpr Part parts[] = {
    {"header", 0ull, 65536ull, "6aebcc117a2ac77f58b696d83b4858241979a90e0f4d097f19a048b2067b01b2"},
    {"meta", 259952476160ull, 4576450ull, "1e03dabdc1b526c50dde5df4247f65540cdd9881c51cb287ad1d9832c16a22cf"},
    {"experts.layout", 140792299520ull, 1235ull, "6a23bec4e6cd5f526b5b0035a09b170087776853dc4f91fb3074a96b9a443090"},
    {"dense.index", 8575254528ull, 76610ull, "6743c4f0dc2cd6b6e77c983f3a2340eef1ed6078433828eb12d3c9f4f33e15af"},
    {"tokenizer/tokenizer.json", 8388608ull, 582ull, "f2dd2564efc932af1c394e9d5cc3fc384e4fe7432baedc478db1baa0e4b72990"},
    {"tokenizer/chat_template.jinja", 2097152ull, 19169ull, "0bafd715f47eba5e428028ee0f274e4774c9b15f4aae5bc31195b32c6eeb6b74"},
    {"tokenizer/vocab.json", 10485760ull, 2730577ull, "2f0bf5b31f4aa191d5d0d78291927a4f28c9ceb498a5e345b97e926c4cb99c1a"},
    {"tokenizer/merges.txt", 4194304ull, 1504833ull, "547bace837acea98652eef5669c9b01cee1c73ad1d2a44d6fdce9e6a81c22147"},
    {"tokenizer/token_type.json", 6291456ull, 387840ull, "0a61021438e5ce6041133495f18fc360a6587aea748b17d953f552d2119ba51e"},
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
    const uint64_t reserved_host=std::max(host_need,host_base);
    uint64_t phys=reserved_host,comm=reserved_host,gpu=gpu_need;
    if(!add(phys,host_margin)||!add(comm,host_margin)||!add(phys,host_floor)||!add(comm,host_floor)||!add(comm,std::max(gpu_need,card-card_floor))||!add(gpu,card_floor))return false;
    return physical>=phys && commit>=comm && card>=gpu;
}
inline bool scope_env() {
    auto off=[](const char* name) {const char* v=std::getenv(name);return !v||!*v||std::string_view(v)=="0";};
    auto one=[](const char* name) {const char* v=std::getenv(name);return !v||!*v||std::string_view(v)=="1"||std::string_view(v)=="0";};
    auto exact=[](const char* name,std::string_view value) {const char* v=std::getenv(name);return !v||!*v||std::string_view(v)==value;};
    return off("BLOOD_M139_SHARED_ENGINE")&&off("BLOOD_M174_BLOOD_SCHED")&&off("BLOOD_M298_TIER_PLAN")&&off("BLOOD_M236_TIER_BUDGET")&&
        off("BLOOD_M245_SLOT_CAPACITY")&&off("BLOOD_M247_TIER_REST")&&off("BLOOD_SOL_PLATFORM_MEMORY")&&
        off("BLOOD_MF35_DEEPSEEK41_SESSION_HOST_ORCHESTRATION")&&off("BLOOD_MF28_DEEPSEEK41_PREFILL_SCHEDULING")&&
        off("BLOOD_MF5_DEEPSEEK41_PACK")&&off("BLOOD_M249_CTX_POLICY")&&
        off("BLOOD_MF21_DEEPSEEK41_SESSION_LIFECYCLE")&&off("BLOOD_M204_BLOOD_JSON")&&
        off("BLOOD_M175_NATIVE_PACKREAD")&&off("BLOOD_M191_PREFLIGHT")&&off("BLOOD_GLM_CHAT_BOUNDED")&&off("BLOOD_BB88_SPEC_MODE")&&off("BLOOD_BB88_ADAPTIVE")&&
        off("BLOOD_BB88_SPEC_WIDTH")&&off("BLOOD_BB88_GENERIC_DRAFT")&&off("BLOOD_BB88_PREFILL_MODE")&&
        off("BLOOD_M119_PREFILL_STOCK")&&off("BLOOD_M120_PREFIX_REUSE")&&off("BLOOD_BB88_VRAM_ELASTIC")&&
        one("BLOOD_M164_BATCH")&&one("BLOOD_M170_TENSOR_BATCH")&&
        exact("BLOOD_M89_EXPERT_CACHE","5120")&&exact("BLOOD_BB88_VRAM_RESERVE_MIB","16384");
}
// Planner-only authorization is separate: no prior plan (no circular gate),
// cannot authorize native model admission, which still requires approval().
inline bool plan_only_auth() {
    const char* a=std::getenv("BLOOD_DS41_PLAN_ONLY_AUTH");
    const char* p=std::getenv("BLOOD_DS41_PLAN_ONLY_PROFILE");
    const char* h=std::getenv("BLOOD_DS41_PLAN_ONLY_PACK_HEADER_SHA256");
    return a&&std::string_view(a)=="1"&&p&&std::string_view(p)==profile&&h&&
        std::string_view(h)==parts[0].digest&&scope_env();
}
// Launch-time operator approval only. Not security attestation: an actual fresh stock
// planner is independently consumed by the worker before any model allocation.
inline bool approval(std::string& proof) {
    try {
        const char* p=std::getenv("BLOOD_DS41_REAL_PROFILE");
        const char* j=std::getenv("BLOOD_DS41_STOCK_PLAN_JSON");
        const char* d=std::getenv("BLOOD_DS41_STOCK_PLAN_SHA256");
        const char* pack=std::getenv("BLOOD_DS41_STOCK_PACK_HEADER_SHA256");
        if(!p || std::string_view(p)!=profile || !j || !d || !pack || std::string_view(pack)!=parts[0].digest)return false;
        const size_t n=std::strlen(j);
        if(!n || n>16384 || std::strlen(d)!=64)return false;
        proof.assign(j,n);
        return sha256_hex(proof)==d;
    } catch(...) {return false;}
}
}
