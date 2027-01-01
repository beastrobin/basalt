// M324 v3: bounded/versioned tokenizer merge plan, validated before actual consumption.
#include "basalt/core/m324_blood_merges_parse.hpp"
#include <array>
#include <algorithm>
#include <string_view>
#include <atomic>
#include <cstdlib>
#include <cstring>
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
using basalt::core::m324::Status;
std::atomic<uint64_t> g_calls{0};
thread_local Status g_status = Status::Disabled;
bool fail(Status v) { g_status = v; return false; }
#if defined(_WIN32) && defined(BLOOD_M324_MERGES_PARSE) && BLOOD_M324_MERGES_PARSE
using Fn = uint64_t(*)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
struct Api { Fn run{}; uint32_t(*version)(){}; int32_t(*enter)(){}; void(*leave)(){}; int32_t(*trap)(){}; };
const Api& api() noexcept {
    static const Api a = []() noexcept -> Api {
        HMODULE h = LoadLibraryExW(L"blood_m193.dll", nullptr,
                                   LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!h) return {};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h, "m324_merges_parse_plan_v3")),
              reinterpret_cast<uint32_t(*)()>(GetProcAddress(h, "m324_merges_parse_plan_v3_abi")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h, "blood_thread_enter")),
              reinterpret_cast<void(*)()>(GetProcAddress(h, "blood_thread_leave")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h, "blood_last_trap_code"))};
        if (!x.run || !x.version || !x.enter || !x.leave || !x.trap) { FreeLibrary(h); return {}; }
        return x;
    }();
    return a;
}
uint64_t call_raw(Fn f, const uint8_t* in, size_t ni, uint8_t* out, size_t no,
                  uint8_t* err, size_t ne, bool& trap) {
    __try { return f(in, ni, out, no, err, ne); }
    __except(EXCEPTION_EXECUTE_HANDLER) { trap = true; return 1; }
}
uint32_t call_version(uint32_t(*f)(),bool& trap) {
    __try{return f();} __except(EXCEPTION_EXECUTE_HANDLER){trap=true;return 0;}
}
bool run(const uint8_t* in, size_t ni, uint8_t* out, size_t no) {
    const auto& a = api();
    if (!a.run) return fail(Status::DllFail);
    if (a.enter() != 0) return fail(Status::ThreadFail);
    struct Exit { const Api& a; ~Exit() { a.leave(); } } exit{a};
    bool version_trap = false; uint32_t version = 0;
    try { version=call_version(a.version,version_trap); } catch(...) { return fail(Status::Exc); }
    if (version_trap || a.trap()!=0) return fail(Status::Trap);
    if (version!=3) return fail(Status::BadPlan);
    std::array<uint8_t, 512> err{};
    bool trap = false; uint64_t rc = 1;
    try { rc = call_raw(a.run, in, ni, out, no, err.data(), err.size(), trap); }
    catch(...) { return fail(Status::Exc); }
    if (trap || a.trap() != 0) return fail(Status::Trap);
    if (rc != 0) return fail(rc == 2 ? Status::Unsupported : Status::BloodErr);
    return true;
}
#endif
}  // namespace
namespace basalt::core::m324 {
Status last_status() { return g_status; }
void consumed() { g_calls.fetch_add(1,std::memory_order_relaxed); }
void rejected() { g_status=Status::BadPlan; }
uint64_t m324_calls() { return g_calls.load(std::memory_order_relaxed); }
bool blood_enabled() {
#if defined(BLOOD_M324_MERGES_PARSE) && BLOOD_M324_MERGES_PARSE
    const char* e = std::getenv("BLOOD_M324_MERGES_PARSE");
    return e && e[0] == '1' && e[1] == '\0';
#else
    return false;
#endif
}
bool merges_parse_plan(const std::vector<VocabEntry>& vocab, const std::string& vocab_raw,
                       const std::string& merges_txt, Result& r) {
    r = {};
    if (!blood_enabled()) return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_M324_MERGES_PARSE) && BLOOD_M324_MERGES_PARSE
    const uint64_t n_vocab = vocab.size();
    const uint64_t merges_len = merges_txt.size();
    const uint64_t vocab_raw_len = vocab_raw.size();
    // Bounded allocations and input extents.
    if (n_vocab == 0 || n_vocab > 1000000 || merges_len > 16777216 || vocab_raw_len > 134217728)
        return fail(Status::Unsupported);
    for (size_t i=0;i<vocab.size();++i) {
        const auto& v=vocab[i];
        if(v.id>0x7FFFFFFFull || v.pure>1 || v.raw_off>vocab_raw_len || v.raw_len>vocab_raw_len-v.raw_off ||
           (i && v.id<=vocab[i-1].id)) return fail(Status::Unsupported);
    }
    // Refuse malformed UTF-8 even if a hostile DLL claims success; stock remains responsible for
    // its original malformed-input semantics. Valid UTF-8 cannot cross an ASCII line delimiter.
    for(size_t i=0;i<merges_txt.size();) {
        const uint8_t b=(uint8_t)merges_txt[i];
        const unsigned n=b<128?1:b>=194&&b<=223?2:b>=224&&b<=239?3:b>=240&&b<=244?4:0;
        if(!n||n>merges_txt.size()-i)return fail(Status::Unsupported);
        uint32_t cp=n==1?b:n==2?b&31:n==3?b&15:b&7;
        for(unsigned k=1;k<n;++k){const uint8_t c=(uint8_t)merges_txt[i+k];if(c<128||c>191)return fail(Status::Unsupported);cp=(cp<<6)|(c&63);}
        if((n==2&&cp<128)||(n==3&&cp<2048)||(n==4&&cp<65536)||(cp>=55296&&cp<=57343)||cp>1114111)
            return fail(Status::Unsupported);
        i+=n;
    }
    // the exact stock newline-based merge count (bpe.cpp:496-498), computed here so the out buffer is sized
    // and so the plan's n_merges can be cross-checked against it.
    uint64_t n_merges = 0;
    for (size_t i = 0; i < merges_txt.size(); ++i) if (merges_txt[i] == '\n') ++n_merges;
    if (merges_len > 0) ++n_merges;
    const uint64_t n_lines = n_merges - (merges_len && merges_txt.back()=='\n' ? 1u : 0u);
    if(n_merges>1000001) return fail(Status::Unsupported);
    // out layout (v2): header [0,48) = code / n_merges / n_ranks / bad_rank / marker / abi_version,
    // alphabet [48,48+324*8), map slots, ranks, unspell scratch.
    const uint64_t map_base = 48u + 324u * 8u;
    uint64_t map_cap = 1024;
    while (map_cap < n_vocab * 2) map_cap *= 2;
    const uint64_t ranks_base = map_base + map_cap * 32u;
    const uint64_t scratch_base = ranks_base + n_merges * 24u;
    const size_t out_n = (size_t)(scratch_base + 4096u);
    const size_t in_n = (size_t)(32u + n_vocab * 32u + vocab_raw_len + merges_len);
    std::vector<uint8_t> in, out;
    try { in.resize(in_n); out.resize(out_n); } catch(...) { return fail(Status::Exc); }
    auto put = [&](size_t off, uint64_t v) {
        for (int i = 0; i < 8; ++i) in[off + i] = (uint8_t)(v >> (8 * i));
    };
    put(0, n_vocab); put(8, merges_len); put(16, vocab_raw_len); put(24, 3u);   // abi_version = 3
    for (uint64_t e = 0; e < n_vocab; ++e) {
        const size_t eb = (size_t)(32u + e * 32u);
        put(eb, vocab[e].id); put(eb + 8, vocab[e].raw_off);
        put(eb + 16, vocab[e].raw_len); put(eb + 24, vocab[e].pure);
    }
    if (vocab_raw_len) memcpy(in.data() + 32u + n_vocab * 32u, vocab_raw.data(), (size_t)vocab_raw_len);
    if (merges_len) memcpy(in.data() + 32u + n_vocab * 32u + vocab_raw_len, merges_txt.data(), (size_t)merges_len);
    if (!run(in.data(), in_n, out.data(), out_n)) return false;
    auto get = [&](size_t off) -> uint64_t {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= (uint64_t)out[off + i] << (8 * i);
        return v;
    };
    const uint64_t code = get(0), n_merges_b = get(8), n_ranks = get(16), bad_rank = get(24),
                   marker = get(32), abi_version = get(40);
    const uint64_t kNone = 0xFFFFFFFFFFFFFFFFull;
    if (code != 0 || marker != 32403 || abi_version != 3u ||
        n_merges_b != n_merges || n_ranks != n_lines || bad_rank != kNone) return fail(Status::BadPlan);
    Result validated;
    validated.code=code; validated.n_merges=n_merges_b; validated.n_ranks=n_ranks; validated.bad_rank=bad_rank;
    try { validated.ranks.resize((size_t)n_ranks); } catch(...) { return fail(Status::Exc); }
    auto raw_of=[&](uint64_t id,std::string_view& raw) {
        const auto it=std::lower_bound(vocab.begin(),vocab.end(),id,[](const VocabEntry& v,uint64_t x){return v.id<x;});
        if(it==vocab.end()||it->id!=id)return false;
        raw=std::string_view(vocab_raw).substr((size_t)it->raw_off,(size_t)it->raw_len);return true;
    };
    for (uint64_t k=0;k<n_ranks;++k) {
        const size_t rb=(size_t)(ranks_base+k*24u);
        const uint64_t li=get(rb),ri=get(rb+8),mi=get(rb+16);
        std::string_view l,r,m;
        if(!raw_of(li,l)||!raw_of(ri,r)||!raw_of(mi,m)||
           l.size()>m.size()||r.size()!=m.size()-l.size()||
           m.substr(0,l.size())!=l||m.substr(l.size())!=r) return fail(Status::BadPlan);
        validated.ranks[k]={li,ri,mi};
    }
    validated.ok=true; r=std::move(validated); g_status=Status::Ok;
    return true;

#else
    (void)vocab; (void)vocab_raw; (void)merges_txt;
    return fail(Status::DllFail);
#endif
}
}  // namespace basalt::core::m324