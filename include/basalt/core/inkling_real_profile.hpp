#pragma once
// Exact approved v2 Inkling2 Mini MX8 metadata cohort, never weight content.
// SHA256 implementation reused unchanged from prior FlashNext owner.
#include "basalt/core/flashnext_profile.hpp"
namespace basalt::inkling_profile {
inline constexpr uint64_t GiB=1ull<<30, pack_bytes=19606374189ull, experts_bytes=15670484992ull;
inline constexpr uint64_t host_floor=16*GiB, ram_start=32*GiB, commit_start=64*GiB, card_start=40*GiB, card_floor=16*GiB;
inline constexpr int context=4096, cap=256, slots=3072, prefill=1024, vocab=200058, eos=200006, reserve_mib=4096;
inline constexpr const char* profile="inkling2-mini-mx8-4096-v1";
using Part=flash_profile::Part;
inline constexpr Part parts[]={
    {"header", 0ull, 65536ull, "ca2863b33f5731ec251bc46fdbede0efb175e19803b4d7a8dd6fe6d26aa25563"},
    {"meta", 19597885440ull, 8488749ull, "7d8d9b7ffc130ba504267c2c9fb25c4d89af87c4a00760087632c0d11e1ed20d"},
    {"experts.layout", 15692988416ull, 799ull, "222a6d09bfd0e8a06d55ab63e607d3f37efa81657514940661eba503f59fbb43"},
    {"tokenizer/tokenizer.json", 12582912ull, 659ull, "f1bebff8effd0b0ae6d38b7715e4515e3af0ad2d6e42532265580eff8b461e96"},
    {"tokenizer/chat_template.jinja", 2097152ull, 6868ull, "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"},
    {"tokenizer/vocab.json", 14680064ull, 4195928ull, "e31303ccaacbe11b82275695f26c25515505210a379193a6336a760cf91888f6"},
    {"tokenizer/merges.txt", 4194304ull, 4643784ull, "fe0bc77954037ef9863de7066fab02302f0f739a4122eaf2e9bfdaa5a63ac39f"},
    {"tokenizer/token_type.json", 10485760ull, 600174ull, "40bc8fac625623eab04a1645833e3f2f3aab0adeb581e8793e2350ca53922c3a"},
};
inline constexpr size_t part_count=sizeof(parts)/sizeof(parts[0]);
inline bool match(size_t i,const char* p,size_t n) {
    if(i>=part_count || !p || n!=parts[i].size)return false;
    try {return flash_profile::sha256_hex(std::string(p,n))==parts[i].digest;}catch(...){return false;}
}
inline bool approval(std::string& proof) {
    try {
        const char* p=std::getenv("BLOOD_INKLING_REAL_PROFILE");
        const char* j=std::getenv("BLOOD_INKLING_STOCK_PLAN_JSON");
        const char* d=std::getenv("BLOOD_INKLING_STOCK_PLAN_SHA256");
        if(!p||std::string_view(p)!=profile||!j||!d)return false;
        const size_t n=std::strlen(j);
        if(!n||n>16384||std::strlen(d)!=64)return false;
        proof.assign(j,n);
        return flash_profile::sha256_hex(proof)==d;
    }catch(...){return false;}
}
}
