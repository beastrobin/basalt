// src/core/m222_blood_conv.cpp - the M222 conversation container header / section boundary Blood ABI
// bridge. Loads blood_m193.dll once, packs the flat input the pure Blood m222_conv_layout export
// expects (mode 0 plan / mode 1 parse header / mode 2 parse sections), and hands the boundary result
// back. The stock conversation_store_format consumes it under BLOOD_M222_CONV_LAYOUT=1; the container
// hash stays the M214 native XXH64. A missing DLL or a Blood boundary error is fatal (fail closed).
#include "basalt/core/m222_blood_conv.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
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

using namespace basalt::core;

namespace {
void wr_u64(uint8_t* b, size_t off, uint64_t v) { memcpy(b + off, &v, 8); }
uint64_t rd_u64(const uint8_t* b, size_t off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }

std::atomic<uint64_t> g_m222_calls{0};
#ifdef _WIN32
typedef uint64_t (*M222Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M222Fn g_m222 = nullptr;
bool g_m222_tried = false;
bool m222_load(std::string& err) {
    if (g_m222 != nullptr) return true;
    if (g_m222_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m222_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M222_CONV_LAYOUT=1 but blood_m193.dll did not load"; return false; }
    g_m222 = (M222Fn) GetProcAddress(h, "m222_conv_layout");
    if (g_m222 == nullptr) { err = "blood_m193.dll is missing m222_conv_layout"; return false; }
    return true;
}
bool m222_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m222_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m222_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m222(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    const std::string berr = std::string((char*) errbuf.data());
    if (rc != 0) {
        err = berr.empty() ? "Blood conversation layout failed" : berr;
        return false;
    }
    if (!berr.empty()) err = berr;
    return true;
}
const char* boundary_msg(int code) {
    switch (code) {
        case 1: return "inconsistent header";
        case 2: return "truncated file";
        case 3: return "inconsistent section table";
        case 4: return "truncated payload";
        case 5: return "inconsistent block hashes";
        default: return "conversation boundary error";
    }
}
#endif
}  // namespace

namespace basalt::core::m222 {

bool blood_conv_layout_enabled() {
    const char* e = std::getenv("BLOOD_M222_CONV_LAYOUT");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m222_calls.load(std::memory_order_relaxed); }

bool blood_conv_plan(uint64_t n_sections, const uint64_t* section_bytes, uint64_t kAlign, uint64_t hash_count,
                     uint64_t section_size, uint64_t& table_offset, uint64_t& hash_offset, uint64_t* section_offset,
                     uint64_t& file_bytes, uint64_t& payload_at, std::string& err) {
#ifdef _WIN32
    std::vector<uint8_t> in(40 + n_sections * 8, 0);
    wr_u64(in.data(), 0, 0);                       // mode 0 (plan)
    wr_u64(in.data(), 8, n_sections);
    wr_u64(in.data(), 16, kAlign);
    wr_u64(in.data(), 24, hash_count);
    wr_u64(in.data(), 32, section_size);
    if (n_sections) memcpy(in.data() + 40, section_bytes, (size_t) n_sections * 8);
    std::vector<uint8_t> out(32 + n_sections * 16, 0);
    if (!m222_run(in, out, err)) return false;
    table_offset = rd_u64(out.data(), 0);
    hash_offset = rd_u64(out.data(), 8);
    if (n_sections) memcpy(section_offset, out.data() + 16, (size_t) n_sections * 8);
    file_bytes = rd_u64(out.data(), 16 + n_sections * 8);
    payload_at = rd_u64(out.data(), 24 + n_sections * 8);
    return true;
#else
    (void) n_sections; (void) section_bytes; (void) kAlign; (void) hash_count; (void) section_size;
    (void) table_offset; (void) hash_offset; (void) section_offset; (void) file_bytes; (void) payload_at;
    err = "BLOOD_M222_CONV_LAYOUT=1 but this build has no blood_m193.dll";
    return false;
#endif
}

bool blood_conv_parse_header(uint64_t file_bytes, uint64_t n_sections, uint64_t kAlign, uint64_t table_offset,
                             uint64_t table_bytes, uint64_t hash_offset, uint64_t hash_count, uint64_t section_size,
                             uint64_t& hash_end, uint64_t& meta_end, int& err_code, std::string& err) {
#ifdef _WIN32
    std::vector<uint8_t> in(72, 0);
    wr_u64(in.data(), 0, 1);                       // mode 1 (parse header)
    wr_u64(in.data(), 8, file_bytes);
    wr_u64(in.data(), 16, n_sections);
    wr_u64(in.data(), 24, kAlign);
    wr_u64(in.data(), 32, table_offset);
    wr_u64(in.data(), 40, table_bytes);
    wr_u64(in.data(), 48, hash_offset);
    wr_u64(in.data(), 56, hash_count);
    wr_u64(in.data(), 64, section_size);
    std::vector<uint8_t> out(32, 0);
    if (!m222_run(in, out, err)) return false;
    const uint64_t ok = rd_u64(out.data(), 0);
    hash_end = rd_u64(out.data(), 8);
    meta_end = rd_u64(out.data(), 16);
    err_code = (int) rd_u64(out.data(), 24);
    if (!ok) { err = boundary_msg(err_code); return false; }
    return true;
#else
    (void) file_bytes; (void) n_sections; (void) kAlign; (void) table_offset;
    (void) table_bytes; (void) hash_offset; (void) hash_count; (void) section_size;
    (void) hash_end; (void) meta_end; (void) err_code;
    err = "BLOOD_M222_CONV_LAYOUT=1 but this build has no blood_m193.dll";
    return false;
#endif
}

bool blood_conv_parse_sections(uint64_t file_bytes, uint64_t n_sections, uint64_t kAlign, uint64_t kBlock,
                               uint64_t hash_count, uint64_t meta_end, const uint64_t* section_offset,
                               const uint64_t* section_bytes, const uint64_t* section_first_hash,
                               uint64_t& next_hash, int& err_code, std::string& err) {
#ifdef _WIN32
    std::vector<uint8_t> in(56 + n_sections * 24, 0);
    wr_u64(in.data(), 0, 2);                       // mode 2 (parse sections)
    wr_u64(in.data(), 8, file_bytes);
    wr_u64(in.data(), 16, n_sections);
    wr_u64(in.data(), 24, kAlign);
    wr_u64(in.data(), 32, kBlock);
    wr_u64(in.data(), 40, hash_count);
    wr_u64(in.data(), 48, meta_end);
    if (n_sections) {
        memcpy(in.data() + 56, section_offset, (size_t) n_sections * 8);
        memcpy(in.data() + 56 + n_sections * 8, section_bytes, (size_t) n_sections * 8);
        memcpy(in.data() + 56 + n_sections * 16, section_first_hash, (size_t) n_sections * 8);
    }
    std::vector<uint8_t> out(24, 0);
    if (!m222_run(in, out, err)) return false;
    const uint64_t ok = rd_u64(out.data(), 0);
    next_hash = rd_u64(out.data(), 8);
    err_code = (int) rd_u64(out.data(), 16);
    if (!ok) { err = boundary_msg(err_code); return false; }
    return true;
#else
    (void) file_bytes; (void) n_sections; (void) kAlign; (void) kBlock; (void) hash_count; (void) meta_end;
    (void) section_offset; (void) section_bytes; (void) section_first_hash; (void) next_hash; (void) err_code;
    err = "BLOOD_M222_CONV_LAYOUT=1 but this build has no blood_m193.dll";
    return false;
#endif
}

}  // namespace basalt::core::m222