// include/basalt/core/m222_blood_conv.hpp - the M222 conversation container header / section boundary
// Blood ABI bridge. The pure Blood m222_conv_layout export plans the write-side offset layout and
// validates the read-side header / section boundaries; the stock conversation_store_format consumes
// it under BLOOD_M222_CONV_LAYOUT=1 (the container hash stays the M214 native XXH64, untouched).
#pragma once

#include <cstdint>
#include <string>

namespace basalt::core::m222 {

bool blood_conv_layout_enabled();
uint64_t call_count();

// The write-side offset layout (write_container): table_offset / hash_offset / the per-section offsets
// / file_bytes / payload_at. section_bytes[n] in; the rest out.
bool blood_conv_plan(uint64_t n_sections, const uint64_t* section_bytes, uint64_t kAlign, uint64_t hash_count,
                     uint64_t section_size, uint64_t& table_offset, uint64_t& hash_offset, uint64_t* section_offset,
                     uint64_t& file_bytes, uint64_t& payload_at, std::string& err);

// The read-side header boundary consistency (read_index): hash_end / meta_end. err_code:
// 1 inconsistent header, 2 truncated file.
bool blood_conv_parse_header(uint64_t file_bytes, uint64_t n_sections, uint64_t kAlign, uint64_t table_offset,
                             uint64_t table_bytes, uint64_t hash_offset, uint64_t hash_count, uint64_t section_size,
                             uint64_t& hash_end, uint64_t& meta_end, int& err_code, std::string& err);

// The read-side per-section boundary run (read_index): the offset / first_hash / block run and the
// next_hash == hash_count check. err_code: 3 inconsistent section table, 4 truncated payload,
// 5 inconsistent block hashes.
bool blood_conv_parse_sections(uint64_t file_bytes, uint64_t n_sections, uint64_t kAlign, uint64_t kBlock,
                               uint64_t hash_count, uint64_t meta_end, const uint64_t* section_offset,
                               const uint64_t* section_bytes, const uint64_t* section_first_hash,
                               uint64_t& next_hash, int& err_code, std::string& err);

}  // namespace basalt::core::m222