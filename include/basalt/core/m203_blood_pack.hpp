#pragma once
// M203: the .basalt FileHeader + section table + part entries Blood plan across the thinnest ABI
// (blood_m193.dll), consumed by the stock ModelFile::open under BLOOD_M203_BLOOD_PACK=1. The pure
// Blood m203 parse (reusing the M175/M180 app pack reader's BASALTMF gate + section walk, extended
// to the stock multipart layout) does the header / section / part-entry / part-header validation;
// C keeps only the Windows file handles / pread (reading the 65536-byte heads).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m203 {

/// True when BLOOD_M203_BLOOD_PACK=1. Default off keeps the stock C++ header/section parse.
bool blood_pack_enabled();

struct SectionPlan {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint64_t part = 0;  // the part (file) holding the section
};

struct PackPlan {
    uint64_t file_bytes = 0;     // part 1's declared size
    uint64_t n_parts = 0;
    uint64_t extra_parts = 0;
    std::vector<uint64_t> part_bytes;  // [0]=file_bytes, [i]=PartEntry[i-1].bytes
    std::string pack_id;               // 32 bytes
    std::vector<SectionPlan> sections;
};

/// Run the Blood .basalt header plan. `head` is part 1's 65536-byte header, `actual` part 1's file
/// size, `part_heads` the concatenated 65536-byte heads of parts 2..n_parts (empty for one file),
/// `n_parts` = extra_parts+1. False + err on a missing DLL or a Blood validation error (magic /
/// version / part / n_sections / header cap / truncation / section alignment+bounds+part index /
/// duplicate+overlap / part-entry+part-header); the caller fails closed.
bool blood_pack_plan(const std::vector<uint8_t>& head, uint64_t actual,
                     const std::vector<uint8_t>& part_heads, int64_t n_parts, PackPlan& out,
                     std::string& err);

/// How many times the Blood header plan has run - proof that it, not the stock C++ parse, did the work.
uint64_t call_count();

}  // namespace basalt::core::m203