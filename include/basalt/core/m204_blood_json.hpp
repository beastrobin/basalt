#pragma once
// M204: the stock model-meta JSON parse (src/core/model_file.cpp::parse_json) in pure Blood (on
// std.json, the M200 typed parser), consumed by the stock parse_json under
// BLOOD_M204_BLOOD_JSON=1. The Blood m204 parse emits a flat recursive type tree mirroring the C++
// JsonParser's value model (Int exact u64 + the lexical Int/Float split, String UTF-8, Array first
// 64 + full count, Object every member in source order, nesting capped at 64); C marshals that tree
// back into a stock `Json` and applies the parse_json `keep` filter to the top-level object members
// there, exactly as the stock parser does. C does not re-parse.
#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace basalt::core::m204 {

/// True when BLOOD_M204_BLOOD_JSON=1. Default off keeps the stock C++ JsonParser unchanged.
bool blood_json_enabled();

/// Parse `text` with the pure Blood m204 parser and marshal the result into `out` (a stock Json).
/// Mirrors parse_json: false + err on a syntax error; the optional `keep` filter keeps selected
/// top-level object members (every value is still validated). A missing DLL is fatal (fail closed).
bool blood_parse_json(const char* text, size_t n, Json& out, std::string& err,
                      const std::function<bool(const std::string&)>& keep = {});

/// How many times the Blood JSON parse has run - proof that it, not the stock C++ parser, did the work.
uint64_t call_count();

}  // namespace basalt::core::m204