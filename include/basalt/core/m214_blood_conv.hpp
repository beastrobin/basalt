// include/basalt/core/m214_blood_conv.hpp - the M214 conversation store container hash Blood ABI
// bridge. The pure Blood XXH64 (m214_conv_hash, blood_m193.dll) is the container's every checksum:
// header_hash (seed 7), table_hash (seed 11), hashes_hash (seed 13), the per-block hashes (seed
// kind*131+index), content_key, adapter_seed, key_of. The stock conversation_store_hash delegates
// to it under BLOOD_M214_BLOOD_CONV_META=1; the thin ABI bridge + the platform file IO stay C++.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core::m214 {

// BLOOD_M214_BLOOD_CONV_META=1 selects the pure Blood container hash.
bool blood_conv_meta_enabled();

// Load blood_m193.dll once; false (with a named err) when it is missing or lacks m214_conv_hash.
bool ensure(std::string& err);

// The pure Blood XXH64 container hash, byte-identical to the stock conversation_store_hash.
uint64_t conv_hash(const void* data, size_t n, uint64_t seed);

// how many times the Blood hash ran (proves Blood did the work).
uint64_t call_count();

}  // namespace basalt::core::m214