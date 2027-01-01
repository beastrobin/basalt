#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

#ifdef BLOOD_SOL_COMMON_SPEC
namespace basalt::spec::sol {

// Flat little-endian slice ABI. Control and result words are u64; payload meanings
// are distinct per operation. Callers keep ownership and commit only validated results.
enum Op : uint64_t { Controller, Window, Lookup, Vocab, Suffix, Fields, OpCount };
enum class Status : uint64_t { Ok, Shape, Bounds, Numeric, Unknown, Unavailable };
using Bytes = std::span<const std::byte>;
using Writable = std::span<std::byte>;

inline uint64_t bits(double x) { return std::bit_cast<uint64_t>(x); }
inline double number(uint64_t x) { return std::bit_cast<double>(x); }
inline constexpr size_t kVocabLimit = 1u << 20;
inline constexpr size_t kFieldOutputLimit = 512; // same prefix passed to the stock encoder
inline constexpr size_t kFieldInputLimit = 32768;

bool enabled() noexcept;
Status dispatch(std::span<const uint64_t> args, Bytes primary, Bytes extra, Writable out) noexcept;
void consumed(Op op) noexcept;
uint64_t calls(Op op) noexcept;

inline Status run(std::span<const uint64_t> args, std::span<uint64_t> out) noexcept {
    return dispatch(args, {}, {}, std::as_writable_bytes(out));
}

} // namespace basalt::spec::sol
#endif
