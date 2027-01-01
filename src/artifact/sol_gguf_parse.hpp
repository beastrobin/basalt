#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#ifdef BLOOD_SOL_GGUF_PARSE
namespace basalt::sol_gguf {
enum Op : uint64_t { Value, Skip, Prefix, Tensor, Align, Payload, Count };
enum class Status : uint64_t { Ok, Shape, Bounds, Numeric, Unknown, Unavailable };
bool enabled() noexcept;
Status run(std::span<const uint64_t> in, std::span<uint64_t> out, std::span<const uint8_t> payload = {}) noexcept;
void consumed(Op op) noexcept;
uint64_t calls(Op op) noexcept;
}
#endif
