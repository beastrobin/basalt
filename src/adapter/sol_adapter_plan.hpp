#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <span>

#ifdef BLOOD_SOL_ADAPTER_PLAN
#include "steps.hpp"
namespace basalt::adapter::detail::sol {
enum Op : uint64_t { Gguf, Peft, Target, Sum, Identity, Count };
enum class Status : uint64_t { Ok, Shape, Bounds, Numeric, Unknown, Unavailable };
struct Geometry { uint64_t rank{}, in{}, out{}, experts{}, ase{}, asr{}, asj{}, bse{}, bsr{}, bsj{}; };
bool enabled() noexcept;
Status run(std::span<const uint64_t> in, std::span<uint64_t> out, std::span<const uint8_t> payload = {}) noexcept;
void consumed(Op op) noexcept;
uint64_t calls(Op op) noexcept;
bool geometry(Op op, std::span<const uint64_t> a, std::span<const uint64_t> b,
              bool one_hot, uint64_t experts, double config_rank, bool own_ranks, Geometry& result);
}
#endif
