#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#ifdef BLOOD_SOL_MODEL_CONFIG
namespace basalt::model::sol_cfg {
enum Op : uint64_t { RouteRead, RouteFinish, RopeCheck, RopeResolve, RopeWords, Count };
enum class Status : uint64_t { Ok, Shape, Bounds, Numeric, Unknown, Unavailable };
bool enabled() noexcept;
Status run(std::span<const uint64_t> in,std::span<uint64_t> out) noexcept;
void consumed(Op op) noexcept;
uint64_t calls(Op op) noexcept;
}
#endif
