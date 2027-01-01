#pragma once
// MF2: the Gemma 4 attention-window + layer-shape + VRAM-room + attention-plane planning in pure Blood
// (blood_m193.dll mf2_gemma4_attention), consumed by the stock gemma4 pack.hpp Geometry::shape /
// vram_room.hpp compute_vram_room / kernels.hpp key_plane_bytes (free of CUDA) under
// BLOOD_MF2_GEMMA4_ATTENTION=1. Blood is the decision-maker for the per-layer attention shape, the VRAM
// reserve / KV-admission sizing and the prompt attention plane bytes; C keeps the irreplaceable device
// memory, the CUDA streams and the model state. Compile macro BLOOD_MF2_GEMMA4_ATTENTION ON + runtime env
// OFF keeps the full stock policy; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf2 {

/// True when BLOOD_MF2_GEMMA4_ATTENTION=1. Default off keeps the stock gemma4 attention / VRAM policy.
bool blood_mf2_enabled();

/// The typed run status of the last mf2_gemma4_attention call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly (e.g. a wide product it cannot prove) -- it also
/// falls back to stock, and unlike Ok it is NOT counted as success by call_count.
enum class Mf2Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf2Status last_status();
uint64_t call_count();

/// The flat mirror of gemma4 LayerShape (kernels.hpp:27): n_head, n_kv, hd, rot, window, one.
struct LayerShapeM {
    int n_kv = 0, hd = 0, rot = 0, window = 0;
    bool one = false;
};
/// Geometry::shape(l) (pack.hpp:39-50): n_kv = swa ? n_kv_swa : n_kv_full, hd = swa ? hd_swa : hd_full,
/// rot = swa ? hd/2 : (int)(partial_rotary * hd / 2), window = swa ? window : 0, one = !swa && k_eq_v.
LayerShapeM blood_layer_shape(bool is_swa, int n_head, int n_kv_swa, int n_kv_full, int hd_swa, int hd_full,
                              int window, bool k_eq_v, float partial_rotary);

/// The flat mirror of gemma4 VramRoom (vram_room.hpp): avail, plan_free.
struct VramRoomM {
    uint64_t avail = 0, plan_free = 0;
};
/// compute_vram_room (vram_room.hpp): avail = avail_after_spare > vision_room ? avail_after_spare -
/// vision_room : 0, plan_free = avail_after_spare > 0 ? avail_after_spare + card_spare : raw_free.
VramRoomM blood_vram_room(uint64_t avail_after_spare, uint64_t raw_free, uint64_t card_spare, uint64_t vision_room);

/// key_plane_bytes (kernels.hpp:158): rows * n_head * kPassCarry(8) * sizeof(float)(4) + keys * n_kv * hd
/// * 2 * sizeof(uint16_t)(2) = rows*n_head*32 + keys*n_kv*hd*4.
uint64_t blood_key_plane_bytes(int n_head, int n_kv, int hd, int rows, int64_t keys);

/// Exercises the typed-unsupported fallback: the Blood returns rc = 2 (mode 7), the bridge maps it to
/// Mf2Status::Unsupported -> stock fallback, and (unlike Ok) it is NOT counted as success by call_count.
uint64_t blood_typed_unsupported();

}  // namespace basalt::core::mf2
