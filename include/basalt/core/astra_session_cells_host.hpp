#pragma once
// Astra P2 (M321): the qwen4exp session_cells.cpp host planning in pure Blood (blood_m193.dll astra_session_cells_host),
// consumed by Session::cells_capture_bytes / copies_cells / can_copy_cells_from / idle_copy_limit / copy_idle_end /
// streams_cells / cells_source / restore_cells_read under BLOOD_ASTRA_SESSION_CELLS=1. Blood is the decision-maker for
// the host planning; C++ keeps the actual copy / restore / sync side effects (cudaMemcpyAsync DeviceToDevice /
// cudaStreamSynchronize / running_state / running_restored / slot_copy_cells / slot_cells_source /
// slot_restore_cells_read / clear_drawn / copy_cells_from) + the exact ordering. No new CUDA kernels. Coordinate with
// TK (the conversation_kv_capture_bytes / conversation_kv_bytes core computation + the expert cache stay C++); M292
// untouched (OFF both arms). Typed fallback: a missing DLL / a Blood error / a typed unsupported falls back to stock.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::astra_cells {

/// True when BLOOD_ASTRA_SESSION_CELLS=1. Default off keeps the stock session_cells.cpp host planning.
bool blood_m321_enabled();

/// The typed run status of the last astra_session_cells_host call (M281 pattern).
enum class M321Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
M321Status last_status();
uint64_t call_count();

/// One qsa slot's capture (peak, fresh) bytes in the stage / TP reuse order.
struct QsaCapture { int64_t peak = 0; int64_t fresh = 0; };

/// One region of the copy_idle_end running-state layout validation.
struct RegionLayout { int64_t bytes_src = 0; int64_t bytes_dst = 0; bool dev_src = false; bool dev_dst = false; };

struct CellsCapturePlan { uint64_t bytes = 0; };   // SIZE_MAX (0xFFFFFFFFFFFFFFFF) on overflow / missing reuse / capture error

struct BoolPlan { bool copies_cells = false; bool can_copy_from = false; int64_t idle_copy_limit = 0; bool streams_cells = false; };

struct CopyIdleValidate { int validation_code = 0; bool gate_error = false; bool sync_on_copy_failure = false; };
// validation_code: 0 ok / 1 head mismatch / 2 regions count mismatch / 3 region bytes mismatch / 4 region dev missing.

struct CellsSourceGate { bool cells_source_not_implemented = false; bool restore_cells_read_not_implemented = false; };

CellsCapturePlan blood_cells_capture_plan(uint64_t base, int64_t n_qsa, bool reuse_short, bool any_capture_error,
                                          const std::vector<QsaCapture>& qsa);
BoolPlan blood_bool_plan(int64_t batch, bool draft_cells, bool batch_spec, bool same_engine, bool diff_slot,
                         bool can_copy_store, bool multi_gpu, bool tp_active, bool stages_empty, bool df_on,
                         bool dm_on, bool peer_valid, bool xpeers_empty, bool mtp_on, bool kv_int8,
                         int64_t short_read, int64_t n_stages);
CopyIdleValidate blood_copy_idle_validate(bool idle_limit_le0, bool can_copy, int64_t head_src, int64_t head_dst,
                                          int64_t n_reg_src, int64_t n_reg_dst, const std::vector<RegionLayout>& regions);
CellsSourceGate blood_cells_source_gate(bool streams_cells);

}  // namespace basalt::core::astra_cells