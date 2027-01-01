#pragma once
// M200: the Muse Glimmer meta Blood plan across the thinnest ABI (blood_m193.dll), consumed by the
// stock museglimmer::open_pack under BLOOD_M200_BLOOD_MUSE_META=1. The pure Blood m200 parse
// (m200_parse_muse_meta) does the geometry / drafter / tensor-index / stq validation and the
// absolute-offset planning; C only loads the DLL, passes the meta section text + the pack's section
// table, and consumes the flat schedule - it does not re-implement the parse or the STQ arithmetic.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m200 {

/// True when BLOOD_M200_BLOOD_MUSE_META=1. Default off keeps the stock C++ meta parse unchanged.
bool blood_meta_enabled();

/// One pack section (name + absolute offset + bytes), for the Blood section-existence / bounds checks.
struct Section {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct Geometry {
    int64_t n_layers = 0, n_embd = 0, n_ff = 0, n_head = 0, n_kv = 0, hd = 0, window = 0, n_vocab = 0;
    int64_t context_length = 0, image_token = 0;
    double rms_eps = 0, post_eps = 0, q_scale = 0, rope_base = 0, out_mult = 0, softcap = 0;
    std::vector<bool> swa;  // per layer: a sliding-window layer
    bool has_dflash = false;
    int64_t d_layers = 0, d_block = 0, d_mask_id = 0, d_conv_kernel = 0, d_conv_group = 0, d_rank = 0,
        d_top_k = 0, d_window = 0, d_n_head = 0, d_n_kv = 0, d_hd = 0, d_n_ff = 0;
    double d_rope = 0, d_eps = 0;
    std::vector<int64_t> d_targets;
};

struct Tensor {
    std::string name;
    std::string section;
    int64_t type = 0;
    int64_t rate_n = 0;
    std::vector<uint64_t> shape;
    uint64_t bytes = 0;
    uint64_t offset = 0;  // absolute file offset (section offset + the tensor's offset)
};

struct Meta {
    Geometry geo;
    std::vector<Tensor> tensors;
    bool has_stq = false;
    bool stq_w16 = false, stq_w18 = false;
};

/// Run the Blood meta plan over `meta_text` (the meta section's JSON) with `sections` for the
/// section-existence / bounds checks. False + err on a missing DLL or a Blood validation error
/// (geometry / drafter / tensor / stq); the caller fails closed.
bool blood_meta_plan(const std::string& meta_text, const std::vector<Section>& sections, Meta& out,
                     std::string& err);

/// How many times the Blood meta plan has run - proof that it, not the stock C++ parse, did the work.
uint64_t call_count();

}  // namespace basalt::core::m200