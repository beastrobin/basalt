// src/artifact/gguf_file.cpp - the GGUF v3 reader: type names, block geometry, the header's values, the tensor directory.
#include "basalt/artifact/gguf_reader.hpp"
#include "sol_gguf_parse.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/artifact/gguf_split.hpp"

#include <algorithm>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <utility>

namespace basalt {

const char* ggml_type_name(uint32_t t) {
    switch (t) {
    case 0:
        return "F32";
    case 1:
        return "F16";
    case 2:
        return "Q4_0";
    case 3:
        return "Q4_1";
    case 6:
        return "Q5_0";
    case 7:
        return "Q5_1";
    case 8:
        return "Q8_0";
    case 9:
        return "Q8_1";
    case 10:
        return "Q2_K";
    case 11:
        return "Q3_K";
    case 12:
        return "Q4_K";
    case 13:
        return "Q5_K";
    case 14:
        return "Q6_K";
    case 15:
        return "Q8_K";
    case 16:
        return "IQ2_XXS";
    case 17:
        return "IQ2_XS";
    case 18:
        return "IQ3_XXS";
    case 19:
        return "IQ1_S";
    case 20:
        return "IQ4_NL";
    case 21:
        return "IQ3_S";
    case 22:
        return "IQ2_S";
    case 23:
        return "IQ4_XS";
    case 24:
        return "I8";
    case 29:
        return "IQ1_M";
    case 30:
        return "BF16";
    case 34:
        return "TQ1_0";
    case 35:
        return "TQ2_0";
    case 39:
        return "MXFP4";
    case 40:
        return "NVFP4";
    case 41:
        return "Q1_0";
    case 42:
        return "Q2_0";
    case 44:
        return "F8_E4M3";
    case 45:
        return "NVFP4_PLANES";
    case 46:
        return "MXFP8";
    // EXL3 mul1 experts (kernels/cpu/exl3_cpu.hpp): 160 + 2 K
    case 162:
        return "EXL3_1";
    case 163:
        return "EXL3_1_5";
    case 164:
        return "EXL3_2";
    case 165:
        return "EXL3_2_5";
    case 166:
        return "EXL3_3";
    case 167:
        return "EXL3_3_5";
    case 168:
        return "EXL3_4";
    case 170:
        return "EXL3_5";
    case 172:
        return "EXL3_6";
    case 174:
        return "EXL3_7";
    case 176:
        return "EXL3_8";
    // EXL3 n-gram rows (kernels/ngram.hpp): 180 + K
    case 181:
        return "EXL3R_1";
    case 182:
        return "EXL3R_2";
    case 183:
        return "EXL3R_3";
    case 184:
        return "EXL3R_4";
    case 185:
        return "EXL3R_5";
    case 186:
        return "EXL3R_6";
    case 187:
        return "EXL3R_7";
    case 188:
        return "EXL3R_8";
    // STQ-Trellis PAIR1 experts (kernels/cpu/exl3_cpu.hpp): 192 + (n - 24) / 2 for n >= 24,
    // 213 + (n - 16) / 2 for n < 24 (appended; 192 .. 212 unchanged)
    case 213: return "STQ_P1_N16";
    case 214: return "STQ_P1_N18";
    case 215: return "STQ_P1_N20";
    case 216: return "STQ_P1_N22";
    case 192: return "STQ_P1_N24";
    case 193: return "STQ_P1_N26";
    case 194: return "STQ_P1_N28";
    case 195: return "STQ_P1_N30";
    case 196: return "STQ_P1_N32";
    case 197: return "STQ_P1_N34";
    case 198: return "STQ_P1_N36";
    case 199: return "STQ_P1_N38";
    case 200: return "STQ_P1_N40";
    case 201: return "STQ_P1_N42";
    case 202: return "STQ_P1_N44";
    case 203: return "STQ_P1_N46";
    case 204: return "STQ_P1_N48";
    case 205: return "STQ_P1_N50";
    case 206: return "STQ_P1_N52";
    case 207: return "STQ_P1_N54";
    case 208: return "STQ_P1_N56";
    case 209: return "STQ_P1_N58";
    case 210: return "STQ_P1_N60";
    case 211: return "STQ_P1_N62";
    case 212: return "STQ_P1_N64";
    // STQ-Trellis PAIR1 W18 experts (kernels/cpu/exl3_cpu.hpp): 217 + (n - 44) / 2, n = 44 .. 64
    case 217: return "STQ_P1_W18_N44";
    case 218: return "STQ_P1_W18_N46";
    case 219: return "STQ_P1_W18_N48";
    case 220: return "STQ_P1_W18_N50";
    case 221: return "STQ_P1_W18_N52";
    case 222: return "STQ_P1_W18_N54";
    case 223: return "STQ_P1_W18_N56";
    case 224: return "STQ_P1_W18_N58";
    case 225: return "STQ_P1_W18_N60";
    case 226: return "STQ_P1_W18_N62";
    case 227: return "STQ_P1_W18_N64";
    default:
        return "?";
    }
}

bool block_geometry(uint32_t t, int& elems, int& bytes) {
    switch (t) {
    case 0:
        elems = 1;
        bytes = 4;
        return true;
    case 1:
    case 30:
        elems = 1;
        bytes = 2;
        return true;
    case 2:
        elems = 32;
        bytes = 18;
        return true;
    case 3:
        elems = 32;
        bytes = 20;
        return true;
    case 6:
        elems = 32;
        bytes = 22;
        return true;
    case 7:
        elems = 32;
        bytes = 24;
        return true;
    case 8:
        elems = 32;
        bytes = 34;
        return true;
    case 9:
        elems = 32;
        bytes = 36;
        return true;
    case 10:
        elems = 256;
        bytes = 84;
        return true;
    case 11:
        elems = 256;
        bytes = 110;
        return true;
    case 12:
        elems = 256;
        bytes = 144;
        return true;
    case 13:
        elems = 256;
        bytes = 176;
        return true;
    case 14:
        elems = 256;
        bytes = 210;
        return true;
    case 15:   // Q8_K
        elems = 256;
        bytes = 292;
        return true;
    case 16:
        elems = 256;
        bytes = 66;
        return true;
    case 17:
        elems = 256;
        bytes = 74;
        return true;
    case 18:
        elems = 256;
        bytes = 98;
        return true;
    case 19:   // IQ1_S
        elems = 256;
        bytes = 50;
        return true;
    case 20:
        elems = 32;
        bytes = 18;
        return true;
    case 21:   // IQ3_S
        elems = 256;
        bytes = 110;
        return true;
    case 22:   // IQ2_S
        elems = 256;
        bytes = 82;
        return true;
    case 23:
        elems = 256;
        bytes = 136;
        return true;
    case 29:   // IQ1_M
        elems = 256;
        bytes = 56;
        return true;
    case 24:   // I8: raw bytes
        elems = 1;
        bytes = 1;
        return true;
    case 39:   // MXFP4: 1 E8M0 scale + 16 packed E2M1 bytes per 32 values
        elems = 32;
        bytes = 17;
        return true;
    case 40:   // NVFP4
        elems = 64;
        bytes = 36;
        return true;
    case 42:
        elems = 64;
        bytes = 18;
        return true;
    case 44:   // F8_E4M3: one E4M3 code per value, its FP32 tensor scale a separate `<name>.scale`
        elems = 1;
        bytes = 1;
        return true;
    case 45:   // NVFP4_PLANES: NVFP4 as a code plane then tiled scales (kernels/nvfp4_planes.hpp), 36 bytes per 64 values
        elems = 64;
        bytes = 36;
        return true;
    case 46:   // MXFP8: 128 values in four 32-value sub-blocks (4 UE8M0 scales + 128 E4M3 codes)
        elems = 128;
        bytes = 132;
        return true;
    case 181: case 182: case 183: case 184: case 185: case 186: case 187: case 188:   // EXL3 n-gram row: fp16 scale + K-bit steps; 160 here, a tensor's own width in block_geometry(TensorInfo)
        elems = 160;
        bytes = 2 + 20 * (int) (t - 180);
        return true;
    default:
        return false;
    }
}

bool block_geometry(const TensorInfo& t, int& elems, int& bytes) {
    if (t.type >= 181 && t.type <= 188 && !t.shape.empty()) {
        const uint64_t ne0 = t.shape[0];
        if (ne0 == 0 || ne0 % 16 != 0 || ne0 > 65536) return false;
        elems = (int) ne0;
        bytes = 2 + (int) (ne0 * (t.type - 180) / 8);
        return true;
    }
    return block_geometry(t.type, elems, bytes);
}

void Cursor::need(size_t n) const {
    if (n > size_ - pos_) throw std::runtime_error("GGUF: unexpected end of file in header");
}

void Cursor::skip(uint64_t n) {
    if (n > (uint64_t) (size_ - pos_)) throw std::runtime_error("GGUF: unexpected end of file in header");
    pos_ += (size_t) n;
}

std::string Cursor::str() {
    const uint64_t n = read<uint64_t>();
    if (n > (uint64_t) (size_ - pos_)) throw std::runtime_error("GGUF: unexpected end of file in header");
    std::string s(reinterpret_cast<const char*>(base_ + pos_), (size_t) n);
    pos_ += (size_t) n;
    return s;
}

static void stock_skip_value(Cursor& c, MetaType t, int depth) {
    if (depth > 2) throw std::runtime_error("GGUF: array nesting too deep");
    switch (t) {
    case MetaType::U8:
    case MetaType::I8:
    case MetaType::BOOL:
        c.skip(1);
        break;
    case MetaType::U16:
    case MetaType::I16:
        c.skip(2);
        break;
    case MetaType::U32:
    case MetaType::I32:
    case MetaType::F32:
        c.skip(4);
        break;
    case MetaType::U64:
    case MetaType::I64:
    case MetaType::F64:
        c.skip(8);
        break;
    case MetaType::STRING:
        c.skip(c.read<uint64_t>());
        break;
    case MetaType::ARRAY: {
        const MetaType elem = (MetaType) c.read<uint32_t>();
        const uint64_t count = c.read<uint64_t>();
        if (count > (1u << 24)) throw std::runtime_error("GGUF: implausible array length");
        for (uint64_t i = 0; i < count; ++i) stock_skip_value(c, elem, depth + 1);
        break;
    }
    default:
        throw std::runtime_error("GGUF: unknown metadata value type");
    }
}

static MetaValue stock_read_value(Cursor& c, MetaType t, int depth) {
    if (depth > 2) throw std::runtime_error("GGUF: array nesting too deep");
    MetaValue v;
    v.type = t;
    switch (t) {
    case MetaType::U8:
        v.u = c.read<uint8_t>();
        break;
    case MetaType::I8:
        v.u = (uint64_t)(int64_t)c.read<int8_t>();
        break;
    case MetaType::U16:
        v.u = c.read<uint16_t>();
        break;
    case MetaType::I16:
        v.u = (uint64_t)(int64_t)c.read<int16_t>();
        break;
    case MetaType::U32:
        v.u = c.read<uint32_t>();
        break;
    case MetaType::I32:
        v.u = (uint64_t)(int64_t)c.read<int32_t>();
        break;
    case MetaType::F32: {
        float x = c.read<float>();
        v.f = x;
        v.u = 0;
        break;
    }
    case MetaType::BOOL:
        v.u = c.read<uint8_t>() ? 1 : 0;
        break;
    case MetaType::STRING:
        v.s = c.str();
        break;
    case MetaType::U64:
        v.u = c.read<uint64_t>();
        break;
    case MetaType::I64:
        v.u = (uint64_t)c.read<int64_t>();
        break;
    case MetaType::F64:
        v.f = c.read<double>();
        break;
    case MetaType::ARRAY: {
        v.elem = (MetaType)c.read<uint32_t>();
        v.count = c.read<uint64_t>();
        if (v.count > (1u << 24)) throw std::runtime_error("GGUF: implausible array length");
        v.items.reserve((size_t)std::min<uint64_t>(v.count, 64));
        for (uint64_t i = 0; i < v.count; ++i) {
            if (i < 64) v.items.push_back(stock_read_value(c, v.elem, depth + 1)); // keep a sample; the count is what matters
            else stock_skip_value(c, v.elem, depth + 1);
        }
        break;
    }
    default:
        throw std::runtime_error("GGUF: unknown metadata value type");
    }
    return v;
}

#ifdef BLOOD_SOL_GGUF_PARSE
namespace {
bool unpack_meta(std::span<const uint64_t> records, uint64_t count, size_t& i, MetaType expected, int depth,
                 std::span<const uint8_t> data, uint64_t consumed, MetaValue& v) {
    if (depth > 2 || i >= count) return false;
    const size_t at = 2 + 6 * i++;
    const uint64_t ty = records[at], raw = records[at+1], start = records[at+2],
                   len = records[at+3], elem = records[at+4], children = records[at+5];
    if (ty != (uint64_t) expected || ty > (uint64_t) MetaType::F64 ||
        (ty != (uint64_t) MetaType::ARRAY && children != 0)) return false;
    v.type = expected;
    switch (expected) {
    case MetaType::U8: if (raw > UINT8_MAX) return false; v.u = raw; break;
    case MetaType::U16: if (raw > UINT16_MAX) return false; v.u = raw; break;
    case MetaType::U32: if (raw > UINT32_MAX) return false; v.u = raw; break;
    case MetaType::I8: if (raw > UINT8_MAX) return false; v.u = (uint64_t) (int64_t) std::bit_cast<int8_t>((uint8_t) raw); break;
    case MetaType::I16: if (raw > UINT16_MAX) return false; v.u = (uint64_t) (int64_t) std::bit_cast<int16_t>((uint16_t) raw); break;
    case MetaType::I32: if (raw > UINT32_MAX) return false; v.u = (uint64_t) (int64_t) std::bit_cast<int32_t>((uint32_t) raw); break;
    case MetaType::U64:
    case MetaType::I64: v.u = raw; break;
    case MetaType::BOOL: if (raw > UINT8_MAX) return false; v.u = raw != 0; break;
    case MetaType::F32: if (raw > UINT32_MAX) return false; v.f = std::bit_cast<float>((uint32_t) raw); break;
    case MetaType::F64: v.f = std::bit_cast<double>(raw); break;
    case MetaType::STRING:
        if (start > consumed || len > consumed-start || consumed > data.size()) return false;
        v.s.assign(reinterpret_cast<const char*>(data.data()+start),(size_t) len);
        break;
    case MetaType::ARRAY:
        if (len > (1u << 24) || elem > UINT32_MAX || children != std::min<uint64_t>(len,64) || children > count-i) return false;
        v.count = len;
        v.elem = (MetaType) elem;
        v.items.reserve((size_t) children);
        for (size_t j=0; j<children; ++j) {
            MetaValue child;
            if (!unpack_meta(records,count,i,v.elem,depth+1,data,consumed,child)) return false;
            v.items.push_back(std::move(child));
        }
        break;
    default: return false;
    }
    return true;
}

bool blood_meta(Cursor& c, MetaType t, int depth, MetaValue& v) {
    if (!sol_gguf::enabled()) return false;
    const std::array<uint64_t,3> in{sol_gguf::Value,(uint64_t) t,(uint64_t) depth};
    std::array<uint64_t,8> small{};
    std::vector<uint64_t> large;
    std::span<uint64_t> out{small};
    if (t == MetaType::ARRAY) { large.resize(2+1024*6); out=large; }
    const auto bytes = c.remaining();
    if (sol_gguf::run(in,out,bytes) != sol_gguf::Status::Ok || out[0] > bytes.size() || out[0] == 0 ||
        out[1] == 0 || out[1] > (out.size()-2)/6) return false;
    size_t i = 0;
    MetaValue made;
    if (!unpack_meta(out,out[1],i,t,depth,bytes,out[0],made) || i != out[1]) return false;
    c.skip(out[0]);
    v = std::move(made);
    sol_gguf::consumed(sol_gguf::Value);
    return true;
}

bool blood_tensor(Cursor& c, TensorInfo& t) {
    if (!sol_gguf::enabled()) return false;
    const auto data = c.remaining();
    const std::array<uint64_t,1> in{sol_gguf::Tensor};
    std::array<uint64_t,10> out{};
    if (sol_gguf::run(in,out,data) != sol_gguf::Status::Ok || out[0] > data.size() || out[1] != 8 ||
        out[1] > out[0] || out[2] > out[0]-out[1] || out[3] < 1 || out[3] > 4 || out[8] > UINT32_MAX ||
        out[0]-(out[1]+out[2]) != 4+8*out[3]+12) return false;
    t.name.assign(reinterpret_cast<const char*>(data.data()+out[1]),(size_t) out[2]);
    t.shape.assign(out.begin()+4,out.begin()+4+(size_t) out[3]);
    t.type=(uint32_t) out[8]; t.offset=out[9];
    c.skip(out[0]);
    return true;
}
}
#endif

void skip_value(Cursor& c, MetaType t, int depth) {
#ifdef BLOOD_SOL_GGUF_PARSE
    if (sol_gguf::enabled()) {
        const std::array<uint64_t,3> in{sol_gguf::Skip,(uint64_t) t,(uint64_t) depth};
        std::array<uint64_t,2> out{};
        if (sol_gguf::run(in,out,c.remaining()) == sol_gguf::Status::Ok &&
            out[0] > 0 && out[0] <= c.remaining().size() && out[1] == 0) {
            c.skip(out[0]);
            sol_gguf::consumed(sol_gguf::Skip);
            return;
        }
    }
#endif
    stock_skip_value(c,t,depth);
}
MetaValue read_value(Cursor& c, MetaType t, int depth) {
#ifdef BLOOD_SOL_GGUF_PARSE
    MetaValue v;
    if (blood_meta(c,t,depth,v)) return v;
#endif
    return stock_read_value(c,t,depth);
}

namespace {

std::mutex virtual_gguf_mutex;

auto& gguf_virtual_registry() {
    static std::multimap<std::string, std::weak_ptr<const VirtualGguf>> r;
    return r;
}

}  // namespace

void gguf_register_virtual(const std::string& path, const std::shared_ptr<const VirtualGguf>& v) {
    const std::lock_guard<std::mutex> lock(virtual_gguf_mutex);
    auto& registry = gguf_virtual_registry();
    std::erase_if(registry, [](const auto& entry) { return entry.second.expired(); });
    registry.emplace(path, v);
}

GgufFile::GgufFile(const std::string& path) : path_(path) {
    try { open(); }
    catch (...) { close(); throw; }
}

GgufFile::GgufFile(const std::string& path, uint64_t offset, uint64_t bytes) : path_(path), range_off_(offset), range_bytes_(bytes) {
    try { open(); }
    catch (...) { close(); throw; }
}

GgufFile::~GgufFile() { close(); }

const TensorInfo* GgufFile::find(const std::string& name) const {
    for (const auto& t : tensors_)
        if (t.name == name) return &t;
    return nullptr;
}

uint64_t GgufFile::count_type(const char* tn) const {
    uint64_t n = 0;
    for (const auto& t : tensors_)
        if (std::strcmp(t.type_name(), tn) == 0) ++n;
    return n;
}

const MetaValue* GgufFile::get(const std::string& key) const {
    auto it = meta_.find(key);
    return it == meta_.end() ? nullptr : &it->second;
}

void GgufFile::open() {
    // A read-only view: the pages are the cache manager's or page cache's, demand faulted, and nothing here writes
    // to them.
    std::string why;
    std::shared_ptr<const VirtualGguf> view;
    if (!range_bytes_) {
        const std::lock_guard<std::mutex> lock(virtual_gguf_mutex);
        const auto& registry = gguf_virtual_registry();
        // A temporary registration shadows an older pack only while its owner is alive.
        auto [first, last] = registry.equal_range(path_);
        while (last != first && !view) view = (--last)->second.lock();
    }
    const std::string& data_path = view && !view->data_path.empty() ? view->data_path : path_;
    if (view) file_ = view->file;
    auto m = file_ ? platform::MappedFile::open_ro_fd(file_->fd(), data_path, &why)
                   : platform::MappedFile::open_ro(data_path, &why);
    if (!m) throw std::runtime_error(why);
    map_ = std::move(*m);
    base_ = map_.data();
    size_ = map_.size();
    if (range_bytes_) {
        if (range_off_ > size_ || range_bytes_ > size_ - range_off_) throw std::runtime_error("GGUF: range past the end of " + path_);
        base_ += range_off_;
        size_ = range_bytes_;
        parse();
        return;
    }
    if (view) {
        virtual_ = true;
        meta_ = view->meta;
        tensors_ = view->tensors;
        version_ = 3;
        data_start_ = 0;
        alignment_ = 1;
        return;
    }
    parse();
}

void GgufFile::close() {
    map_.reset();
    base_ = nullptr;
}

void GgufFile::parse() {
    Cursor c(base_, size_);
    uint64_t n_tensors = 0, n_kv = 0;
    bool prefix = false;
#ifdef BLOOD_SOL_GGUF_PARSE
    if (sol_gguf::enabled()) {
        const std::array<uint64_t,1> in{sol_gguf::Prefix};
        std::array<uint64_t,4> out{};
        if (sol_gguf::run(in,out,c.remaining()) == sol_gguf::Status::Ok &&
            out[0]==3 && out[3]==24 && size_>=24 && out[2]<=(size_-24)/13) {
            version_=(uint32_t) out[0]; n_tensors=out[1]; n_kv=out[2];
            c.skip(out[3]);
            prefix=true;
            sol_gguf::consumed(sol_gguf::Prefix);
        }
    }
#endif
    if (!prefix) {
        const uint32_t magic = c.read<uint32_t>();
        if (magic != 0x46554747u) throw std::runtime_error("not a GGUF file (bad magic)");
        version_ = c.read<uint32_t>();
        if (version_ != 3)
            throw std::runtime_error("GGUF v" + std::to_string(version_) + ", this reader handles v3");
        n_tensors = c.read<uint64_t>();
        n_kv = c.read<uint64_t>();
        if (n_kv > (size_ - c.pos()) / 13)
            throw std::runtime_error("GGUF: unexpected end of file in metadata");
    }

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.str();
        MetaType t = (MetaType)c.read<uint32_t>();
        meta_.emplace(std::move(key), read_value(c, t));
    }
    if (n_tensors > (size_ - c.pos()) / 32)
        throw std::runtime_error("GGUF: unexpected end of file in tensor directory");
    tensors_.reserve((size_t)n_tensors);
    // GGUF has no index to arbitrate between two tensors of one name: find() is first-match, so a
    // duplicate would silently win by position.  Refuse the file at open instead, naming both.
    std::set<std::string> names;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo t;
#ifdef BLOOD_SOL_GGUF_PARSE
        if (blood_tensor(c,t)) {
            if (!names.insert(t.name).second)
                throw std::runtime_error("GGUF: duplicate tensor name '" + t.name + "' in " + path_);
            tensors_.push_back(std::move(t));
            sol_gguf::consumed(sol_gguf::Tensor);
            continue;
        }
#endif
        t.name = c.str();
        if (!names.insert(t.name).second)
            throw std::runtime_error("GGUF: duplicate tensor name '" + t.name + "' in " + path_);
        const uint32_t nd = c.read<uint32_t>();
        if (nd == 0 || nd > 4) throw std::runtime_error("GGUF: bad n_dims for " + t.name);
        t.shape.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) t.shape[d] = c.read<uint64_t>();
        t.type = c.read<uint32_t>();
        t.offset = c.read<uint64_t>();
        tensors_.push_back(std::move(t));
    }
    uint64_t align = 32;
    if (const MetaValue* a = get("general.alignment")) {
        if (a->type == MetaType::I8 || a->type == MetaType::I16 || a->type == MetaType::I32 || a->type == MetaType::I64) {
            if ((int64_t) a->u <= 0) throw std::runtime_error("GGUF: invalid general.alignment");
        }
        if (a->u) align = a->u;
    }
    alignment_ = align;
    const uint64_t pos = c.pos();
#ifdef BLOOD_SOL_GGUF_PARSE
    if (sol_gguf::enabled()) {
        const std::array<uint64_t,4> in{sol_gguf::Align,pos,size_,align};
        std::array<uint64_t,1> out{};
        if (sol_gguf::run(in,out) == sol_gguf::Status::Ok && out[0]>=pos && out[0]<=size_ &&
            align!=0 && out[0]%align==0 && out[0]-pos<align) {
            data_start_=out[0];
            sol_gguf::consumed(sol_gguf::Align);
            return;
        }
    }
#endif
    const uint64_t rem = pos % align;
    if (rem != 0 && align - rem > size_ - pos)
        throw std::runtime_error("GGUF: data section starts past EOF");
    data_start_ = rem == 0 ? pos : pos + (align - rem);
    if (data_start_ > size_) throw std::runtime_error("GGUF: data section starts past EOF");
}

uint64_t tensor_payload_bytes(const TensorInfo& t) {
    int be = 0, bb = 0;
    if (t.shape.empty() || !block_geometry(t, be, bb) || t.shape[0] % (uint64_t) be) return 0;
#ifdef BLOOD_SOL_GGUF_PARSE
    if (sol_gguf::enabled() && t.shape.size() <= 64) {
        std::array<uint64_t,68> in{sol_gguf::Payload,t.shape.size(),(uint64_t) be,(uint64_t) bb};
        std::copy(t.shape.begin(),t.shape.end(),in.begin()+4);
        std::array<uint64_t,1> out{};
        if (sol_gguf::run({in.data(),4+t.shape.size()},out) == sol_gguf::Status::Ok && out[0] != 0 && out[0]%(uint64_t) bb==0) {
            sol_gguf::consumed(sol_gguf::Payload);
            return out[0];
        }
    }
#endif
    uint64_t elements = 1;
    for (uint64_t d : t.shape) {
        if (d == 0 || elements > (std::numeric_limits<uint64_t>::max)() / d) return 0;
        elements *= d;
    }
    const uint64_t blocks = elements / (uint64_t) be;
    if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) bb) return 0;
    return blocks * (uint64_t) bb;
}

GgufModel::GgufModel(const std::vector<std::string>& paths) {
    if (paths.empty()) throw std::runtime_error("GGUF: a model needs at least one shard");
    for (const auto& p : paths) shards_.push_back(std::make_unique<GgufFile>(p));
    validate_split();
    for (size_t i = 0; i < shards_.size(); ++i)
        for (const auto& t : shards_[i]->tensors()) {
            const auto ins = index_.emplace(t.name, std::make_pair(i, &t));
            if (!ins.second)
                throw std::runtime_error("GGUF: tensor " + t.name + " is in two shards (" +
                                         shards_[ins.first->second.first]->path() + " and " +
                                         shards_[i]->path() + ")");
        }
}

GgufModel GgufModel::open(const std::string& any_shard) { return GgufModel(gguf_split_paths(any_shard)); }

const TensorInfo* GgufModel::find(const std::string& name, size_t* shard) const {
    const auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    if (shard) *shard = it->second.first;
    return it->second.second;
}

bool GgufModel::in_bounds(const TensorInfo& t, size_t s) const {
    if (s >= shards_.size()) return false;
    const GgufFile& g = *shards_[s];
    const uint64_t bytes = tensor_payload_bytes(t);
    const uint64_t payload = g.file_size() - g.data_start();
    return bytes != 0 && t.offset <= payload && bytes <= payload - t.offset;
}

void GgufModel::validate_split() const {
    if (shards_[0]->is_virtual()) return;   // one file holds the whole model
    const size_t n = shards_.size();
    const MetaValue* count0 = shards_[0]->get("split.count");
    if (n == 1) {
        if (count0 && count0->u > 1)
            throw std::runtime_error("GGUF: " + shards_[0]->path() + " is shard 1 of " + std::to_string(count0->u) +
                                     ", but it was opened as a whole model");
        return;
    }
    if (!shards_[0]->get("general.architecture"))
        throw std::runtime_error("GGUF: " + shards_[0]->path() + " has no general.architecture; the first shard "
                                 "of a split model carries the metadata");
    const MetaValue* total = shards_[0]->get("split.tensors.count");
    uint64_t tensors = 0;
    for (size_t i = 0; i < n; ++i) {
        const GgufFile& g = *shards_[i];
        const MetaValue* count = g.get("split.count");
        const MetaValue* no = g.get("split.no");
        const MetaValue* tc = g.get("split.tensors.count");
        if (!count || !no || count->u != n || no->u != i || (total && (!tc || tc->u != total->u)))
            throw std::runtime_error("GGUF: " + g.path() + " does not declare itself shard " + std::to_string(i + 1) +
                                     " of " + std::to_string(n) + " of this model (split.count / split.no / "
                                     "split.tensors.count)");
        tensors += g.tensors().size();
    }
    if (total && tensors != total->u)
        throw std::runtime_error("GGUF: the " + std::to_string(n) + " shards hold " + std::to_string(tensors) +
                                 " tensors, but split.tensors.count is " + std::to_string(total->u));
}

}  // namespace basalt
