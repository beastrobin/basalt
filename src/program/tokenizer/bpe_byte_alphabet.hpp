#pragma once
#include "basalt/program/json_scan.hpp"
#include <string>
#include <string_view>
#include <cstdint>
#include <cstddef>
namespace basalt::program::byte_spell {
// the byte-level spelling: a printable byte stands for itself, the others for U+0100 upward in byte order
struct ByteAlphabet {
    int16_t from_cp[324];
    ByteAlphabet() {
        for (auto& v : from_cp) v = -1;
        uint32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            from_cp[plain ? (uint32_t) b : next++] = (int16_t) b;
        }
    }
};

inline const ByteAlphabet& byte_alphabet() {
    static const ByteAlphabet alpha;
    return alpha;
}

inline bool is_pure_byte_alphabet(std::string_view key, const ByteAlphabet& alpha) {
    for (size_t i = 0; i < key.size();) {
        const uint32_t cp = json::next_cp(key, i);
        if (cp >= 324 || alpha.from_cp[cp] < 0) return false;
    }
    return true;
}

// Decodes the pure byte-alphabet prefix of `s[0..n)` into `dst`, advancing `out_n` and returning the input index stopped at.
inline size_t unspell_pure_prefix(const char* s, size_t n, char* dst, size_t& out_n, const ByteAlphabet& alpha) {
    size_t i = 0;
    while (i < n) {
        const uint8_t b = (uint8_t) s[i];
        if ((unsigned) (b - 33u) <= 93u) {
            dst[out_n++] = (char) b;
            ++i;
        } else if ((unsigned) (b - 0xC2u) <= 3u && i + 1 < n) {
            const uint32_t cp = ((uint32_t) (b & 0x1F) << 6) | ((uint8_t) s[i + 1] & 0x3F);
            if (cp < 324 && alpha.from_cp[cp] >= 0) {
                dst[out_n++] = (char) alpha.from_cp[cp];
                i += 2;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    return i;
}

// `key` spelled in the byte alphabet back to bytes; false if a character is outside the alphabet (the key then stands
// for its own UTF-8 bytes)
inline bool unspell(std::string_view key, std::string& out, const ByteAlphabet& alpha) {
    const size_t n = key.size();
    size_t i = 0;
    if (n <= 32) {
        char buf[32] = {};
        size_t out_n = 0;
        i = unspell_pure_prefix(key.data(), n, buf, out_n, alpha);
        out.assign(buf, out_n);
        if (i == n) return true;
    } else if (n <= 256) {
        char buf[256] = {};
        size_t out_n = 0;
        i = unspell_pure_prefix(key.data(), n, buf, out_n, alpha);
        out.assign(buf, out_n);
        if (i == n) return true;
    } else {
        out.clear();
        out.reserve(n);
    }
    bool pure = true;
    while (i < n) {
        const uint32_t cp = json::next_cp(key, i);
        if (cp < 324 && alpha.from_cp[cp] >= 0) out += (char) alpha.from_cp[cp];
        else { pure = false; json::put_utf8(out, cp); }
    }
    return pure;
}

}
