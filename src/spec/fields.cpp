// src/spec/fields.cpp - look up a repeating row's changing fields in the prompt.
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <string>
#include "sol_common_spec.hpp"

namespace basalt::spec {
namespace {
using View = std::string_view;

struct Row {
    static constexpr int limit = 16;
    int n = 0;
    View gap[limit + 1], word[limit];
    bool parse(View s) {
        n = 0;
        if (s.empty() || s.size() > 256) return false;
        auto kind = [](char c) {
            if (c >= '0' && c <= '9') return 1;
            if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return 2;
            return 0;
        };
        for (size_t i = 0; ; ) {
            size_t begin = i;
            while (i < s.size() && !kind(s[i])) {
                if ((unsigned char) s[i] > 126 || (s[i] < ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n')) return false;
                ++i;
            }
            gap[n] = s.substr(begin, i - begin);
            if (i == s.size()) return n > 0;
            if (n == limit) return false;
            begin = i++;
            while (i < s.size() && kind(s[i]) == kind(s[begin])) ++i;
            word[n++] = s.substr(begin, i - begin);
        }
    }
    bool same(const Row& v) const {
        return n == v.n && std::equal(gap, gap + n + 1, v.gap);
    }
};

bool recent(View text, View delim, Row (&ex)[3], View& partial) {
    size_t end = text.rfind(delim);
    if (end == View::npos) return false;
    partial = text.substr(end + delim.size());
    if (partial.size() > 256) return false;
    for (int r = 2; r >= 0; --r) {
        if (end < delim.size()) return false;
        size_t prev = text.rfind(delim, end - delim.size());
        if (prev == View::npos || !ex[r].parse(text.substr(prev + delim.size(), end - prev))) return false;
        if (r < 2 && !ex[r].same(ex[2])) return false;
        end = prev;
    }
    int changes = 0;
    for (int j = 0; j < ex[0].n; ++j)
        changes += ex[0].word[j] != ex[1].word[j] || ex[1].word[j] != ex[2].word[j];
    return changes >= 2;
}

// Find a unique input run and a unique input column per varying field.
// Stable output and punctuation are copied exactly from the last full row.
bool continue_rows(View source, const Row (&ex)[3], View partial, std::string& tail) {
    Row last[3];
    int n = 0;
    bool found = false;
    const Row& e = ex[2];
    while (!source.empty()) {
        const size_t pos = source.find('\n');
        Row& row = last[n % 3];
        const bool parsed = row.parse(source.substr(0, pos));
        source.remove_prefix(pos == View::npos ? source.size() : pos + 1);
        if (!parsed) { n = 0; continue; }
        if (++n < 3 || !row.same(last[n % 3]) || !row.same(last[(n + 1) % 3])) continue;
        int candidate[Row::limit];
        bool ok = true, ambiguous = false;
        for (int j = 0; j < e.n && ok; ++j) {
            candidate[j] = -1;
            if (ex[0].word[j] == e.word[j] && ex[1].word[j] == e.word[j]) continue;
            for (int i = 0; i < row.n; ++i) {
                if (row.word[i] != e.word[j] || last[n % 3].word[i] != ex[0].word[j] ||
                    last[(n + 1) % 3].word[i] != ex[1].word[j]) continue;
                if (candidate[j] >= 0) ambiguous = true;
                candidate[j] = i;
            }
            if (candidate[j] < 0) ok = false;
        }
        if (!ok) continue;
        if (ambiguous || found) return false;
        found = true;
        tail.clear();
        View ahead = source;
        for (int r = 0; !ahead.empty() && r < 8 && tail.size() < 512; ++r) {
            size_t stop = ahead.find('\n');
            Row next;
            if (!next.parse(ahead.substr(0, stop)) || !row.same(next)) break;
            for (int j = 0; j < e.n; ++j) {
                tail.append(e.gap[j]);
                tail.append(candidate[j] < 0 ? e.word[j] : next.word[candidate[j]]);
            }
            tail.append(e.gap[e.n]);
            if (stop == View::npos) break;
            ahead.remove_prefix(stop + 1);
        }
    }
    if (!found || tail.size() <= partial.size() || tail.compare(0, partial.size(), partial) != 0) return false;
    tail.erase(0, partial.size());
    return true;
}

}  // namespace

// Use only committed history. Recompute after a stop, edit or change of request.
int SuffixDrafter::propose_fields(size_t generated, int cap, int32_t* out,
                                  const std::function<View(int32_t)>& bytes,
                                  const std::function<bool(View, std::vector<int32_t>&)>& encode) const {
    if (!out || cap < 7 || generated < 24 || generated > hist_.size()) return 0;
    const size_t prompt = hist_.size() - generated;
    if (prompt < 20) return 0;
    const int n = (int) std::min<size_t>(generated, 192);
    const int32_t* end = hist_.data() + hist_.size();
    int lines = 0, records = 0, kept = 0;
    for (; kept < n; ++kept) {
        const View t = bytes(end[-1 - kept]);
        if (t.empty()) break;
        lines += t.find('\n') != View::npos;
        records += t.find('}') != View::npos;
        if (lines >= 4 || records >= 4) break;
    }
    if (lines < 4 && records < 4) return 0;
    std::string out_text;
    for (int i = kept; i >= 0; --i) out_text.append(bytes(end[-1 - i]));
    std::string source;
    bool built = false;
    const auto build_source = [&] {
        if (!built) {
            built = true;
            for (size_t i = prompt - std::min<size_t>(prompt, 4096); i < prompt; ++i) {
                const View t = bytes(hist_[i]);
                if (t.empty()) source.append("\n\n");   // a control token breaks the input run
                else source.append(t);
                if (source.size() > 32768) return false;
            }
        }
        return source.size() <= 32768;
    };
    std::string tail;
    View suffix;
    bool from_blood = false;
#ifdef BLOOD_SOL_COMMON_SPEC
    std::array<uint64_t, 1 + sol::kFieldOutputLimit / sizeof(uint64_t)> field_result{};
    if (sol::enabled() && out_text.size() <= sol::kFieldInputLimit) {
        if (!build_source()) return 0;
        const std::array<uint64_t, 2> a{sol::Fields, (uint64_t) ((lines >= 4 ? 1 : 0) | (records >= 4 ? 2 : 0))};
        if (sol::dispatch(a, std::as_bytes(std::span{source.data(), source.size()}),
                          std::as_bytes(std::span{out_text.data(), out_text.size()}),
                          std::as_writable_bytes(std::span{field_result})) == sol::Status::Ok &&
            field_result[0] <= 512) {
            sol::consumed(sol::Fields);
            if (field_result[0] == 0) return 0;
            from_blood = true;
            suffix = View(reinterpret_cast<const char*>(field_result.data() + 1), (size_t) field_result[0]);
        }
    }
#endif
    if (!from_blood) {
        Row ex[3];
        View partial;
        if (!(lines >= 4 && recent(out_text, "\n", ex, partial)) &&
            !(records >= 4 && recent(out_text, "},", ex, partial))) return 0;
        if (!build_source() || !continue_rows(source, ex, partial, tail)) return 0;
        suffix = View(tail).substr(0, 512);
    }
    std::vector<int32_t> ids;
    if (!encode(suffix, ids)) return 0;
    const int avail = (int) std::min((size_t) cap, ids.size());
    const int k = avail >= 31 ? 31 : avail >= 15 ? 15 : avail >= 11 ? 11 : avail >= 7 ? 7 : 0;
    for (int i = 0; i < k; ++i)
        if (ids[i] < 0 || bytes(ids[i]).empty()) return 0;
    std::copy_n(ids.begin(), k, out);
    return k;
}

}  // namespace basalt::spec
