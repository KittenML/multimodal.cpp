// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
// Production text mode: audio.cpp 44ec8089 sanotts session semantics (Apache-2.0, ported): split at sentence ends
// once a chunk has >= budget/4 codepoints or at the budget, bisect a chunk at whitespace when it exceeds the trained
// token limit, and join chunks with 0.20 s (after . ! ?) or 0.08 s of silence. Shared by the standalone server and the
// plugin. Reference mode (the numpy reference) is one pass over the whole text: Frontend::encode(text, 0, false).
#pragma once
#include "frontend.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sano {

inline std::vector<std::string> split_text(const std::string & text, size_t budget) {
    std::vector<std::string> chunks;
    std::string current;
    size_t codepoints = 0;
    const size_t size = text.find_last_not_of(" \t\r\n") + 1;  // trailing blank says nothing (all blank: 0)
    // A leftover with nothing to say fails on its own: a blank one is dropped, a short one ("]", a closing quote, a
    // dash) joins the piece before it, or the first words. shortcut: a run over 16 bytes stays a piece, as before, so
    // that dot leaders are not piled onto a sentence.
    const auto cut = [&] {
        const bool speaks = std::any_of(current.begin(), current.end(), [](unsigned char c) {
            return (c >= '0' && c <= '9') || ((c | 32) >= 'a' && (c | 32) <= 'z') || (c >= 0xC3 && c != 0xE2);
        });
        const bool blank = current.find_first_not_of(" \t\r\n") == std::string::npos;
        codepoints = 0;
        if (!blank && (speaks || current.size() > 16)) chunks.push_back(current);
        else if (!blank && chunks.empty()) return;
        else if (!blank) chunks.back() += current;
        current.clear();
    };
    for (size_t i = 0; i < size;) {
        size_t len = 1;
        const auto lead = static_cast<unsigned char>(text[i]);
        if ((lead & 0xF8U) == 0xF0U) len = 4;
        else if ((lead & 0xF0U) == 0xE0U) len = 3;
        else if ((lead & 0xE0U) == 0xC0U) len = 2;
        len = std::min(len, size - i);
        current.append(text, i, len);
        i += len;
        ++codepoints;
        const bool sentence_end = len == 1 && (text[i - 1] == '.' || text[i - 1] == '!' || text[i - 1] == '?');
        if ((sentence_end && codepoints >= budget / 4) || codepoints >= budget) {
            cut();
        }
    }
    if (!current.empty()) cut();
    if (chunks.empty()) chunks.push_back(text);
    return chunks;
}

inline double boundary_pause_seconds(const std::string & chunk) {
    for (auto it = chunk.rbegin(); it != chunk.rend(); ++it) {
        if (std::isspace(static_cast<unsigned char>(*it)) != 0) continue;
        return (*it == '.' || *it == '!' || *it == '?') ? 0.20 : 0.08;
    }
    return 0.08;
}

// Encodes `chunk`, bisecting at whitespace on TooLong; appends (ids, pause-after seconds) pieces.
// Enc: anything with `std::vector<int32_t> encode(const std::string &, std::string *, bool) const` that throws
// TooLong (the in-process Frontend or the out-of-process G2P helper pool).
template <class Enc>
inline void encode_production(const Enc & fe, const std::string & chunk, int depth,
                              std::vector<std::pair<std::vector<int32_t>, double>> & out) {
    try {
        out.push_back({fe.encode(chunk), 0.0});
    } catch (const TooLong &) {
        const size_t middle = chunk.size() / 2;
        size_t split = std::string::npos;
        for (size_t offset = 0; offset < chunk.size(); ++offset) {
            const size_t after = middle + offset;
            if (after < chunk.size() && chunk[after] == ' ') { split = after; break; }
            if (offset <= middle && chunk[middle - offset] == ' ') { split = middle - offset; break; }
        }
        if (depth >= 8 || split == std::string::npos) throw;
        const std::string left = chunk.substr(0, split), right = chunk.substr(split + 1);
        encode_production(fe, left, depth + 1, out);
        out.back().second = boundary_pause_seconds(left);
        encode_production(fe, right, depth + 1, out);
    }
}

// Whole production-mode text -> pieces (ids) and the silence after each piece in samples (last piece: 0).
template <class Enc>
inline void encode_production_text(const Enc & fe, const std::string & text, int sample_rate,
                                   std::vector<std::vector<int32_t>> * ids, std::vector<int64_t> * pause_samples) {
    std::vector<std::pair<std::vector<int32_t>, double>> pieces;
    const auto chunks = split_text(text, 280);
    for (size_t c = 0; c < chunks.size(); ++c) {
        encode_production(fe, chunks[c], 0, pieces);
        if (c + 1 < chunks.size()) pieces.back().second = boundary_pause_seconds(chunks[c]);
    }
    for (size_t i = 0; i < pieces.size(); ++i) {
        ids->push_back(std::move(pieces[i].first));
        pause_samples->push_back(i + 1 < pieces.size() ? static_cast<int64_t>(std::llround(pieces[i].second * sample_rate)) : 0);
    }
}

}  // namespace sano
