// SPDX-License-Identifier: Apache-2.0
// Sano piperlite text front end.
//
// Ported from audio.cpp (Copyright 2026 ShugoAI LLC, Apache-2.0) at pin
// 44ec8089ca2298a08283939bb1900bac954c0327:
//   src/community_models/sanotts/frontend.cpp (piperlite path)
//   src/framework/text/espeak_phonemizer.cpp (dynamic eSpeak-ng binding)
// Kept behaviour-identical so token ids match the audio.cpp bar on the same
// request. Changes: no ggml/engine dependencies; one process-wide eSpeak lock.
#include "frontend.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <filesystem>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace sano {
namespace {

// IPA output (0x02) with '_' as the phoneme separator in bits 8..23:
// phonemizer's untied phonemes_mode, used by the piperlite voices.
constexpr int kEspeakPhonemesIpaUnderscore = 0x02 | ('_' << 8);

void replace_all(std::string & value, std::string_view from, std::string_view to) {
    if (from.empty()) return;
    size_t position = 0;
    while ((position = value.find(from, position)) != std::string::npos) {
        value.replace(position, from.size(), to);
        position += to.size();
    }
}

// spliced back afterwards, so marks like "," and "." survive as tokens (the
// model was trained with them). This reproduces phonemizer's Punctuation
// class for the fixed marks and separator this model uses.

constexpr std::string_view kPunctuationMarks = "!'(),-.:;?\"";

bool is_punctuation_mark(char ch) {
    return kPunctuationMarks.find(ch) != std::string_view::npos;
}

bool is_ascii_space(char ch) {
    return std::isspace(static_cast<unsigned char>(ch)) != 0;
}

struct MarkIndex {
    std::string mark;
    char position = 'I';   // B(egin), E(nd), I(nside), A(lone)
};

/** Matches of phonemizer's (\s*[marks]+\s*)+ -- maximal runs of spaces and
 *  marks that contain at least one mark. */
std::vector<std::pair<size_t, size_t>> find_mark_runs(const std::string & line) {
    std::vector<std::pair<size_t, size_t>> runs;
    size_t i = 0;
    while (i < line.size()) {
        if (!is_ascii_space(line[i]) && !is_punctuation_mark(line[i])) {
            ++i;
            continue;
        }
        size_t end = i;
        bool has_mark = false;
        while (end < line.size() &&
               (is_ascii_space(line[end]) || is_punctuation_mark(line[end]))) {
            has_mark = has_mark || is_punctuation_mark(line[end]);
            ++end;
        }
        if (has_mark) {
            runs.emplace_back(i, end);
        }
        i = end;
    }
    return runs;
}

/** Punctuation._preserve_line: chunks without punctuation + ordered marks.
 *  Empty chunks are filtered, as Punctuation.preserve() does. */
std::pair<std::vector<std::string>, std::vector<MarkIndex>> preserve_punctuation(
    const std::string & line) {
    const auto runs = find_mark_runs(line);
    if (runs.empty()) {
        return {{line}, {}};
    }
    if (runs.size() == 1 && runs[0].first == 0 && runs[0].second == line.size()) {
        return {{}, {{line, 'A'}}};
    }
    std::vector<MarkIndex> marks;
    marks.reserve(runs.size());
    for (size_t index = 0; index < runs.size(); ++index) {
        const auto & run = runs[index];
        char position = 'I';
        if (index == 0 && run.first == 0) {
            position = 'B';
        } else if (index + 1 == runs.size() && run.second == line.size()) {
            position = 'E';
        }
        marks.push_back({line.substr(run.first, run.second - run.first), position});
    }
    // The find-first split dance, exactly as the Python does it.
    std::vector<std::string> chunks;
    std::string rest = line;
    for (const auto & mark : marks) {
        const size_t at = rest.find(mark.mark);
        if (at == std::string::npos) {
            chunks.push_back(rest);
            rest.clear();
            continue;
        }
        chunks.push_back(rest.substr(0, at));
        rest.erase(0, at + mark.mark.size());
    }
    chunks.push_back(rest);
    chunks.erase(
        std::remove_if(chunks.begin(), chunks.end(),
                       [](const std::string & chunk) { return chunk.empty(); }),
        chunks.end());
    return {std::move(chunks), std::move(marks)};
}

/** Punctuation.restore for a single line, sep.word = " ", strip = False. */
std::string restore_punctuation(
    std::vector<std::string> chunk_phonemes,
    std::vector<MarkIndex> marks) {
    std::deque<std::string> text(chunk_phonemes.begin(), chunk_phonemes.end());
    std::deque<MarkIndex> pending(marks.begin(), marks.end());
    std::vector<std::string> out;
    size_t pos = 0;
    while (!text.empty() || !pending.empty()) {
        if (pending.empty()) {
            for (auto & line : text) {
                if (line.empty() || line.back() != ' ') {
                    line.push_back(' ');
                }
                out.push_back(std::move(line));
            }
            text.clear();
        } else if (text.empty()) {
            std::string joined;
            for (const auto & mark : pending) {
                joined += mark.mark;
            }
            out.push_back(std::move(joined));
            pending.clear();
        } else if (pos == 0) {   // single line: every mark carries index 0
            const auto current = pending.front();
            pending.pop_front();
            if (!text.front().empty() && text.front().back() == ' ') {
                text.front().pop_back();
            }
            const bool mark_ends_with_sep =
                !current.mark.empty() && current.mark.back() == ' ';
            if (current.position == 'B') {
                text.front() = current.mark + text.front();
            } else if (current.position == 'E') {
                out.push_back(text.front() + current.mark + (mark_ends_with_sep ? "" : " "));
                text.pop_front();
                ++pos;
            } else if (current.position == 'A') {
                out.push_back(current.mark + (mark_ends_with_sep ? "" : " "));
                ++pos;
            } else {   // 'I'
                if (text.size() == 1) {
                    text.front() += current.mark;
                } else {
                    auto first = std::move(text.front());
                    text.pop_front();
                    text.front() = first + current.mark + text.front();
                }
            }
        } else {
            auto & line = text.front();
            if (line.empty() || line.back() != ' ') {
                line.push_back(' ');
            }
            out.push_back(std::move(line));
            text.pop_front();
            ++pos;
        }
    }
    // phonemizer would return these as separate lines and the reference
    // takes the first; a single input line produces one in practice.
    std::string result;
    for (const auto & line : out) {
        result += line;
    }
    return result;
}

/** phonemizer EspeakBackend._postprocess_line with tie enabled,
 *  with_stress=True, strip=False, word separator " ", phone separator "". */
std::string postprocess_espeak_line(std::string line) {
    const auto not_space = [](unsigned char ch) { return std::isspace(ch) == 0; };
    line.erase(line.begin(), std::find_if(line.begin(), line.end(), not_space));
    line.erase(std::find_if(line.rbegin(), line.rend(), not_space).base(), line.end());
    std::replace(line.begin(), line.end(), '\n', ' ');
    replace_all(line, "  ", " ");
    // espeak-ng#694: stray '_' separators at word ends
    std::string squeezed;
    squeezed.reserve(line.size());
    for (const char ch : line) {
        if (ch == '_' && !squeezed.empty() && squeezed.back() == '_') {
            continue;
        }
        squeezed.push_back(ch);
    }
    line = std::move(squeezed);
    replace_all(line, "_ ", " ");
    // language_switch="remove-flags": strip espeak's (lang) switch flags
    if (line.find('(') != std::string::npos) {
        std::string unflagged;
        size_t at = 0;
        while (at < line.size()) {
            if (line[at] == '(') {
                const size_t close = line.find(')', at + 1);
                if (close != std::string::npos) {
                    at = close + 1;
                    continue;
                }
            }
            unflagged.push_back(line[at++]);
        }
        line = std::move(unflagged);
    }
    if (line.empty()) {
        return line;
    }
    // per word: strip, drop in-word '_' (phone separator is empty), append " "
    std::string out;
    size_t start = 0;
    while (start <= line.size()) {
        size_t end = line.find(' ', start);
        if (end == std::string::npos) {
            end = line.size();
        }
        std::string word = line.substr(start, end - start);
        word.erase(std::remove(word.begin(), word.end(), '_'), word.end());
        out += word;
        out.push_back(' ');
        if (end == line.size()) {
            break;
        }
        start = end + 1;
    }
    return out;
}


// ---- NFD decomposition for the Piper codepoint mapping -------------------
//
// piper normalizes the phonemized string with NFD before mapping each
// codepoint through phoneme_id_map. eSpeak-ng's IPA output for the shipped
// languages is already NFD-normal (probed over en/vi/id corpora), so this
// table only has to cover precomposed Latin letters that could slip through;
// characters outside it pass through unchanged, and an unmapped codepoint is
// skipped exactly as piper skips it. The framework's NFKD normalizer is NOT
// usable here: compatibility decomposition rewrites IPA modifier letters.

// Canonical (NFD) decompositions for Latin-1/Extended and Vietnamese
// precomposed letters -- everything eSpeak-ng can plausibly emit in IPA
// mode. Generated from Python unicodedata (Unicode 15); canonical
// decompositions are stable across Unicode versions by policy.
struct NfdEntry { uint32_t composed; uint32_t parts[3]; };
constexpr NfdEntry kNfdEntries[] = {
    {0x00C0, {0x0041, 0x0300, 0x0000}},
    {0x00C1, {0x0041, 0x0301, 0x0000}},
    {0x00C2, {0x0041, 0x0302, 0x0000}},
    {0x00C3, {0x0041, 0x0303, 0x0000}},
    {0x00C4, {0x0041, 0x0308, 0x0000}},
    {0x00C5, {0x0041, 0x030A, 0x0000}},
    {0x00C7, {0x0043, 0x0327, 0x0000}},
    {0x00C8, {0x0045, 0x0300, 0x0000}},
    {0x00C9, {0x0045, 0x0301, 0x0000}},
    {0x00CA, {0x0045, 0x0302, 0x0000}},
    {0x00CB, {0x0045, 0x0308, 0x0000}},
    {0x00CC, {0x0049, 0x0300, 0x0000}},
    {0x00CD, {0x0049, 0x0301, 0x0000}},
    {0x00CE, {0x0049, 0x0302, 0x0000}},
    {0x00CF, {0x0049, 0x0308, 0x0000}},
    {0x00D1, {0x004E, 0x0303, 0x0000}},
    {0x00D2, {0x004F, 0x0300, 0x0000}},
    {0x00D3, {0x004F, 0x0301, 0x0000}},
    {0x00D4, {0x004F, 0x0302, 0x0000}},
    {0x00D5, {0x004F, 0x0303, 0x0000}},
    {0x00D6, {0x004F, 0x0308, 0x0000}},
    {0x00D9, {0x0055, 0x0300, 0x0000}},
    {0x00DA, {0x0055, 0x0301, 0x0000}},
    {0x00DB, {0x0055, 0x0302, 0x0000}},
    {0x00DC, {0x0055, 0x0308, 0x0000}},
    {0x00DD, {0x0059, 0x0301, 0x0000}},
    {0x00E0, {0x0061, 0x0300, 0x0000}},
    {0x00E1, {0x0061, 0x0301, 0x0000}},
    {0x00E2, {0x0061, 0x0302, 0x0000}},
    {0x00E3, {0x0061, 0x0303, 0x0000}},
    {0x00E4, {0x0061, 0x0308, 0x0000}},
    {0x00E5, {0x0061, 0x030A, 0x0000}},
    {0x00E7, {0x0063, 0x0327, 0x0000}},
    {0x00E8, {0x0065, 0x0300, 0x0000}},
    {0x00E9, {0x0065, 0x0301, 0x0000}},
    {0x00EA, {0x0065, 0x0302, 0x0000}},
    {0x00EB, {0x0065, 0x0308, 0x0000}},
    {0x00EC, {0x0069, 0x0300, 0x0000}},
    {0x00ED, {0x0069, 0x0301, 0x0000}},
    {0x00EE, {0x0069, 0x0302, 0x0000}},
    {0x00EF, {0x0069, 0x0308, 0x0000}},
    {0x00F1, {0x006E, 0x0303, 0x0000}},
    {0x00F2, {0x006F, 0x0300, 0x0000}},
    {0x00F3, {0x006F, 0x0301, 0x0000}},
    {0x00F4, {0x006F, 0x0302, 0x0000}},
    {0x00F5, {0x006F, 0x0303, 0x0000}},
    {0x00F6, {0x006F, 0x0308, 0x0000}},
    {0x00F9, {0x0075, 0x0300, 0x0000}},
    {0x00FA, {0x0075, 0x0301, 0x0000}},
    {0x00FB, {0x0075, 0x0302, 0x0000}},
    {0x00FC, {0x0075, 0x0308, 0x0000}},
    {0x00FD, {0x0079, 0x0301, 0x0000}},
    {0x00FF, {0x0079, 0x0308, 0x0000}},
    {0x0100, {0x0041, 0x0304, 0x0000}},
    {0x0101, {0x0061, 0x0304, 0x0000}},
    {0x0102, {0x0041, 0x0306, 0x0000}},
    {0x0103, {0x0061, 0x0306, 0x0000}},
    {0x0104, {0x0041, 0x0328, 0x0000}},
    {0x0105, {0x0061, 0x0328, 0x0000}},
    {0x0106, {0x0043, 0x0301, 0x0000}},
    {0x0107, {0x0063, 0x0301, 0x0000}},
    {0x0108, {0x0043, 0x0302, 0x0000}},
    {0x0109, {0x0063, 0x0302, 0x0000}},
    {0x010A, {0x0043, 0x0307, 0x0000}},
    {0x010B, {0x0063, 0x0307, 0x0000}},
    {0x010C, {0x0043, 0x030C, 0x0000}},
    {0x010D, {0x0063, 0x030C, 0x0000}},
    {0x010E, {0x0044, 0x030C, 0x0000}},
    {0x010F, {0x0064, 0x030C, 0x0000}},
    {0x0112, {0x0045, 0x0304, 0x0000}},
    {0x0113, {0x0065, 0x0304, 0x0000}},
    {0x0114, {0x0045, 0x0306, 0x0000}},
    {0x0115, {0x0065, 0x0306, 0x0000}},
    {0x0116, {0x0045, 0x0307, 0x0000}},
    {0x0117, {0x0065, 0x0307, 0x0000}},
    {0x0118, {0x0045, 0x0328, 0x0000}},
    {0x0119, {0x0065, 0x0328, 0x0000}},
    {0x011A, {0x0045, 0x030C, 0x0000}},
    {0x011B, {0x0065, 0x030C, 0x0000}},
    {0x011C, {0x0047, 0x0302, 0x0000}},
    {0x011D, {0x0067, 0x0302, 0x0000}},
    {0x011E, {0x0047, 0x0306, 0x0000}},
    {0x011F, {0x0067, 0x0306, 0x0000}},
    {0x0120, {0x0047, 0x0307, 0x0000}},
    {0x0121, {0x0067, 0x0307, 0x0000}},
    {0x0122, {0x0047, 0x0327, 0x0000}},
    {0x0123, {0x0067, 0x0327, 0x0000}},
    {0x0124, {0x0048, 0x0302, 0x0000}},
    {0x0125, {0x0068, 0x0302, 0x0000}},
    {0x0128, {0x0049, 0x0303, 0x0000}},
    {0x0129, {0x0069, 0x0303, 0x0000}},
    {0x012A, {0x0049, 0x0304, 0x0000}},
    {0x012B, {0x0069, 0x0304, 0x0000}},
    {0x012C, {0x0049, 0x0306, 0x0000}},
    {0x012D, {0x0069, 0x0306, 0x0000}},
    {0x012E, {0x0049, 0x0328, 0x0000}},
    {0x012F, {0x0069, 0x0328, 0x0000}},
    {0x0130, {0x0049, 0x0307, 0x0000}},
    {0x0134, {0x004A, 0x0302, 0x0000}},
    {0x0135, {0x006A, 0x0302, 0x0000}},
    {0x0136, {0x004B, 0x0327, 0x0000}},
    {0x0137, {0x006B, 0x0327, 0x0000}},
    {0x0139, {0x004C, 0x0301, 0x0000}},
    {0x013A, {0x006C, 0x0301, 0x0000}},
    {0x013B, {0x004C, 0x0327, 0x0000}},
    {0x013C, {0x006C, 0x0327, 0x0000}},
    {0x013D, {0x004C, 0x030C, 0x0000}},
    {0x013E, {0x006C, 0x030C, 0x0000}},
    {0x0143, {0x004E, 0x0301, 0x0000}},
    {0x0144, {0x006E, 0x0301, 0x0000}},
    {0x0145, {0x004E, 0x0327, 0x0000}},
    {0x0146, {0x006E, 0x0327, 0x0000}},
    {0x0147, {0x004E, 0x030C, 0x0000}},
    {0x0148, {0x006E, 0x030C, 0x0000}},
    {0x014C, {0x004F, 0x0304, 0x0000}},
    {0x014D, {0x006F, 0x0304, 0x0000}},
    {0x014E, {0x004F, 0x0306, 0x0000}},
    {0x014F, {0x006F, 0x0306, 0x0000}},
    {0x0150, {0x004F, 0x030B, 0x0000}},
    {0x0151, {0x006F, 0x030B, 0x0000}},
    {0x0154, {0x0052, 0x0301, 0x0000}},
    {0x0155, {0x0072, 0x0301, 0x0000}},
    {0x0156, {0x0052, 0x0327, 0x0000}},
    {0x0157, {0x0072, 0x0327, 0x0000}},
    {0x0158, {0x0052, 0x030C, 0x0000}},
    {0x0159, {0x0072, 0x030C, 0x0000}},
    {0x015A, {0x0053, 0x0301, 0x0000}},
    {0x015B, {0x0073, 0x0301, 0x0000}},
    {0x015C, {0x0053, 0x0302, 0x0000}},
    {0x015D, {0x0073, 0x0302, 0x0000}},
    {0x015E, {0x0053, 0x0327, 0x0000}},
    {0x015F, {0x0073, 0x0327, 0x0000}},
    {0x0160, {0x0053, 0x030C, 0x0000}},
    {0x0161, {0x0073, 0x030C, 0x0000}},
    {0x0162, {0x0054, 0x0327, 0x0000}},
    {0x0163, {0x0074, 0x0327, 0x0000}},
    {0x0164, {0x0054, 0x030C, 0x0000}},
    {0x0165, {0x0074, 0x030C, 0x0000}},
    {0x0168, {0x0055, 0x0303, 0x0000}},
    {0x0169, {0x0075, 0x0303, 0x0000}},
    {0x016A, {0x0055, 0x0304, 0x0000}},
    {0x016B, {0x0075, 0x0304, 0x0000}},
    {0x016C, {0x0055, 0x0306, 0x0000}},
    {0x016D, {0x0075, 0x0306, 0x0000}},
    {0x016E, {0x0055, 0x030A, 0x0000}},
    {0x016F, {0x0075, 0x030A, 0x0000}},
    {0x0170, {0x0055, 0x030B, 0x0000}},
    {0x0171, {0x0075, 0x030B, 0x0000}},
    {0x0172, {0x0055, 0x0328, 0x0000}},
    {0x0173, {0x0075, 0x0328, 0x0000}},
    {0x0174, {0x0057, 0x0302, 0x0000}},
    {0x0175, {0x0077, 0x0302, 0x0000}},
    {0x0176, {0x0059, 0x0302, 0x0000}},
    {0x0177, {0x0079, 0x0302, 0x0000}},
    {0x0178, {0x0059, 0x0308, 0x0000}},
    {0x0179, {0x005A, 0x0301, 0x0000}},
    {0x017A, {0x007A, 0x0301, 0x0000}},
    {0x017B, {0x005A, 0x0307, 0x0000}},
    {0x017C, {0x007A, 0x0307, 0x0000}},
    {0x017D, {0x005A, 0x030C, 0x0000}},
    {0x017E, {0x007A, 0x030C, 0x0000}},
    {0x1E00, {0x0041, 0x0325, 0x0000}},
    {0x1E01, {0x0061, 0x0325, 0x0000}},
    {0x1E02, {0x0042, 0x0307, 0x0000}},
    {0x1E03, {0x0062, 0x0307, 0x0000}},
    {0x1E04, {0x0042, 0x0323, 0x0000}},
    {0x1E05, {0x0062, 0x0323, 0x0000}},
    {0x1E06, {0x0042, 0x0331, 0x0000}},
    {0x1E07, {0x0062, 0x0331, 0x0000}},
    {0x1E08, {0x0043, 0x0327, 0x0301}},
    {0x1E09, {0x0063, 0x0327, 0x0301}},
    {0x1E0A, {0x0044, 0x0307, 0x0000}},
    {0x1E0B, {0x0064, 0x0307, 0x0000}},
    {0x1E0C, {0x0044, 0x0323, 0x0000}},
    {0x1E0D, {0x0064, 0x0323, 0x0000}},
    {0x1E0E, {0x0044, 0x0331, 0x0000}},
    {0x1E0F, {0x0064, 0x0331, 0x0000}},
    {0x1E10, {0x0044, 0x0327, 0x0000}},
    {0x1E11, {0x0064, 0x0327, 0x0000}},
    {0x1E12, {0x0044, 0x032D, 0x0000}},
    {0x1E13, {0x0064, 0x032D, 0x0000}},
    {0x1E14, {0x0045, 0x0304, 0x0300}},
    {0x1E15, {0x0065, 0x0304, 0x0300}},
    {0x1E16, {0x0045, 0x0304, 0x0301}},
    {0x1E17, {0x0065, 0x0304, 0x0301}},
    {0x1E18, {0x0045, 0x032D, 0x0000}},
    {0x1E19, {0x0065, 0x032D, 0x0000}},
    {0x1E1A, {0x0045, 0x0330, 0x0000}},
    {0x1E1B, {0x0065, 0x0330, 0x0000}},
    {0x1E1C, {0x0045, 0x0327, 0x0306}},
    {0x1E1D, {0x0065, 0x0327, 0x0306}},
    {0x1E1E, {0x0046, 0x0307, 0x0000}},
    {0x1E1F, {0x0066, 0x0307, 0x0000}},
    {0x1E20, {0x0047, 0x0304, 0x0000}},
    {0x1E21, {0x0067, 0x0304, 0x0000}},
    {0x1E22, {0x0048, 0x0307, 0x0000}},
    {0x1E23, {0x0068, 0x0307, 0x0000}},
    {0x1E24, {0x0048, 0x0323, 0x0000}},
    {0x1E25, {0x0068, 0x0323, 0x0000}},
    {0x1E26, {0x0048, 0x0308, 0x0000}},
    {0x1E27, {0x0068, 0x0308, 0x0000}},
    {0x1E28, {0x0048, 0x0327, 0x0000}},
    {0x1E29, {0x0068, 0x0327, 0x0000}},
    {0x1E2A, {0x0048, 0x032E, 0x0000}},
    {0x1E2B, {0x0068, 0x032E, 0x0000}},
    {0x1E2C, {0x0049, 0x0330, 0x0000}},
    {0x1E2D, {0x0069, 0x0330, 0x0000}},
    {0x1E2E, {0x0049, 0x0308, 0x0301}},
    {0x1E2F, {0x0069, 0x0308, 0x0301}},
    {0x1E30, {0x004B, 0x0301, 0x0000}},
    {0x1E31, {0x006B, 0x0301, 0x0000}},
    {0x1E32, {0x004B, 0x0323, 0x0000}},
    {0x1E33, {0x006B, 0x0323, 0x0000}},
    {0x1E34, {0x004B, 0x0331, 0x0000}},
    {0x1E35, {0x006B, 0x0331, 0x0000}},
    {0x1E36, {0x004C, 0x0323, 0x0000}},
    {0x1E37, {0x006C, 0x0323, 0x0000}},
    {0x1E38, {0x004C, 0x0323, 0x0304}},
    {0x1E39, {0x006C, 0x0323, 0x0304}},
    {0x1E3A, {0x004C, 0x0331, 0x0000}},
    {0x1E3B, {0x006C, 0x0331, 0x0000}},
    {0x1E3C, {0x004C, 0x032D, 0x0000}},
    {0x1E3D, {0x006C, 0x032D, 0x0000}},
    {0x1E3E, {0x004D, 0x0301, 0x0000}},
    {0x1E3F, {0x006D, 0x0301, 0x0000}},
    {0x1E40, {0x004D, 0x0307, 0x0000}},
    {0x1E41, {0x006D, 0x0307, 0x0000}},
    {0x1E42, {0x004D, 0x0323, 0x0000}},
    {0x1E43, {0x006D, 0x0323, 0x0000}},
    {0x1E44, {0x004E, 0x0307, 0x0000}},
    {0x1E45, {0x006E, 0x0307, 0x0000}},
    {0x1E46, {0x004E, 0x0323, 0x0000}},
    {0x1E47, {0x006E, 0x0323, 0x0000}},
    {0x1E48, {0x004E, 0x0331, 0x0000}},
    {0x1E49, {0x006E, 0x0331, 0x0000}},
    {0x1E4A, {0x004E, 0x032D, 0x0000}},
    {0x1E4B, {0x006E, 0x032D, 0x0000}},
    {0x1E4C, {0x004F, 0x0303, 0x0301}},
    {0x1E4D, {0x006F, 0x0303, 0x0301}},
    {0x1E4E, {0x004F, 0x0303, 0x0308}},
    {0x1E4F, {0x006F, 0x0303, 0x0308}},
    {0x1E50, {0x004F, 0x0304, 0x0300}},
    {0x1E51, {0x006F, 0x0304, 0x0300}},
    {0x1E52, {0x004F, 0x0304, 0x0301}},
    {0x1E53, {0x006F, 0x0304, 0x0301}},
    {0x1E54, {0x0050, 0x0301, 0x0000}},
    {0x1E55, {0x0070, 0x0301, 0x0000}},
    {0x1E56, {0x0050, 0x0307, 0x0000}},
    {0x1E57, {0x0070, 0x0307, 0x0000}},
    {0x1E58, {0x0052, 0x0307, 0x0000}},
    {0x1E59, {0x0072, 0x0307, 0x0000}},
    {0x1E5A, {0x0052, 0x0323, 0x0000}},
    {0x1E5B, {0x0072, 0x0323, 0x0000}},
    {0x1E5C, {0x0052, 0x0323, 0x0304}},
    {0x1E5D, {0x0072, 0x0323, 0x0304}},
    {0x1E5E, {0x0052, 0x0331, 0x0000}},
    {0x1E5F, {0x0072, 0x0331, 0x0000}},
    {0x1E60, {0x0053, 0x0307, 0x0000}},
    {0x1E61, {0x0073, 0x0307, 0x0000}},
    {0x1E62, {0x0053, 0x0323, 0x0000}},
    {0x1E63, {0x0073, 0x0323, 0x0000}},
    {0x1E64, {0x0053, 0x0301, 0x0307}},
    {0x1E65, {0x0073, 0x0301, 0x0307}},
    {0x1E66, {0x0053, 0x030C, 0x0307}},
    {0x1E67, {0x0073, 0x030C, 0x0307}},
    {0x1E68, {0x0053, 0x0323, 0x0307}},
    {0x1E69, {0x0073, 0x0323, 0x0307}},
    {0x1E6A, {0x0054, 0x0307, 0x0000}},
    {0x1E6B, {0x0074, 0x0307, 0x0000}},
    {0x1E6C, {0x0054, 0x0323, 0x0000}},
    {0x1E6D, {0x0074, 0x0323, 0x0000}},
    {0x1E6E, {0x0054, 0x0331, 0x0000}},
    {0x1E6F, {0x0074, 0x0331, 0x0000}},
    {0x1E70, {0x0054, 0x032D, 0x0000}},
    {0x1E71, {0x0074, 0x032D, 0x0000}},
    {0x1E72, {0x0055, 0x0324, 0x0000}},
    {0x1E73, {0x0075, 0x0324, 0x0000}},
    {0x1E74, {0x0055, 0x0330, 0x0000}},
    {0x1E75, {0x0075, 0x0330, 0x0000}},
    {0x1E76, {0x0055, 0x032D, 0x0000}},
    {0x1E77, {0x0075, 0x032D, 0x0000}},
    {0x1E78, {0x0055, 0x0303, 0x0301}},
    {0x1E79, {0x0075, 0x0303, 0x0301}},
    {0x1E7A, {0x0055, 0x0304, 0x0308}},
    {0x1E7B, {0x0075, 0x0304, 0x0308}},
    {0x1E7C, {0x0056, 0x0303, 0x0000}},
    {0x1E7D, {0x0076, 0x0303, 0x0000}},
    {0x1E7E, {0x0056, 0x0323, 0x0000}},
    {0x1E7F, {0x0076, 0x0323, 0x0000}},
    {0x1E80, {0x0057, 0x0300, 0x0000}},
    {0x1E81, {0x0077, 0x0300, 0x0000}},
    {0x1E82, {0x0057, 0x0301, 0x0000}},
    {0x1E83, {0x0077, 0x0301, 0x0000}},
    {0x1E84, {0x0057, 0x0308, 0x0000}},
    {0x1E85, {0x0077, 0x0308, 0x0000}},
    {0x1E86, {0x0057, 0x0307, 0x0000}},
    {0x1E87, {0x0077, 0x0307, 0x0000}},
    {0x1E88, {0x0057, 0x0323, 0x0000}},
    {0x1E89, {0x0077, 0x0323, 0x0000}},
    {0x1E8A, {0x0058, 0x0307, 0x0000}},
    {0x1E8B, {0x0078, 0x0307, 0x0000}},
    {0x1E8C, {0x0058, 0x0308, 0x0000}},
    {0x1E8D, {0x0078, 0x0308, 0x0000}},
    {0x1E8E, {0x0059, 0x0307, 0x0000}},
    {0x1E8F, {0x0079, 0x0307, 0x0000}},
    {0x1E90, {0x005A, 0x0302, 0x0000}},
    {0x1E91, {0x007A, 0x0302, 0x0000}},
    {0x1E92, {0x005A, 0x0323, 0x0000}},
    {0x1E93, {0x007A, 0x0323, 0x0000}},
    {0x1E94, {0x005A, 0x0331, 0x0000}},
    {0x1E95, {0x007A, 0x0331, 0x0000}},
    {0x1E96, {0x0068, 0x0331, 0x0000}},
    {0x1E97, {0x0074, 0x0308, 0x0000}},
    {0x1E98, {0x0077, 0x030A, 0x0000}},
    {0x1E99, {0x0079, 0x030A, 0x0000}},
    {0x1E9B, {0x017F, 0x0307, 0x0000}},
    {0x1EA0, {0x0041, 0x0323, 0x0000}},
    {0x1EA1, {0x0061, 0x0323, 0x0000}},
    {0x1EA2, {0x0041, 0x0309, 0x0000}},
    {0x1EA3, {0x0061, 0x0309, 0x0000}},
    {0x1EA4, {0x0041, 0x0302, 0x0301}},
    {0x1EA5, {0x0061, 0x0302, 0x0301}},
    {0x1EA6, {0x0041, 0x0302, 0x0300}},
    {0x1EA7, {0x0061, 0x0302, 0x0300}},
    {0x1EA8, {0x0041, 0x0302, 0x0309}},
    {0x1EA9, {0x0061, 0x0302, 0x0309}},
    {0x1EAA, {0x0041, 0x0302, 0x0303}},
    {0x1EAB, {0x0061, 0x0302, 0x0303}},
    {0x1EAC, {0x0041, 0x0323, 0x0302}},
    {0x1EAD, {0x0061, 0x0323, 0x0302}},
    {0x1EAE, {0x0041, 0x0306, 0x0301}},
    {0x1EAF, {0x0061, 0x0306, 0x0301}},
    {0x1EB0, {0x0041, 0x0306, 0x0300}},
    {0x1EB1, {0x0061, 0x0306, 0x0300}},
    {0x1EB2, {0x0041, 0x0306, 0x0309}},
    {0x1EB3, {0x0061, 0x0306, 0x0309}},
    {0x1EB4, {0x0041, 0x0306, 0x0303}},
    {0x1EB5, {0x0061, 0x0306, 0x0303}},
    {0x1EB6, {0x0041, 0x0323, 0x0306}},
    {0x1EB7, {0x0061, 0x0323, 0x0306}},
    {0x1EB8, {0x0045, 0x0323, 0x0000}},
    {0x1EB9, {0x0065, 0x0323, 0x0000}},
    {0x1EBA, {0x0045, 0x0309, 0x0000}},
    {0x1EBB, {0x0065, 0x0309, 0x0000}},
    {0x1EBC, {0x0045, 0x0303, 0x0000}},
    {0x1EBD, {0x0065, 0x0303, 0x0000}},
    {0x1EBE, {0x0045, 0x0302, 0x0301}},
    {0x1EBF, {0x0065, 0x0302, 0x0301}},
    {0x1EC0, {0x0045, 0x0302, 0x0300}},
    {0x1EC1, {0x0065, 0x0302, 0x0300}},
    {0x1EC2, {0x0045, 0x0302, 0x0309}},
    {0x1EC3, {0x0065, 0x0302, 0x0309}},
    {0x1EC4, {0x0045, 0x0302, 0x0303}},
    {0x1EC5, {0x0065, 0x0302, 0x0303}},
    {0x1EC6, {0x0045, 0x0323, 0x0302}},
    {0x1EC7, {0x0065, 0x0323, 0x0302}},
    {0x1EC8, {0x0049, 0x0309, 0x0000}},
    {0x1EC9, {0x0069, 0x0309, 0x0000}},
    {0x1ECA, {0x0049, 0x0323, 0x0000}},
    {0x1ECB, {0x0069, 0x0323, 0x0000}},
    {0x1ECC, {0x004F, 0x0323, 0x0000}},
    {0x1ECD, {0x006F, 0x0323, 0x0000}},
    {0x1ECE, {0x004F, 0x0309, 0x0000}},
    {0x1ECF, {0x006F, 0x0309, 0x0000}},
    {0x1ED0, {0x004F, 0x0302, 0x0301}},
    {0x1ED1, {0x006F, 0x0302, 0x0301}},
    {0x1ED2, {0x004F, 0x0302, 0x0300}},
    {0x1ED3, {0x006F, 0x0302, 0x0300}},
    {0x1ED4, {0x004F, 0x0302, 0x0309}},
    {0x1ED5, {0x006F, 0x0302, 0x0309}},
    {0x1ED6, {0x004F, 0x0302, 0x0303}},
    {0x1ED7, {0x006F, 0x0302, 0x0303}},
    {0x1ED8, {0x004F, 0x0323, 0x0302}},
    {0x1ED9, {0x006F, 0x0323, 0x0302}},
    {0x1EDA, {0x004F, 0x031B, 0x0301}},
    {0x1EDB, {0x006F, 0x031B, 0x0301}},
    {0x1EDC, {0x004F, 0x031B, 0x0300}},
    {0x1EDD, {0x006F, 0x031B, 0x0300}},
    {0x1EDE, {0x004F, 0x031B, 0x0309}},
    {0x1EDF, {0x006F, 0x031B, 0x0309}},
    {0x1EE0, {0x004F, 0x031B, 0x0303}},
    {0x1EE1, {0x006F, 0x031B, 0x0303}},
    {0x1EE2, {0x004F, 0x031B, 0x0323}},
    {0x1EE3, {0x006F, 0x031B, 0x0323}},
    {0x1EE4, {0x0055, 0x0323, 0x0000}},
    {0x1EE5, {0x0075, 0x0323, 0x0000}},
    {0x1EE6, {0x0055, 0x0309, 0x0000}},
    {0x1EE7, {0x0075, 0x0309, 0x0000}},
    {0x1EE8, {0x0055, 0x031B, 0x0301}},
    {0x1EE9, {0x0075, 0x031B, 0x0301}},
    {0x1EEA, {0x0055, 0x031B, 0x0300}},
    {0x1EEB, {0x0075, 0x031B, 0x0300}},
    {0x1EEC, {0x0055, 0x031B, 0x0309}},
    {0x1EED, {0x0075, 0x031B, 0x0309}},
    {0x1EEE, {0x0055, 0x031B, 0x0303}},
    {0x1EEF, {0x0075, 0x031B, 0x0303}},
    {0x1EF0, {0x0055, 0x031B, 0x0323}},
    {0x1EF1, {0x0075, 0x031B, 0x0323}},
    {0x1EF2, {0x0059, 0x0300, 0x0000}},
    {0x1EF3, {0x0079, 0x0300, 0x0000}},
    {0x1EF4, {0x0059, 0x0323, 0x0000}},
    {0x1EF5, {0x0079, 0x0323, 0x0000}},
    {0x1EF6, {0x0059, 0x0309, 0x0000}},
    {0x1EF7, {0x0079, 0x0309, 0x0000}},
    {0x1EF8, {0x0059, 0x0303, 0x0000}},
    {0x1EF9, {0x0079, 0x0303, 0x0000}},
};


void append_codepoint_utf8(uint32_t codepoint, std::string & out) {
    if (codepoint < 0x80U) {
        out.push_back(static_cast<char>(codepoint));
    } else if (codepoint < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (codepoint >> 6)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else if (codepoint < 0x10000U) {
        out.push_back(static_cast<char>(0xE0U | (codepoint >> 12)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (codepoint >> 18)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 12) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    }
}

/** Iterates whole UTF-8 codepoints; invalid lead bytes pass through as one. */
size_t utf8_sequence_length(const std::string & text, size_t at) {
    const auto lead = static_cast<unsigned char>(text[at]);
    size_t len = 1;
    if ((lead & 0xF8U) == 0xF0U) { len = 4; }
    else if ((lead & 0xF0U) == 0xE0U) { len = 3; }
    else if ((lead & 0xE0U) == 0xC0U) { len = 2; }
    return std::min(len, text.size() - at);
}

uint32_t decode_codepoint_utf8(const std::string & text, size_t at, size_t len) {
    const auto lead = static_cast<unsigned char>(text[at]);
    if (len == 1) {
        return lead;
    }
    uint32_t value = lead & (0x7FU >> len);
    for (size_t i = 1; i < len; ++i) {
        value = (value << 6) | (static_cast<unsigned char>(text[at + i]) & 0x3FU);
    }
    return value;
}

std::string nfd_decompose(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        const size_t len = utf8_sequence_length(text, i);
        const uint32_t codepoint = decode_codepoint_utf8(text, i, len);
        const auto * entry = std::lower_bound(
            std::begin(kNfdEntries),
            std::end(kNfdEntries),
            codepoint,
            [](const NfdEntry & candidate, uint32_t value) {
                return candidate.composed < value;
            });
        if (entry != std::end(kNfdEntries) && entry->composed == codepoint) {
            for (const uint32_t part : entry->parts) {
                if (part != 0) {
                    append_codepoint_utf8(part, out);
                }
            }
        } else {
            out.append(text, i, len);
        }
        i += len;
    }
    return out;
}

// ---- dynamic eSpeak-ng binding (process-global, one lock) -----------------
// eSpeak's translator and output buffer are process-global; all calls share
// one mutex (audio.cpp espeak_phonemizer.cpp:174 does the same).
struct EspeakRuntime {
    void * library = nullptr;
    int (*initialize)(int, int, const char *, int) = nullptr;
    int (*set_voice)(const char *) = nullptr;
    const char * (*phonemes)(const void **, int, int) = nullptr;
    std::string library_path, data_path;
    std::mutex mutex;
    std::string current_voice;

    void open(const std::string & lib, const std::string & data) {
#if defined(_WIN32)
        auto load = [](const char * path) {
            const auto absolute = std::filesystem::absolute(std::filesystem::u8path(path));
            return LoadLibraryExW(absolute.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        };
        auto symbol = [&](const char * name) { return GetProcAddress(static_cast<HMODULE>(library), name); };
#else
        auto load = [](const char * path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); };
        auto symbol = [&](const char * name) { return dlsym(library, name); };
#endif
        library = load(lib.c_str());
        std::string data_dir = data;
        // Older pulls carry a Linux x86-64 eSpeak library in the pack. The CLI provides the package's native runtime.
        const char * own = std::getenv("AUDIOCPP_ESPEAK_LIBRARY");
        if (!library && own && *own && (library = load(own))) {
            const char * own_data = std::getenv("AUDIOCPP_ESPEAK_DATA");
            if (own_data && *own_data) data_dir = own_data;
        }
#if defined(__linux__)
        if (!library) library = load("libespeak-ng.so.1");  // a source build: the system's
#endif
        if (!library) throw std::runtime_error("could not load eSpeak-ng (on Linux install libespeak-ng1): " + lib);
        initialize = reinterpret_cast<decltype(initialize)>(symbol("espeak_Initialize"));
        set_voice = reinterpret_cast<decltype(set_voice)>(symbol("espeak_SetVoiceByName"));
        phonemes = reinterpret_cast<decltype(phonemes)>(symbol("espeak_TextToPhonemes"));
        if (!initialize || !set_voice || !phonemes) throw std::runtime_error("eSpeak-ng is missing required symbols");
        // eSpeak appends espeak-ng-data to this path; 0x8000 = espeakINITIALIZE_DONT_EXIT.
        std::string parent = data_dir;
        while (!parent.empty() && parent.back() == '/') parent.pop_back();
#if defined(_WIN32)
        const auto slash = parent.find_last_of("/\\");
#else
        const auto slash = parent.rfind('/');
#endif
        parent = slash == std::string::npos ? std::string(".") : parent.substr(0, slash);
        if (initialize(2, 0, parent.empty() ? nullptr : parent.c_str(), 0x8000) <= 0)
            throw std::runtime_error("eSpeak-ng failed to initialize; check its data directory");
        library_path = lib;
        data_path = data;
    }
};

EspeakRuntime & espeak_runtime() {
    static EspeakRuntime runtime;
    return runtime;
}

}  // namespace

Frontend::Frontend(const std::string & library, const std::string & data_dir, const std::string & voice,
                   std::unordered_map<std::string, int32_t> phoneme_id_map, int64_t max_tokens)
    : id_map_(std::move(phoneme_id_map)), max_tokens_(max_tokens > 3 ? max_tokens : 3), voice_(voice) {
    auto & rt = espeak_runtime();
    {
        std::lock_guard<std::mutex> lock(rt.mutex);
        if (!rt.library) rt.open(library, data_dir);
        else if (rt.library_path != library || rt.data_path != data_dir)
            throw std::runtime_error("one eSpeak-ng library/data pair per process");
    }
    phonemize("", 2);  // eager validation, as audio.cpp does
}

std::string Frontend::phonemize(const std::string & text, int mode) const {
    auto & rt = espeak_runtime();
    std::lock_guard<std::mutex> lock(rt.mutex);
    // audio.cpp selects the voice on every call. espeak_SetVoiceByName allocates on every call and leaks
    // ~4 KB per request at espeakng-loader 0.2.4 (measured: RSS +16 MB per 4000 G2P calls), so select it
    // only when it changes. Voice candidates for "en-us" are just "en-us".
    if (rt.current_voice != voice_) {
        if (rt.set_voice(voice_.c_str()) != 0)
            throw std::runtime_error("eSpeak-ng has no voice matching '" + voice_ + "'");
        rt.current_voice = voice_;
    }
    std::string out;
    const void * cursor = text.c_str();
    while (cursor && *static_cast<const char *>(cursor)) {
        const void * previous = cursor;
        const char * clause = rt.phonemes(&cursor, 1, mode);
        if (!clause) break;
        if (!out.empty()) out += " ";
        out += clause;
        if (cursor == previous) throw std::runtime_error("eSpeak-ng did not advance the input cursor");
    }
    return out;
}

Encoded Frontend::encode(const std::string & text) const {
    auto [chunks, marks] = preserve_punctuation(text);
    std::vector<std::string> chunk_phonemes;
    chunk_phonemes.reserve(chunks.size());
    for (const auto & chunk : chunks)
        chunk_phonemes.push_back(postprocess_espeak_line(phonemize(chunk, kEspeakPhonemesIpaUnderscore)));
    std::string restored = restore_punctuation(std::move(chunk_phonemes), std::move(marks));
    while (!restored.empty() && std::isspace(static_cast<unsigned char>(restored.back())) != 0)
        restored.pop_back();
    const std::string decomposed = nfd_decompose(restored);
    Encoded out;
    out.token_ids.push_back(1);  // <bos>
    out.token_ids.push_back(0);  // <pad>
    for (size_t i = 0; i < decomposed.size();) {
        const size_t len = utf8_sequence_length(decomposed, i);
        const std::string symbol = decomposed.substr(i, len);
        i += len;
        const auto found = id_map_.find(symbol);
        if (found != id_map_.end()) {
            out.token_ids.push_back(found->second);
            out.token_ids.push_back(0);
        } else {
            out.dropped.append(symbol);
        }
    }
    if (out.token_ids.size() <= 2)
        throw std::runtime_error("sano phonemization produced no symbols in the voice's phoneme_id_map");
    out.token_ids.push_back(2);  // <eos>
    if (static_cast<int64_t>(out.token_ids.size()) > max_tokens_)
        throw TooLongError("sano phoneme sequence has " + std::to_string(out.token_ids.size()) +
                           " ids including framing; the duration model was trained for at most " +
                           std::to_string(max_tokens_) + ".");
    return out;
}

std::vector<std::string> Frontend::split_text(const std::string & text, int64_t max_codepoints) {
    const size_t budget = max_codepoints > 0 ? static_cast<size_t>(max_codepoints) : 280U;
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

double Frontend::boundary_pause_seconds(const std::string & chunk) {
    for (auto it = chunk.rbegin(); it != chunk.rend(); ++it) {
        if (std::isspace(static_cast<unsigned char>(*it)) != 0) continue;
        return (*it == '.' || *it == '!' || *it == '?') ? 0.20 : 0.08;
    }
    return 0.08;
}

}  // namespace sano
