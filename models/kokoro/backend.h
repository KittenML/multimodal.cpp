// The Kokoro-82M plugin picks a backend from lanes.json. Each backend lives in its own subdirectory.
//   cpu/   cpu-avx2   x86 CPU, Ryzen 5 3600                            MM_KOKORO_HAS_CPU
//   cuda/  vck-cuda   NVIDIA RTX 3060                                   MM_KOKORO_HAS_CUDA
//   hip/   vck-hip    AMD RX 7900 XTX                                  MM_KOKORO_HAS_HIP
//   arm/   vcn-arm64  Android arm64 phones                              MM_KOKORO_HAS_ARM
// The pack loader, KModel/KPipeline glue and PCM helpers below are shared; frontend/ is the out-of-process misaki
// helper pool (GPL-isolated). Changes only through the layout file's log.
#pragma once

#include <algorithm>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "marked_words.h"
#include "vc/model.h"
#include "vc/words.h"

namespace mm_kokoro {

constexpr int32_t kSampleRate = 24000;
constexpr int kStyleRows = 510;  // voice pack rows (one per phoneme count), 256 floats each
constexpr int kStyleDim = 256;

// The engine's limit counts characters, as the server's does: Japanese, Chinese and Hindi take three bytes for each.
inline bool too_long(std::string_view text, size_t max_chars) { return vc::utf8_chars(text) > max_chars; }

// The model pack (a directory):
//   kokoro.bin + kokoro.idx   weights (models/kokoro/python/export_weights.py), weight_norm folded
//   config.json               the upstream config (vocab)
//   voices/<name>.f32         510 x 256 float32 little-endian voice packs (upstream voices/<name>.pt)
//   manifest.json             {"revision": "...", "files": {"<relative path>": "<sha256>"}}
struct Pack {
  std::string dir, revision;
  std::vector<std::pair<std::u32string, int>> vocab;  // sorted by symbol
  std::vector<std::string> voice_names;               // id = index + 1
  std::vector<std::vector<float>> voices;             // kStyleRows * kStyleDim each
  int default_voice = 1;
};

constexpr size_t kMaxBlends = 256;  // blended voices a loaded model keeps (capacity is reserved at load)

// Loads config.json vocab and every voices/*.f32; verifies manifest SHA-256 when verify is set. A path ending in
// ".gguf" is the GGUF pack (gguf_pack.h): embedded config.json and voices/<id>.bin, "<path>.sha256" when verifying.

vc::Status load_pack(const std::string& dir, bool verify, const std::string& default_voice, Pack* out);

// Voice name or blend ("af_heart+af_bella", "af_heart(1)+jf_alpha(0.5)": audio.cpp syntax, finite weights >= 0
// normalised by their sum) -> 1-based voice id. A new blend is appended to the pack (thread-safe; existing ids and
// their tables never move). The first voice decides the language.
vc::Status resolve_voice(Pack* pack, const std::string& expr, uint64_t* id);

// Kokoro language codes (the voice-name prefix) and their tags; request_language maps a request "language" to a code.
constexpr std::pair<char, const char*> kLanguages[] = {
    {'a', "en-us"}, {'b', "en-gb"}, {'e', "es"}, {'f', "fr-fr"}, {'h', "hi"},
    {'i', "it"}, {'j', "ja"}, {'p', "pt-br"}, {'z', "zh"},
};
inline const char* language_label(char code) {
  for (const auto& [prefix, label] : kLanguages)
    if (prefix == code) return label;
  return "";
}
inline std::string request_language(std::string name, const std::string& default_language) {
  for (auto& c : name)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  if (name == "en" && (default_language == "a" || default_language == "b")) return default_language;
  for (const auto& [prefix, label] : kLanguages) {
    const std::string_view tag(label), primary = tag.substr(0, tag.find('-'));  // "fr" and "pt" name fr-fr, pt-br
    if (name == tag || name == primary || (name.size() == 1 && name.front() == prefix)) return std::string(1, prefix);
  }
  return {};
}

inline vc::Status unavailable_language(std::string_view loaded) {
  std::string choices;
  for (const auto& [code, tag] : kLanguages) {
    if (loaded.find(code) == std::string_view::npos) continue;
    if (!choices.empty()) choices += ", ";
    choices += tag;
  }
  if (choices.empty()) return vc::Status::Error(MM_ERR_UNSUPPORTED, "Kokoro has no languages loaded.", "language");
  return vc::Status::Error(MM_ERR_UNSUPPORTED, "Kokoro cannot use that language. Choose from " + choices + ".", "language");
}

// The line with every sentence on a line of its own, which the phonemizer reads one by one. A dot that may belong to an
// abbreviation ("St. Louis", "5 p.m. The", "J. Smith") ends no sentence.
inline std::string sentence_lines(std::string_view line) {
  constexpr std::string_view marks[] = {".", "!", "?", "\u2026", "\u3002", "\uff01", "\uff1f", "\u0964"};
  constexpr std::string_view closers[] = {"\"", "'", ")", "]", "\u201d", "\u2019", "\u00bb", "\u300d", "\u300f"};
  const auto match = [](const auto& list, std::string_view text) {
    for (const std::string_view entry : list)
      if (text.starts_with(entry)) return entry.size();
    return size_t(0);
  };
  const auto letter = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c & 0x80); };
  std::string out;
  size_t word = 0;
  auto marked = next_marked_word(line, 0);
  for (size_t i = 0; i < line.size();) {
    if (marked && i == marked->open) {  // [Yahoo! Inc](/jəˈhuː/) stays whole
      out += line.substr(i, marked->end - i);
      word = i = marked->end;
      marked = next_marked_word(line, i);
      continue;
    }
    const size_t mark = match(marks, line.substr(i));
    if (!mark) {
      if (line[i] == ' ') word = i + 1;
      out += line[i++];
      continue;
    }
    const auto before = line.substr(word, i - word);
    size_t end = i + mark;
    for (size_t more; (more = match(marks, line.substr(end))) || (more = match(closers, line.substr(end)));) end += more;
    const bool dot = line.substr(i, end - i).find_first_not_of(".\"')]") == std::string_view::npos;
    const bool wide = mark == 3 && line.substr(i, mark) != "\u2026";  // these need no space after them
    const auto next = line.find_first_not_of(' ', end);
    out += line.substr(i, end - i);
    i = end;
    if (next == std::string_view::npos || (!wide && next == end) || (line[next] >= 'a' && line[next] <= 'z')) continue;
    if (dot && line[next] >= '0' && line[next] <= '9') continue;
    if (dot && std::any_of(before.begin(), before.end(), letter)) {
      const auto first = before.find_first_not_of("\"'([");
      const auto name = first == std::string_view::npos ? before : before.substr(first);
      const bool capital = name[0] >= 'A' && name[0] <= 'Z';
      if ((name.size() == 1 && name != "I") || (capital && name.size() > 1 && name.size() <= 4) ||
          name.find('.') != std::string_view::npos ||
          (name.find_first_of("aeiouyAEIOUY") == std::string_view::npos &&
           std::none_of(name.begin(), name.end(), [](char c) { return c & 0x80; })))
        continue;
    }
    out += '\n';
    word = i = next;
  }
  return out;
}

// The pieces of a live stream, which plays while it is made, from the sentences of each line of the text. The first piece
// is the first sentence, or as many as it takes for every later piece to be ready before the ones made so far have
// played, wherever speech is made at least twice as fast as it plays: size / 2 <= made - (made - first) / 2. Kokoro is
// weak on very short pieces, so they have 40 phonemes or more, and the last one of a line 20.
inline std::vector<std::string> stream_pieces(std::vector<std::vector<std::string>> lines) {
  std::erase_if(lines, [](const auto& line) { return line.empty(); });  // "---" has nothing to say
  const auto phonemes = [](std::string_view text) {
    return size_t(std::count_if(text.begin(), text.end(), [](char c) { return (c & 0xC0) != 0x80; }));
  };
  std::vector<std::string> pieces;
  const size_t starts = lines.empty() ? 0 : lines.front().size();
  for (size_t start = 1; start <= starts; ++start) {
    bool in_time = true;
    size_t first = 0, made = 0;
    pieces.clear();
    for (const auto& line : lines) {
      for (size_t i = 0; i < line.size();) {
        std::string piece = line[i++];
        size_t size = phonemes(piece), taken = 1;
        for (; i < line.size(); ++taken) {
          const size_t joined = size + 1 + phonemes(line[i]);
          const bool needed = size < 40 || (!first && taken < start) || (i + 1 == line.size() && phonemes(line[i]) < 20);
          if (joined > 510 || (!needed && (!first || joined > made + first))) break;
          piece += ' ' + line[i++];
          size = joined;
        }
        in_time = in_time && (!first || size <= made + first);
        made += size;
        if (!first) first = size;
        pieces.push_back(std::move(piece));
      }
    }
    if (in_time) break;
  }
  return pieces;
}

// KModel semantics: ids = [0] + [vocab[p] for p in phonemes if p in vocab] + [0]; style row = len(phonemes) - 1
// (code points, capped at 509).
void phonemes_to_ids(const Pack& pack, const std::string& phonemes_utf8, std::vector<int>* ids, int* style_row);

// float32 -> int16 exactly as the board worker: clip(rint(float64(x) * 32768), -32768, 32767), little-endian.
void to_pcm16(const float* x, size_t n, std::vector<uint8_t>* out);
// 44-byte RIFF/WAVE header for mono 16-bit PCM at 24 kHz (data_bytes = 0xFFFFFFFF for an open-ended stream).
std::vector<uint8_t> wav_header(uint32_t data_bytes);

// Backend factories, one per lane directory (defined only when that directory's backend.cmake enables it).
vc::Status make_cpu_instance(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out);   // cpu/
vc::Status make_cuda_instance(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out);  // cuda/
vc::Status make_hip_instance(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out);   // hip/
vc::Status make_arm_instance(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out);   // arm/

}  // namespace mm_kokoro
