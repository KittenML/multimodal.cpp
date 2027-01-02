#include "synthesis.h"

#include "frontend_assets.h"
#include "interpreted_tokens.h"
#include "../mithi/phone/frontend/regex32.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using String = std::u32string;

std::unique_ptr<mfe::Regex32> pattern(const char* value) {
  std::string error;
  auto regex = std::make_unique<mfe::Regex32>(value, &error);
  if (!regex->ok()) throw std::invalid_argument("invalid tiny-voca sentence pattern: " + error);
  return regex;
}

// Read titles and initials with the words that follow, like the publisher.
std::vector<String> sentences(const String& text) {
  static const auto ends = pattern(R"DZ((?:(?<=[.!?…])|(?<=[.!?…]["')\]])) (?=["'(\[]?[A-Z0-9]))DZ");
  static const auto title = pattern(R"((?<![A-Za-z0-9_])(?:[Mm][Rr][Ss]?|[Mm][Ss]|[Dd][Rr]|[Pp][Rr][Oo][Ff]|[SsJj][Rr]|[Ss][Tt]|[Vv][Ss]|[Ee][Tt][Cc]|[Nn][Oo]|[Ii][Nn][Cc]|[Ll][Tt][Dd]|[Cc][Oo]|[Ee]\.[Gg]|[Ii]\.[Ee]|[AaPp]\.[Mm]|[A-Za-z])\.$)");
  mfe::Regex32::Match match;
  std::vector<String> out;
  std::size_t start = 0;
  for (const auto& end : ends->finditer(text)) {
    auto part = text.substr(start, end.s - start);
    if (title->search(part, 0, &match)) continue;
    if (std::any_of(part.begin(), part.end(), mfe::isalnum)) out.push_back(std::move(part));
    start = end.e;
  }
  auto tail = text.substr(start);
  if (std::any_of(tail.begin(), tail.end(), mfe::isalnum)) out.push_back(std::move(tail));
  return out;
}

String finished(std::string_view text) {
  auto source = mfe::from_utf8(text);
  std::replace(source.begin(), source.end(), U'\ufeff', U' ');
  source = mfe::collapse_ws(source);
  if (source.empty()) return source;
  const auto start = source.find_last_of(U' ');
  const auto last = source.substr(start == String::npos ? 0 : start + 1);
  const bool alnum = std::any_of(last.begin(), last.end(), mfe::isalnum);
  bool marked;
  if (alnum) {
    const auto significant = last.find_last_not_of(U"\"'”’)]»");
    marked = significant != String::npos && String(U".!?…,;:").find(last[significant]) != String::npos;
  } else {
    marked = last.find_first_of(U".!?…") != String::npos || last == U"," || last == U";" || last == U":";
  }
  if (!marked) source += U'.';
  return source;
}

std::vector<String> shorter(const String& text) {
  static const auto commas = pattern(R"((?<=[,;:—]) )");
  const auto breaks = commas->finditer(text);
  if (!breaks.empty()) {
    std::vector<String> out;
    out.reserve(breaks.size() + 1);
    std::size_t start = 0;
    for (const auto& cut : breaks) {
      out.push_back(text.substr(start, cut.s - start));
      start = cut.e;
    }
    out.push_back(text.substr(start));
    return out;
  }
  const auto words = mfe::split_sep(text, U" ");
  if (words.size() < 2) return {};
  const auto half = words.begin() + (words.size() + 1) / 2;
  return {mfe::join(std::vector<String>(words.begin(), half), U" "),
          mfe::join(std::vector<String>(half, words.end()), U" ")};
}

}  // namespace

Synthesizer::Synthesizer(const std::filesystem::path& path, ggml_backend_t backend)
    : pack_(path, backend),
      lexicon_(pack_.text("tiny-voca.asset.phonemizer.lexicon.tsv")),
      lexical_(pack_.dizione_table("function_words.txt"), pack_.dizione_table("phrases.txt")),
      exceptions_(pack_.dizione_table("exceptions.txt")), g2p_(load_g2p_tables(pack_)),
      homographs_(pack_.text("tiny-voca.asset.phonemizer.homographs.json"),
                  read_homograph_rules(pack_.dizione_table("homograph_rules.txt"))),
      rewrite_({pack_.dizione_table("abbreviations.txt"), pack_.dizione_table("chat.txt"),
                pack_.dizione_table("endings.txt"), pack_.dizione_table("units.txt")}),
      citation_(lexicon_, lexical_, exceptions_, g2p_.alignment, g2p_.letter_names,
                [this, backend](std::string_view word) { return guess_g2p_word(pack_, backend, g2p_, word); }, &homographs_),
      inference_(pack_, backend) {}

PronunciationTokens Synthesizer::pronounce(std::string_view text) {
  const auto known = [&](std::string_view word) {
    return lexicon_.pronunciation(word).has_value() || lexical_.function_word(word) ||
           exceptions_.contains_builtin(word) || exceptions_.contains_override(word);
  };
  const auto rewritten = rewrite_.rewrite(text, known);
  std::vector<RewrittenInline> inlines;
  inlines.reserve(rewritten.entries.size());
  for (const auto& entry : rewritten.entries) inlines.push_back({entry.written, entry.phones});
  const auto tokens = interpret_rewritten_tokens(mfe::from_utf8(rewritten.text), inlines, rewrite_.chat_words(), known);
  return citation_.pronounce(as_written_tokens(tokens));
}

std::vector<float> Synthesizer::synthesize(std::string_view text, SynthesisOptions options,
                                          const std::function<bool()>& cancelled) {
  constexpr std::size_t token_limit = 500;  // Publisher's 512-token model limit with a reserve of twelve.
  constexpr float peak_limit = 0.99f;
  std::vector<float> audio;
  const auto read = [&](auto&& next, const String& part) -> void {
    if (cancelled()) return;
    PronunciationTokens tokens;
    try {
      tokens = pronounce(mfe::to_utf8(part));
    } catch (const NothingToPronounce&) {
      return;
    }
    if (tokens.ids.size() <= token_limit) {
      SynthesisResult output;
      try {
        output = inference_.synthesize(tokens.ids, tokens.stress, options);
      } catch (const std::length_error&) {
        // The acoustic frame limit can also require splitting a short token sequence.
      }
      if (!output.pcm.empty()) {
        audio.insert(audio.end(), output.pcm.begin(), output.pcm.end());
        ++options.seed;
        return;
      }
    }
    const auto pieces = shorter(part);
    if (pieces.empty()) throw std::invalid_argument("one word is too long to speak");
    for (const auto& piece : pieces) next(next, piece);
  };
  for (const auto& sentence : sentences(finished(text))) read(read, sentence);
  if (cancelled()) return {};
  if (audio.empty()) throw NothingToPronounce("nothing in the text could be read: tiny-voca only reads English for now");
  float peak = 0.0f;
  for (const auto value : audio) {
    if (!std::isfinite(value)) throw std::runtime_error("tiny-voca generated non-finite audio");
    peak = std::max(peak, std::abs(value));
  }
  if (peak > peak_limit) {
    const float gain = peak_limit / peak;
    for (auto& value : audio) value *= gain;
  }
  return audio;
}

}  // namespace mm_tiny_voca
