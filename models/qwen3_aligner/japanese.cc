#include "japanese.h"

#include "text.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace mm_qwen3_aligner {
namespace {

constexpr int kState = 50, kGates = 4 * kState, kTags = 6, kFirst = 4, kLast = 5;  // the last two tags: before and after the text
constexpr int kCharacter = 32, kPair = 16, kWord = 16, kKind = 8, kWindow = 3, kLongestWord = 8;
constexpr int kInput = (kCharacter + kPair + kKind) * kWindow + 2 * kWord;
constexpr int kPad = 1, kPadKind = 6;  // of the places before and after the text

int character_kind(char32_t c) {
  if (c >= 0x3040 && c <= 0x309F) return 0;  // hiragana
  if (c >= 0x30A1 && c <= 0x30FA) return 1;  // katakana
  if (c >= 0x4E00 && c <= 0x9FA5) return 2;  // kanji
  if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return 3;
  return c >= '0' && c <= '9' ? 4 : 5;
}

}  // namespace

Japanese::Japanese(const Pack& pack)
    : characters_(pack.table("japanese.characters")), pairs_(pack.table("japanese.pairs")), words_(pack.table("japanese.words")),
      character_(pack.floats("japanese.characters.vectors", kCharacter, 3090)), pair_(pack.floats("japanese.pairs.vectors", kPair, 82114)),
      word_(pack.floats("japanese.words.vectors", kWord, 59260)), kind_(pack.floats("japanese.kinds.vectors", kKind, kPadKind + 1)),
      tags_(pack.floats("japanese.tags.vectors", kTags, kTags)), out_(pack.floats("japanese.out.weight", kTags, 2 * kState)),
      out_bias_(pack.floats("japanese.out.bias", kTags)) {
  const auto direction = [&](const std::string& name) {
    return Direction{pack.floats(name + ".input", kGates, kInput), pack.floats(name + ".state", kGates, kState), pack.floats(name + ".bias", kGates)};
  };
  forward_ = direction("japanese.forward");
  backward_ = direction("japanese.backward");
}

std::vector<float> Japanese::run(const Direction& lstm, std::span<const float> features, bool backward) const {
  const size_t length = features.size() / kInput;
  std::vector<float> states(length * kState);
  std::array<float, kState> cell{}, state{};
  for (size_t step = 0; step < length; ++step) {
    const size_t at = backward ? length - 1 - step : step;
    std::array<float, kGates> gates;
    std::copy_n(lstm.bias.begin(), kGates, gates.begin());
    const auto add = [&](std::span<const float> weights, const float* values, int count) {
      for (int i = 0; i < count; ++i) {
        const float* column = weights.data() + static_cast<size_t>(i) * kGates;
        for (int j = 0; j < kGates; ++j) gates[j] += column[j] * values[i];
      }
    };
    add(lstm.input, features.data() + at * kInput, kInput);
    add(lstm.state, state.data(), kState);
    const auto sigmoid = [](float x) { return 1.f / (1.f + std::exp(-x)); };
    for (int i = 0; i < kState; ++i) {  // the gates in the order in, forget, out, new
      cell[i] = sigmoid(gates[i]) * std::tanh(gates[3 * kState + i]) + sigmoid(gates[kState + i] + 1.f) * cell[i];
      state[i] = sigmoid(gates[2 * kState + i]) * std::tanh(cell[i]);
    }
    std::copy(state.begin(), state.end(), states.begin() + static_cast<std::ptrdiff_t>(at * kState));
  }
  return states;
}

std::vector<std::u32string> Japanese::split(std::u32string_view source, const Unicode& unicode) const {
  while (!source.empty() && unicode.classify(source.back()) == Unicode::kSpace) source.remove_suffix(1);
  std::u32string text = unicode.normalize(source, true);
  for (char32_t& c : text) c = c == 0x130 ? U'I' : c == ' ' ? 0x3000 : c;
  if (text.empty()) return {};
  std::u32string lower = text;
  for (char32_t& c : lower) c = unicode.lower(c);

  const auto length = static_cast<int>(lower.size());
  const std::u32string_view all = lower;
  const int32_t unknown_character = characters_.from(text_key(U"oov"), 0), unknown_pair = pairs_.from(text_key(U"oov"), 0),
                unknown_word = words_.from(text_key(U"oov"), 0);
  std::vector<int32_t> characters(length), pairs(length);
  for (int i = 0; i < length; ++i) {
    characters[i] = characters_.from(text_key(all.substr(i, 1)), unknown_character);
    pairs[i] = pairs_.from(text_key(i + 1 < length ? std::u32string(all.substr(i, 2)) : std::u32string(all.substr(i, 1)) + U"<E>"), unknown_pair);
  }
  std::vector<float> features(static_cast<size_t>(length) * kInput, 0.f);
  for (int i = 0; i < length; ++i) {
    float* out = features.data() + static_cast<size_t>(i) * kInput;
    const auto put = [&](std::span<const float> vectors, int width, int row) { out = std::copy_n(vectors.data() + static_cast<size_t>(row) * width, width, out); };
    const auto window = [&](std::span<const float> vectors, int width, int pad, const auto& row) {
      for (int j = i - kWindow / 2; j <= i + kWindow / 2; ++j) put(vectors, width, j < 0 || j >= length ? pad : row(j));
    };
    window(character_, kCharacter, kPad, [&](int j) { return characters[j]; });
    window(pair_, kPair, kPad, [&](int j) { return pairs[j]; });
    window(kind_, kKind, kPadKind, [&](int j) { return character_kind(lower[j]); });
    // The dictionary's words that begin here, and those that end here, are added up.
    const auto known = [&](const auto& candidate) {
      bool found = false;
      const auto add = [&](int row) {
        for (int j = 0; j < kWord; ++j) out[j] += word_[static_cast<size_t>(row) * kWord + j];
        found = true;
      };
      for (int n = 1; n <= kLongestWord; ++n) {
        const std::u32string_view word = candidate(n);
        const int32_t* row = word.empty() ? nullptr : words_.find(text_key(word));
        if (row) add(*row);
      }
      if (!found) add(unknown_word);
      out += kWord;
    };
    known([&](int n) { return i + n <= length ? all.substr(i, n) : std::u32string_view(); });
    known([&](int n) { return i + 1 >= n ? all.substr(i + 1 - n, n) : std::u32string_view(); });
  }

  const std::vector<float> before = run(forward_, features, false), after = run(backward_, features, true);
  std::array<double, kTags> best;
  best.fill(-1e10);
  best[kFirst] = 0;
  std::vector<std::array<int, kTags>> from(length);
  const auto likeliest = [&](int next, double* score) {
    int tag = 0;
    for (int i = 0; i < kTags; ++i) {
      const double value = best[i] + tags_[next * kTags + i];
      if (i == 0 || value > *score) *score = value, tag = i;
    }
    return tag;
  };
  for (int i = 0; i < length; ++i) {
    std::array<double, kTags> next;
    for (int tag = 0; tag < kTags; ++tag) {
      from[i][tag] = likeliest(tag, &next[tag]);
      float score = out_bias_[tag];
      for (int j = 0; j < kState; ++j) {
        score += out_[static_cast<size_t>(j) * kTags + tag] * before[static_cast<size_t>(i) * kState + j] +
                 out_[static_cast<size_t>(kState + j) * kTags + tag] * after[static_cast<size_t>(i) * kState + j];
      }
      next[tag] += score;
    }
    best = next;
  }
  double score = 0;
  std::vector<int> tags(length);
  tags[length - 1] = likeliest(kLast, &score);
  for (int i = length - 1; i > 0; --i) tags[i - 1] = from[i][tags[i]];

  std::vector<std::u32string> words;
  std::u32string word;
  for (int i = 0; i < length; ++i) {
    if (tags[i] == 3) {  // a word of its own, and what was begun goes on after it
      words.push_back({text[i]});
      continue;
    }
    word += text[i];
    if (tags[i] == 2) {
      words.push_back(std::move(word));
      word.clear();
    }
  }
  return words;
}

}  // namespace mm_qwen3_aligner
