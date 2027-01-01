#include "english_pos.h"

#include "english_tokens.h"

#include <kt2n/textplan.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mm_pokka {
namespace {

using kt2n::textplan::from_utf8;
using kt2n::textplan::py_isalpha;
using kt2n::textplan::py_isspace;
using kt2n::textplan::to_utf8;

class Reader {
 public:
  explicit Reader(std::string_view bytes) : bytes_(bytes) {}

  std::string_view take(std::size_t count) {
    if (count > bytes_.size()) throw std::runtime_error("truncated Pokka POS model");
    const auto result = bytes_.substr(0, count);
    bytes_.remove_prefix(count);
    return result;
  }

  uint32_t integer(std::size_t width) {
    uint32_t result = 0;
    const auto raw = take(width);
    for (std::size_t i = 0; i < width; ++i) result |= uint32_t(static_cast<unsigned char>(raw[i])) << (8 * i);
    return result;
  }

  std::size_t remaining() const { return bytes_.size(); }

 private:
  std::string_view bytes_;
};

bool upper(char32_t point) {
  return (point >= U'A' && point <= U'Z') || (point >= U'À' && point <= U'Ö') || (point >= U'Ø' && point <= U'Þ');
}

bool lower(char32_t point) {
  return (point >= U'a' && point <= U'z') || (point >= U'à' && point <= U'ö') || (point >= U'ø' && point <= U'ÿ')
      || point == U'ß';
}

bool digit(char point) { return point >= '0' && point <= '9'; }

std::string normalize_word(std::string_view word) {
  if (word.size() == 4 && std::all_of(word.begin(), word.end(), digit)) return "!YEAR";
  if (!word.empty() && digit(word.front())) return "!DIGITS";
  auto points = from_utf8(word);
  for (auto& point : points) {
    if (upper(point)) point += 32;
  }
  return to_utf8(points);
}

std::string_view shape(std::string_view word, bool first) {
  const auto points = from_utf8(word);
  if (points.size() > 1 && std::any_of(points.begin(), points.end(), upper)
      && std::none_of(points.begin(), points.end(), lower)) return "U";
  if (!points.empty() && upper(points.front())) return first ? "S" : "T";
  return "l";
}

std::string_view suffix(std::string_view text) {
  std::size_t at = text.size();
  for (int i = 0; i < 3 && at > 0; ++i) {
    --at;
    while (at > 0 && (static_cast<unsigned char>(text[at]) & 0xc0) == 0x80) --at;
  }
  return text.substr(at);
}

std::string_view first_char(std::string_view text) {
  if (text.empty()) return {};
  std::size_t n = 1;
  while (n < text.size() && (static_cast<unsigned char>(text[n]) & 0xc0) == 0x80) ++n;
  return text.substr(0, n);
}

}  // namespace

struct EnglishPosTagger::Data {
  explicit Data(std::string_view source) : payload(source) {
    Reader read(payload);
    if (read.take(4) != "PPOS" || read.integer(1) != 1 || read.integer(1) != 0) {
      throw std::runtime_error("expected Pokka PPOS v1 tagger data");
    }
    const auto classes = read.integer(2);
    if (!classes || classes > 256) throw std::runtime_error("invalid Pokka POS tag count");
    for (std::size_t i = 0; i < classes; ++i) labels.push_back(read.take(read.integer(1)));

    const auto words = read.integer(4);
    if (words > read.remaining() / 2) throw std::runtime_error("invalid Pokka POS dictionary size");
    tags.reserve(words);
    for (std::size_t i = 0; i < words; ++i) {
      const auto length = read.integer(1);
      const auto id = read.integer(1);
      if (id >= labels.size()) throw std::runtime_error("invalid Pokka POS dictionary tag");
      tags.emplace(read.take(length), static_cast<uint8_t>(id));
    }

    const auto features = read.integer(4);
    if (features > read.remaining() / 3) throw std::runtime_error("invalid Pokka POS feature count");
    weights.reserve(features);
    for (std::size_t i = 0; i < features; ++i) {
      const auto length = read.integer(2);
      const auto count = read.integer(1);
      const auto feature = read.take(length);
      const auto values = read.take(count * 2);
      for (std::size_t j = 0; j < values.size(); j += 2) {
        if (static_cast<unsigned char>(values[j]) >= labels.size()) throw std::runtime_error("invalid Pokka POS feature tag");
      }
      weights.emplace(feature, values);
    }
    if (read.remaining()) throw std::runtime_error("unexpected bytes after the Pokka POS model");
  }

  std::vector<std::string_view> predict(const std::vector<std::string>& words) const {
    std::vector<std::string> context{"-START-", "-START2-"};
    context.reserve(words.size() + 4);
    for (const auto& word : words) context.push_back(normalize_word(word));
    context.emplace_back("-END-");
    context.emplace_back("-END2-");

    std::string_view previous = "-START-";
    std::string_view previous2 = "-START2-";
    std::string feature;
    feature.reserve(128);
    std::vector<int> scores(labels.size());
    std::vector<std::string_view> result;
    result.reserve(words.size());
    const auto add = [&](std::initializer_list<std::string_view> chunks) {
      feature.clear();
      for (auto chunk : chunks) feature.append(chunk);
      const auto it = weights.find(feature);
      if (it == weights.end()) return;
      for (std::size_t j = 0; j < it->second.size(); j += 2) {
        const auto id = static_cast<unsigned char>(it->second[j]);
        const auto weight = static_cast<unsigned char>(it->second[j + 1]);
        scores[id] += weight < 128 ? weight : int(weight) - 256;
      }
    };

    for (std::size_t i = 0; i < words.size(); ++i) {
      std::size_t id;
      if (const auto tag = tags.find(words[i]); tag != tags.end()) {
        id = tag->second;
      } else {
        const auto& before2 = context[i];
        const auto& before = context[i + 1];
        const auto& current = context[i + 2];
        const auto& after = context[i + 3];
        const auto& after2 = context[i + 4];
        const auto end = suffix(current);
        std::fill(scores.begin(), scores.end(), 0);
        add({"b"});
        add({"s0:", end});
        add({"p0:", first_char(current)});
        add({"t1:", previous});
        add({"t2:", previous2});
        add({"t12:", previous, " ", previous2});
        add({"w0:", current});
        add({"tw:", previous, " ", current});
        add({"wm1:", before});
        add({"sm1:", suffix(before)});
        add({"wm2:", before2});
        add({"wp1:", after});
        add({"sp1:", suffix(after)});
        add({"wp2:", after2});
        add({"sh:", shape(words[i], i == 0)});
        add({"ts:", previous, " ", end});
        add({"w-10:", before, " ", current});
        add({"w0+1:", current, " ", after});
        id = static_cast<std::size_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
      }
      previous2 = previous;
      previous = labels[id];
      result.push_back(previous);
    }
    return result;
  }

  std::string payload;
  std::vector<std::string_view> labels;
  std::unordered_map<std::string_view, uint8_t> tags;
  std::unordered_map<std::string_view, std::string_view> weights;
};

EnglishPosTagger::EnglishPosTagger(std::string_view model) : data_(std::make_shared<Data>(model)) {}

void EnglishPosTagger::tag(std::span<EnglishPart> parts) const {
  std::vector<std::string> words;
  std::vector<std::pair<std::size_t, std::size_t>> lookup;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    const auto text = parts[i].text;
    if (text.empty()) continue;
    const auto points = from_utf8(text);
    const auto override = text.rfind("](/");
    if (text.starts_with('[') && text.ends_with("/)") && override != std::string_view::npos && override > 1) {
      const auto word = text.substr(1, override - 1);
      if (word.find_first_of("[]") == std::string_view::npos) {
        words.emplace_back(word);
        continue;
      }
    }
    if (py_isalpha(points.front())) {
      lookup.emplace_back(i, words.size());
      words.emplace_back(text);
    } else {
      for (const auto point : points) {
        if (!py_isspace(point)) words.push_back(to_utf8(std::u32string_view(&point, 1)));
      }
    }
  }
  const auto guesses = data_->predict(words);
  for (const auto& [part, word] : lookup) parts[part].pos = guesses[word];
}

}  // namespace mm_pokka
