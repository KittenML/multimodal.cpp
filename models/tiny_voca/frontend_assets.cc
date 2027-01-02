#include "frontend_assets.h"

#include "pack.h"
#include "../../core/src/registry/json_lite.h"

#include <algorithm>
#include <cmath>
#include <ranges>
#include <sstream>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using Text = std::string_view;
using vc::json::Value;
constexpr Text whitespace = " \t\n\r\f\v";

[[noreturn]] void invalid(Text source) {
  throw std::invalid_argument("invalid Dizione source table: " + std::string(source));
}

Value load_json(const Pack& pack, const char* key) {
  Value parsed;
  std::string error;
  if (!vc::json::parse(pack.text(key), &parsed, &error)) {
    throw std::invalid_argument(std::string("invalid Dizione JSON in ") + key + ": " + error);
  }
  if (!parsed.is_object()) invalid(key);
  return parsed;
}

int layers(const Value& settings, Text name, int minimum) {
  constexpr int maximum = 16;
  const auto n = settings.number_or(name, -1);
  if (!std::isfinite(n) || n < minimum || n > maximum || n != std::floor(n)) invalid(name);
  return static_cast<int>(n);
}

Text trim(Text text) {
  const auto first = text.find_first_not_of(whitespace);
  return first == Text::npos ? Text{} : text.substr(first, text.find_last_not_of(whitespace) + 1 - first);
}

template<class Add>
void for_each_row(Text source, Add&& add) {
  for (auto raw : source | std::views::split('\n')) {
    auto line = trim(Text(raw.begin(), raw.end()));
    if (line.empty() || line.starts_with('#')) continue;
    std::vector<Text> fields;
    while (!line.empty()) {
      const auto boundary = std::min(line.find('\t'), line.find("  "));
      fields.push_back(trim(line.substr(0, boundary)));
      if (boundary == Text::npos) break;
      line = trim(line.substr(boundary));
    }
    add(fields);
  }
}

}  // namespace

G2PWordTables load_g2p_tables(const Pack& pack) {
  const auto settings = load_json(pack, "tiny-voca.asset.phonemizer.g2p.json");
  G2PWordTables tables;
  tables.convolutions = layers(settings, "convs", 0);
  tables.recurrent_layers = layers(settings, "layers", 1);
  const auto* letters = settings.get("letters");
  const auto* symbols = settings.get("symbols");
  if (!letters || !symbols || !symbols->is_array()) invalid("g2p.json");
  if (letters->is_string()) {
    tables.letters = letters->str;
  } else if (letters->is_array()) {
    for (const auto& letter : letters->arr) {
      if (!letter.is_string() || letter.str.size() != 1) invalid("g2p.json letters");
      tables.letters += letter.str;
    }
  } else {
    invalid("g2p.json letters");
  }
  for (const auto& symbol : symbols->arr) {
    if (!symbol.is_string() || symbol.str.empty()) invalid("g2p.json symbols");
    tables.symbols.push_back(symbol.str);
  }
  if (tables.letters.size() + 1 != static_cast<std::size_t>(pack.g2p("embed__weight")->ne[1]) ||
      tables.symbols.size() + 1 != static_cast<std::size_t>(pack.g2p("out__weight")->ne[1])) {
    invalid("g2p.json inventory");
  }

  const auto alignment = load_json(pack, "tiny-voca.asset.phonemizer.align.json");
  for (const auto& [phone, scores] : alignment.obj) {
    if (phone.empty() || !scores.is_object()) invalid("align.json phone");
    auto& runs = tables.alignment[phone];
    for (const auto& [spelling, score] : scores.obj) {
      if (!score.is_number() || !std::isfinite(score.num)) invalid("align.json spelling");
      runs.insert_or_assign(spelling, score.num);
    }
  }
  for_each_row(pack.dizione_table("letters.txt"), [&](const std::vector<Text>& fields) {
    if (fields.size() != 2 || fields[0].size() != 1) invalid("letters.txt");
    auto phones = parse_pronunciation(fields[1]);
    if (phones.empty()) invalid("letters.txt pronunciation");
    tables.letter_names.insert_or_assign(fields[0][0], std::move(phones));
  });
  if (tables.letter_names.empty() || tables.alignment.empty()) invalid("g2p tables");
  return tables;
}

std::vector<HomographRule> read_homograph_rules(Text text) {
  std::vector<HomographRule> rules;
  for_each_row(text, [&](const std::vector<Text>& fields) {
    if (fields.size() != 3) invalid("homograph_rules.txt");
    HomographRule rule{std::string(fields[0]), std::string(fields[1]), {}};
    for (auto raw : fields[2] | std::views::split(';')) {
      const Text field = trim(Text(raw.begin(), raw.end()));
      const auto colon = field.find(':');
      const auto kind = field.substr(0, colon);
      const Text arguments = colon == Text::npos ? Text{} : trim(field.substr(colon + 1));
      if (kind != "aux" && kind != "before" && kind != "next" && kind != "near" && kind != "first" && kind != "joined") {
        invalid("homograph_rules.txt condition");
      }
      if ((kind == "first") != arguments.empty()) invalid("homograph_rules.txt condition arguments");
      HomographCondition condition{std::string(kind), {}};
      std::istringstream words{std::string(arguments)};
      for (std::string word; words >> word;) condition.words.push_back(std::move(word));
      rule.conditions.push_back(std::move(condition));
    }
    rules.push_back(std::move(rule));
  });
  return rules;
}

}  // namespace mm_tiny_voca
