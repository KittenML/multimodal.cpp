#include "homographs.h"

#include "../../core/src/registry/json_lite.h"

#include <algorithm>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace mm_tiny_voca {
namespace {

using Text = std::string_view;
using vc::json::Value;
constexpr int window = 6;

const Value& field(const Value& object, Text key) {
  const auto* value = object.get(key);
  if (!value) throw std::invalid_argument("Dizione homographs missing " + std::string(key));
  return *value;
}

bool uppercase(char c) { return c >= 'A' && c <= 'Z'; }
bool alpha(char c) { return uppercase(c) || (c >= 'a' && c <= 'z'); }
bool is(Text t, std::initializer_list<Text> choices) { return std::find(choices.begin(), choices.end(), t) != choices.end(); }

std::string lower(Text token) {
  std::string result(token);
  for (char& c : result) if (uppercase(c)) c += 'a' - 'A';
  return result;
}

Text tag(Text token) {
  static const auto tags = [] {
    const std::pair<Text, Text> classes[] = {
        {"TO","to"}, {"DET","the a an this that these those every each no some any another such what which whose"},
        {"POSS","my your his her its our their"}, {"SUBJ","i you he she it we they who"}, {"OBJ","me him us them"},
        {"MODAL","will would shall should can could may might must 'll 'd won't can't cannot couldn't shouldn't wouldn't let's please"},
        {"DO","do does did don't doesn't didn't"},
        {"BE","am is are was were be been being isn't aren't wasn't weren't i'm you're we're they're he's she's it's that's there's"},
        {"HAVE","have has had having haven't hasn't hadn't i've you've we've they've"}, {"NEG","not never"},
        {"PREP","of in on at by for from with into onto over under about after before between through during without within against among around across behind beside near upon toward towards as than like"},
        {"CONJ","and or but nor so yet if because although though while when where unless until since whether"},
        {"ADV","very too quite rather more most less least also just only even still always often sometimes usually again now then here there soon already almost"},
    };
    std::unordered_map<std::string, Text> result;
    for (const auto& [kind, words] : classes) {
      std::istringstream input{std::string(words)};
      for (std::string word; input >> word;) result.insert_or_assign(word, kind);
    }
    return result;
  }();
  if (is(token, {"<s>","</s>"})) return token;
  if (!alpha(token.front())) return token.front() >= '0' && token.front() <= '9' ? "NUM" : "PUNCT";
  const auto folded = lower(token);
  if (const auto it = tags.find(folded); it != tags.end()) return it->second;
  for (const auto& [ending, label] : {std::pair<Text, Text>{"'s","POS"},{"ly","LY"},{"ing","ING"},{"ed","ED"}}) {
    if (folded.ends_with(ending) && folded.size() > ending.size() + 1) return label;
  }
  if (folded.ends_with('s') && !folded.ends_with("ss") && folded.size() > 3) return "S";
  return uppercase(token.front()) ? "CAP" : "W";
}

struct Context {
  std::span<const std::string> tokens;
  int pos;
  Text at(int offset) const {
    const auto index = pos + offset;
    if (index < 0) return "<s>";
    if (index >= static_cast<int>(tokens.size())) return "</s>";
    return tokens[index];
  }
  std::span<const std::string> nearby() const {
    const int first = std::max(0, pos - window);
    const int last = std::min(static_cast<int>(tokens.size()), pos + window + 1);
    return tokens.subspan(first, last - first);
  }
};

std::vector<std::string> features(const Context& ctx) {
  const auto p2 = ctx.at(-2), p1 = ctx.at(-1), n1 = ctx.at(1), n2 = ctx.at(2);
  const std::string tp2(tag(p2)), tp1(tag(p1)), tn1(tag(n1)), tn2(tag(n2));
  std::vector<std::string> out{"tp1=" + tp1, "tp2=" + tp2, "tn1=" + tn1, "tn2=" + tn2,
      "tp2p1=" + tp2 + "+" + tp1, "tp1n1=" + tp1 + "+" + tn1, "tn1n2=" + tn1 + "+" + tn2};
  if (ctx.pos == 0) out.push_back("first");
  else if (uppercase(ctx.at(0).front())) out.push_back("cap");
  out.insert(out.end(), {"p1=" + lower(p1), "p2=" + lower(p2), "n1=" + lower(n1), "n2=" + lower(n2)});
  std::set<std::string> nearby;
  for (const auto& token : ctx.nearby()) if (alpha(token.front())) nearby.insert(lower(token));
  nearby.erase(lower(ctx.at(0)));
  for (const auto& token : nearby) out.push_back("w=" + token);
  return out;
}

std::string left(const Context& ctx, bool aux) {
  for (int i = -1; i > -window && ctx.pos + i >= 0; --i) {
    const auto token = ctx.at(i);
    const auto kind = tag(token);
    if (is(kind, {"ADV","NEG","LY"}) || (aux && is(kind, {"SUBJ","OBJ","DET","POSS"}))) continue;
    const auto folded = lower(token);
    return folded.ends_with("'ll") ? "will" : folded.ends_with("'ve") ? "have" : folded;
  }
  return "<s>";
}

bool holds(const HomographCondition& condition, const Context& ctx, bool joined) {
  const auto has = [&](Text word) { return std::find(condition.words.begin(), condition.words.end(), word) != condition.words.end(); };
  if (condition.kind == "first") return ctx.pos == 0;
  if (condition.kind == "joined") return joined && ctx.pos > 0 && has(lower(ctx.at(-1)));
  if (condition.kind == "aux" || condition.kind == "before") return has(left(ctx, condition.kind == "aux"));
  if (condition.kind == "next") return has(lower(ctx.at(1)));
  const auto near = ctx.nearby();
  return std::any_of(near.begin(), near.end(), [&](const auto& token) { return has(lower(token)); });
}

double feature_sum(const Value& weights, const std::vector<std::string>& names, bool shared) {
  double sum = 0.0;
  for (const auto& name : names) {
    if (!shared || name.starts_with('t') || is(name, {"first","cap"})) sum += weights.number_or(name, 0.0);
  }
  return sum;
}

const Value& select(const Value& entry, const Value& pooled, const Context& ctx) {
  const auto names = features(ctx);
  const auto& model = field(entry, "model");
  const auto& senses = field(entry, "senses").arr;
  const bool noun_verb = field(model, "kind").str == "noun-verb";
  double verb = 0.0;
  if (noun_verb) {
    verb = field(pooled, "bias").num + feature_sum(field(pooled, "weights"), names, true);
    verb += field(model, "bias").num + feature_sum(field(model, "weights"), names, false);
  }
  double best = -std::numeric_limits<double>::infinity();
  size_t winner = 0;
  for (size_t i = 0; i < senses.size(); ++i) {
    const double score = noun_verb ? (field(senses[i], "role").str == "v" ? verb : -verb)
        : field(model, "bias").arr.at(i).num + feature_sum(field(model, "weights").arr.at(i), names, false);
    if (score > best) {
      best = score;
      winner = i;
    }
  }
  return senses.at(winner);
}

HomographChoice choice(const Value& sense, bool plural) {
  return {field(sense, "id").str, field(sense, "phones").str, plural};
}

}  // namespace

struct Homographs::Data {
  Value json;
  std::unordered_map<std::string, std::vector<HomographRule>> rules;
};

Homographs::Homographs(std::string_view json, std::vector<HomographRule> rules) : data_(std::make_unique<Data>()) {
  std::string error;
  if (!vc::json::parse(json, &data_->json, &error)) throw std::invalid_argument("invalid Dizione homographs: " + error);
  const auto& words = field(data_->json, "words");
  field(data_->json, "pooled");
  for (auto& rule : rules) {
    const auto* entry = words.get(rule.word);
    if (!entry) throw std::invalid_argument("Dizione rule names unknown word " + rule.word);
    const auto& senses = field(*entry, "senses").arr;
    if (std::none_of(senses.begin(), senses.end(), [&](const Value& sense) { return field(sense, "id").str == rule.sense; })) {
      throw std::invalid_argument("Dizione rule names unknown sense " + rule.sense);
    }
    for (const auto& item : rule.conditions) {
      if (!is(item.kind, {"first","joined","aux","before","next","near"}) || ((item.kind == "first") != item.words.empty())) {
        throw std::invalid_argument("invalid Dizione homograph rule condition");
      }
    }
    auto& destination = data_->rules[rule.word];
    destination.push_back(std::move(rule));
  }
}

Homographs::~Homographs() = default;

std::optional<HomographChoice> Homographs::choose(std::string_view word, std::span<const std::string> tokens,
                                                   size_t index, bool joined) const {
  if (index >= tokens.size() || tokens.size() > static_cast<size_t>(std::numeric_limits<int>::max() - window - 1) ||
      std::any_of(tokens.begin(), tokens.end(), [](const auto& token) { return token.empty(); })) {
    throw std::invalid_argument("invalid Dizione homograph context");
  }
  const auto& words = field(data_->json, "words");
  const auto* entry = words.get(word);
  bool plural = false;
  if (!entry && word.ends_with('s')) {
    const auto* bases = data_->json.get("plural_bases");
    word.remove_suffix(1);
    if (bases && std::any_of(bases->arr.begin(), bases->arr.end(), [&](const Value& base) { return base.str == word; })) {
      entry = words.get(word);
      plural = entry != nullptr;
    }
  }
  if (!entry) return std::nullopt;
  const auto& senses = field(*entry, "senses").arr;
  if (plural) {
    const auto noun = std::find_if(senses.begin(), senses.end(), [](const Value& s) { return field(s, "role").str == "n"; });
    if (noun != senses.end() && field(*noun, "id").str == "adj") {
      for (const auto& sense : senses) if (field(sense, "role").str == "v") return choice(sense, true);
    }
  }

  size_t first = index, last = index;
  while (first > 0 && !is(tokens[first - 1], {".","?","!"})) --first;
  while (last < tokens.size() && !is(tokens[last], {".","?","!"})) ++last;
  if (last < tokens.size()) ++last;
  const Context context{tokens.subspan(first, last - first), static_cast<int>(index - first)};
  if (const auto rules = data_->rules.find(std::string(word)); rules != data_->rules.end()) {
    for (const auto& rule : rules->second) {
      if (std::all_of(rule.conditions.begin(), rule.conditions.end(), [&](const auto& c) { return holds(c, context, joined); })) {
        for (const auto& sense : senses) if (field(sense, "id").str == rule.sense) return choice(sense, plural);
      }
    }
  }
  return choice(select(*entry, field(data_->json, "pooled"), context), plural);
}

}  // namespace mm_tiny_voca
