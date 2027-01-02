#include "morphology.h"

#include <algorithm>
#include <array>
#include <regex>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using Phones = std::vector<Phone>;
using Text = std::string_view;
using Result = std::optional<Phones>;

bool vowel(int id) { return id >= 43 && id < 76; }
bool among(int id, std::initializer_list<int> ids) { return std::find(ids.begin(), ids.end(), id) != ids.end(); }

enum Token {
  p=17, t=19, d=20, k=21, g=22, f=23, th=25, s=27, z=28, sh=29, zh=30,
  m=32, n=33, ng=34, l=35, r=36, ch=39, jh=40, flap=41, glottal=42,
  schwa=43, er=45, barred_i=46, lax_i=47, happy_i=48, long_ah=53, open_o=55,
  long_er=58, close_o=65, ar=66, open_or=67, close_or=68, ir=69, ehr=70,
  ur=71, air=72, syllabic_l=74, eh=50,
};

bool voiceless(int id) { return among(id, {p,t,k,f,th,glottal}); }

Phones join(std::span<const Phone> stem, std::span<const Phone> ending) {
  Phones out(stem.begin(), stem.end());
  if (!out.empty() && !ending.empty()) {
    const auto last = out.back().token;
    const auto first = ending.front().token;
    if (vowel(first)) {
      int split = 0;
      switch (last) {
        case ar: split = long_ah; break;
        case open_or: split = open_o; break;
        case close_or: split = close_o; break;
        case ir: split = lax_i; break;
        case ehr: split = eh; break;
      }
      if (split) {
        out.back().token = split;
        out.push_back({r, 0});
      } else if (among(last, {er,long_er,air,ur})) {
        out.push_back({r, 0});
      } else if (last == t && out.size() > 1 &&
                 (vowel(out[out.size() - 2].token) || out[out.size() - 2].token == r) && !ending.front().stress &&
                 !(first == schwa && ending.size() > 1 && ending[1].token == n)) {
        out.back() = {flap, 0};
      } else if (last == happy_i && first != lax_i) {
        out.back().token = lax_i;
      }
    } else if (last == happy_i && among(first, {n,l,f,m})) {
      out.back().token = lax_i;
    } else if (last == n && among(first, {k,g})) {
      out.back() = {ng, 0};
    }
  }
  out.insert(out.end(), ending.begin(), ending.end());
  return out;
}

Phones past(std::span<const Phone> stem) {
  const auto last = stem.back().token;
  if (among(last, {t,d,flap})) return join(stem, std::array{Phone{barred_i,0}, Phone{d,0}});
  return join(stem, std::array{Phone{voiceless(last) || among(last, {s,sh,ch}) ? t : d, 0}});
}

Phones adverb(std::span<const Phone> stem) {
  if (among(stem.back().token, {syllabic_l,l})) return join(stem, std::array{Phone{happy_i,0}});
  return join(stem, std::array{Phone{l,0}, Phone{happy_i,0}});
}

constexpr Text consonant_letters = "bcdfghjklmnpqrstvwxz";

std::vector<std::string> stems(Text body) {
  std::vector<std::string> out{std::string(body)};
  if (body.size() > 2 && body.back() == body[body.size() - 2] &&
      consonant_letters.find(body.back()) != Text::npos) out.emplace_back(body.substr(0, body.size() - 1));
  if (!body.empty() && (consonant_letters.find(body.back()) != Text::npos || body.back() == 'u')) {
    static const std::regex short_stem("(?:^|[^aeiou])[aeiou](?:[bcdfgklmnprstvz]|th)$");
    const auto pos = std::regex_search(body.begin(), body.end(), short_stem) ? out.begin() : out.end();
    out.insert(pos, std::string(body) + "e");
  }
  if (body.ends_with('i') && body.size() > 2) out.push_back(std::string(body.substr(0, body.size() - 1)) + "y");
  return out;
}

struct Ending { Text spelling; Phones phones; };
struct Prefix { Text spelling; Phones plain, stressed; };

const std::vector<Ending>& endings() {
  static const auto values = [] {
    std::vector<Ending> result;
    const std::pair<Text, Text> source[] = {
        {"fully","f əl i"},{"lessly","l ə s l i"},{"ness","n ə s"},{"less","l ə s"},{"ments","m ə n t s"},
        {"ment","m ə n t"},{"ful","f əl"},{"ship","ʃ ˌɪ p"},{"hood","h ˌʊ d"},{"like","l ˌaɪ k"},
        {"dom","d ə m"},{"ish","ɪ ʃ"},{"able","ə b əl"},{"ism","ɪ z ə m"},{"ist","ɪ s t"},
        {"wards","w ɚ d z"},{"ward","w ɚ d"},{"age","ɪ dʒ"},{"ers","ɚ z"},{"er","ɚ"},{"est","ɪ s t"},{"y","i"},
    };
    for (const auto& [spelling, phones] : source) result.push_back({spelling, parse_pronunciation(phones)});
    return result;
  }();
  return values;
}

const std::vector<Prefix>& prefixes() {
  static const auto values = [] {
    std::vector<Prefix> result;
    const std::array<std::array<Text, 3>, 12> source{{
        {"under","ˌʌ n d ɚ","ˌʌ n d ɚ"},{"over","ˌoʊ v ɚ","ˌoʊ v ɚ"},{"anti","ˌæ n t i","ˌæ n t i"},
        {"semi","s ˌɛ m i","s ˌɛ m i"},{"non","n ˌɑː n","n ˌɑː n"},{"out","ˌaʊ t","ˌaʊ t"},
        {"dis","d ɪ s","d ˌɪ s"},{"mis","m ɪ s","m ˌɪ s"},{"un","ʌ n","ˌʌ n"},
        {"in","ɪ n","ˌɪ n"},{"re","ɹ ᵻ","ɹ ˌiː"},{"pre","p ɹ ˌiː","p ɹ ˌiː"},
    }};
    for (const auto& entry : source) result.push_back({entry[0], parse_pronunciation(entry[1]), parse_pronunciation(entry[2])});
    return result;
  }();
  return values;
}

Result derive(Text word, const MorphologyLookup& lookup, const MorphologyLookup& part, int depth) {
  const auto stem = [&](Text spelling) -> Result {
    if (spelling.size() < 2) return {};
    auto found = lookup(spelling);
    if (found && !found->empty()) return found;
    return depth < 2 ? derive(spelling, lookup, part, depth + 1) : Result{};
  };
  const auto first = [&](const std::vector<std::string>& candidates, auto build) -> Result {
    for (const auto& spelling : candidates) {
      auto found = stem(spelling);
      if (found && !found->empty()) return build(*found);
    }
    return {};
  };
  const auto without = [&](size_t suffix) { return std::string(word.substr(0, word.size() - suffix)); };
  const auto long_enough = [&](Text suffix, size_t minimum) { return word.size() > minimum && word.ends_with(suffix); };
  if (word.ends_with("'s")) return first({without(2)}, plural_phones);
  if (word.ends_with("s'")) return first({without(1)}, [](const Phones& found) { return found; });
  if (long_enough("ies", 4)) {
    if (auto found = first({without(3) + "y"}, plural_phones)) return found;
  }
  if (long_enough("ves", 4)) {
    if (auto found = first({without(3) + "f", without(3) + "fe"}, [](Phones found) -> Result {
          if (found.back().token != f) return {};
          found.back() = {24, 0};  // v
          return join(found, std::array{Phone{z,0}});
        })) return found;
  }
  if (long_enough("es", 3) && Text("sxzh").find(word[word.size() - 3]) != Text::npos) {
    if (auto found = first({without(2)}, plural_phones)) return found;
  }
  if (long_enough("s", 3) && !word.ends_with("ss") && !word.ends_with("us") && !word.ends_with("is")) {
    if (auto found = first({without(1)}, plural_phones)) return found;
  }
  if (long_enough("ied", 4)) {
    if (auto found = first({without(3) + "y"}, past)) return found;
  }
  if (long_enough("ed", 3)) {
    if (auto found = first(stems(without(2)), past)) return found;
  }
  if (long_enough("ing", 4)) {
    if (auto found = first(stems(without(3)), [](const Phones& f) { return join(f, std::array{Phone{lax_i,0},Phone{ng,0}}); })) return found;
  }
  if (long_enough("ily", 4)) {
    if (auto found = first({without(3) + "y"}, adverb)) return found;
  }
  if (long_enough("ly", 3)) {
    auto candidates = std::vector<std::string>{without(2)};
    if (word.ends_with("bly") || word.ends_with("ply")) {
      candidates.push_back(without(2) + "le");
      candidates.push_back(without(1) + "e");
    }
    if (auto found = first(candidates, adverb)) return found;
  }
  for (const auto& [suffix, phones] : endings()) {
    if (!word.ends_with(suffix) || word.size() - suffix.size() <= 2) continue;
    const auto body = without(suffix.size());
    if (suffix == "y" && consonant_letters.find(body.back()) == Text::npos) continue;
    auto candidates = vowel(phones.front().token) ? stems(body) : std::vector<std::string>{body};
    if (!vowel(phones.front().token) && body.ends_with('i')) candidates.insert(candidates.begin(), body.substr(0, body.size() - 1) + "y");
    if (auto found = first(candidates, [&](const Phones& f) { return join(f, phones); })) return found;
  }
  for (const auto& [prefix, plain, stressed] : prefixes()) {
    if (!word.starts_with(prefix) || word.size() - prefix.size() <= 2) continue;
    if (auto found = stem(word.substr(prefix.size())); found && !found->empty()) {
      const auto first_vowel = std::find_if(found->begin(), found->end(), [](const Phone& phone) { return vowel(phone.token); });
      return join(first_vowel != found->end() && first_vowel->stress == 1 ? plain : stressed, *found);
    }
  }
  constexpr std::pair<Text, Text> british[] = {
      {"isation","ization"},{"ising","izing"},{"ised","ized"},{"ises","izes"},{"ise","ize"},{"yse","yze"},
      {"our","or"},{"ourable","orable"},{"ours","ors"},{"oured","ored"},{"ouring","oring"},
      {"tre","ter"},{"tres","ters"},{"bre","ber"},{"ence","ense"},{"ogue","og"},{"mme","m"},
      {"lled","led"},{"lling","ling"},{"ller","ler"},{"oul","ol"},{"ae","e"},{"enqui","inqui"},
  };
  for (const auto& [old, replacement] : british) {
    if (auto at = word.find(old); at != Text::npos) {
      auto changed = std::string(word);
      changed.replace(at, old.size(), replacement);
      if (auto found = stem(changed); found && !found->empty()) return found;
    }
  }
  if (depth == 0 && word.size() >= 8) {
    size_t best = 0;
    Phones left, right;
    for (size_t cut = 4; cut <= word.size() - 4; ++cut) {
      auto a = part(word.substr(0, cut));
      auto b = part(word.substr(cut));
      const auto score = std::min(cut, word.size() - cut);
      if (a && b && !a->empty() && !b->empty() && score > best) {
        best = score;
        left = std::move(*a);
        right = std::move(*b);
      }
    }
    if (best) return compound_phones(left, right);
  }
  return {};
}

}  // namespace

std::vector<Phone> plural_phones(std::span<const Phone> stem) {
  if (stem.empty()) return {};
  const auto last = stem.back().token;
  if (among(last, {s,z,sh,zh,ch,jh})) return join(stem, std::array{Phone{barred_i,0},Phone{z,0}});
  return join(stem, std::array{Phone{voiceless(last) ? s : z,0}});
}

std::vector<Phone> compound_phones(std::span<const Phone> first, std::span<const Phone> second) {
  Phones demoted(second.begin(), second.end());
  for (auto& phone : demoted) if (phone.stress == 1) phone.stress = 2;
  return join(first, demoted);
}

std::optional<std::vector<Phone>> derive_phones(std::string_view word, const MorphologyLookup& lookup,
                                                const MorphologyLookup& compound_part) {
  if (!lookup) throw std::invalid_argument("Dizione morphology requires a dictionary lookup");
  return derive(word, lookup, compound_part ? compound_part : lookup, 0);
}

}  // namespace mm_tiny_voca
