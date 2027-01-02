#include "g2p_convert.h"

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <unordered_map>

namespace mm_tiny_voca {
namespace {

using Text = std::string_view;
using List = std::initializer_list<Text>;

const std::unordered_map<Text, Text> consonants{
    {"B","b"},{"CH","tʃ"},{"D","d"},{"DH","ð"},{"F","f"},{"G","ɡ"},{"HH","h"},{"JH","dʒ"},{"K","k"},
    {"L","l"},{"M","m"},{"N","n"},{"NG","ŋ"},{"P","p"},{"R","ɹ"},{"S","s"},{"SH","ʃ"},{"T","t"},
    {"TH","θ"},{"V","v"},{"W","w"},{"Y","j"},{"Z","z"},{"ZH","ʒ"},
};
const std::unordered_map<Text, Text> full_vowels{
    {"AA","ɑː"},{"AE","æ"},{"AH","ʌ"},{"AO","ɔː"},{"AW","aʊ"},{"AY","aɪ"},{"EH","ɛ"},{"ER","ɜː"},
    {"EY","eɪ"},{"IH","ɪ"},{"IY","iː"},{"OW","oʊ"},{"OY","ɔɪ"},{"UH","ʊ"},{"UW","uː"},
};

bool is(Text value, List options) {
  return std::find(options.begin(), options.end(), value) != options.end();
}

bool starts(Text value, List prefixes) {
  return std::any_of(prefixes.begin(), prefixes.end(), [&](Text p) { return value.starts_with(p); });
}

bool ends(Text value, List suffixes) {
  return std::any_of(suffixes.begin(), suffixes.end(), [&](Text p) { return value.ends_with(p); });
}

bool vowel_letter(char c) {
  return Text("aeiouy").find(c) != Text::npos;
}

bool ipa_vowel(Text value) {
  return is(value, {"ə","ɐ","ɚ","ᵻ","ɪ","i","iː","ɛ","æ","ʌ","ɑː","ɔ","ɔː","ʊ","uː","ɜː","eɪ","aɪ","ɔɪ",
                    "oʊ","aʊ","iə","oː","ɑːɹ","ɔːɹ","oːɹ","ɪɹ","ɛɹ","ʊɹ","aɪɚ","aɪə","əl","n̩"});
}

struct Segment {
  Text name;
  Text run;
  size_t offset;
  int stress;
};

struct Word {
  Text spelling;
  bool aligned;
  std::vector<Segment> segments;

  bool has(int pos) const { return pos >= 0 && pos < static_cast<int>(segments.size()); }
  Text name(int pos) const { return has(pos) ? segments[pos].name : Text{}; }
  Text run(int pos) const { return has(pos) ? segments[pos].run : Text{}; }
  int stress(int pos) const { return has(pos) ? segments[pos].stress : 0; }
  bool vowel(int pos) const { return full_vowels.contains(name(pos)); }
  bool weak(int pos) const { return vowel(pos) && !stress(pos); }

  Text before(int pos) const {
    return aligned ? spelling.substr(0, segments[pos].offset) : Text{};
  }

  Text after(int pos) const {
    return aligned ? spelling.substr(segments[pos].offset + run(pos).size()) : Text{};
  }

  bool suffix(int pos, List sounds) const {
    if (segments.size() - pos - 1 != sounds.size()) return false;
    return std::all_of(sounds.begin(), sounds.end(), [&](Text p) { return p == name(++pos); });
  }

  std::string letters(int pos) const {
    std::string result;
    for (char c : run(pos)) {
      if (vowel_letter(c)) result.push_back(c);
    }
    return result;
  }

  bool first_vowel(int pos) const {
    for (int i = 0; i < pos; ++i) {
      if (vowel(i)) return false;
    }
    return true;
  }

  int next_stress(int pos) const {
    for (int i = pos + 1; has(i); ++i) {
      if (vowel(i)) return stress(i);
    }
    return 0;
  }

  bool weak_prefix(int pos) const {
    return aligned && first_vowel(pos) && letters(pos) == "e" &&
           starts(spelling, {"be","de","re","pre"}) && is(before(pos), {"b","d","r","pr"});
  }
};

Text north_or_force(const Word& w, int i, bool before_vowel) {
  const auto letters = w.letters(i);
  if (!w.aligned) return "ɔː";
  if (is(letters, {"oa","oo","ou"})) return "oː";
  if (letters != "o") return "ɔː";
  const auto run = w.run(i);
  const auto tail = std::string(run.substr(run.find('o') + 1)) + std::string(w.after(i));
  const Text rest = tail.empty() ? Text{} : Text(tail).substr(1);
  if (!before_vowel) {
    if (rest.starts_with('e') || (w.before(i).ends_with('p') && rest.starts_with('t'))) return "oː";
    for (Text spelling : {"forc","ford","sword","worn","torn","sworn","borne","shorn","pork","divorc"}) {
      if (w.spelling.find(spelling) != Text::npos) return "oː";
    }
  } else if (!rest.starts_with('r') &&
             (is(rest, {"y","ies","ied","a","as","ah","er","ers"}) || starts(rest, {"ia","io","iu","ing","age"}))) {
    return "oː";
  }
  return "ɔː";
}

Text weak_i(const Word& w, int i) {
  const auto next = w.name(i + 1), after = w.name(i + 2);
  if (next == "F" && after == "AH" && w.name(i + 3) == "L") return "i";
  if ((next == "T" && after == "IY") || (next == "B" && is(after, {"AH","L"})) || (next == "F" && after == "AY") ||
      (next == "T" && w.suffix(i, {"T"}) && is(w.name(i - 1), {"R","ER"}) && w.spelling.ends_with("ite"))) return "ᵻ";
  return "ɪ";
}

Text weak_e(const Word& w, int i) {
  const auto next = w.name(i + 1), prev = w.name(i - 1);
  if (next == "T" && (w.suffix(i, {"T"}) || w.suffix(i, {"T","S"}))) return prev == "L" ? "ə" : prev == "R" ? "ᵻ" : "ɪ";
  if (next == "S" && (w.suffix(i, {"S","T"}) || w.suffix(i, {"S","T","L","IY"}))) return "ɪ";
  if (next == "JH" || (next == "D" && w.suffix(i, {"D"}))) return "ɪ";
  if (next == "K" && w.name(i + 2) == "T") return "ɛ";
  return "ə";
}

bool inflection(const Word& w, int i) {
  if (!w.has(i + 1) || (w.aligned && w.run(i).find('e') == Text::npos && w.run(i + 1).find('e') == Text::npos)) return false;
  const auto next = w.name(i + 1), prev = w.name(i - 1);
  if (next == "D" && is(prev, {"T","D"}) && (w.suffix(i, {"D"}) || w.suffix(i, {"D","L","IY"}))) return true;
  return next == "Z" && is(prev, {"S","Z","SH","ZH","CH","JH"}) && w.suffix(i, {"Z"});
}

Text first_syllable(const Word& w, int i) {
  if (!w.aligned || !w.first_vowel(i) || !w.next_stress(i)) return {};
  const auto word = w.spelling;
  if (i == 0 && word.starts_with('e')) {
    if (word.starts_with("ex") || (word.size() > 2 && is(word.substr(1, 1), {"n","m","s"}) &&
                                   !vowel_letter(word[2]) && word[1] != word[2])) return "ɛ";
    return "ɪ";
  }
  if (w.weak_prefix(i)) {
    return word.starts_with("pre") || (word.starts_with("be") && word.size() > 2 &&
                                       is(word.substr(2, 1), {"c","g"})) ? "ɪ" : "ᵻ";
  }
  if (w.letters(i) == "i" && word.starts_with("di") && word.size() > 3 && !vowel_letter(word[2]) &&
      word[2] != 's' && vowel_letter(word[3])) return "ᵻ";
  return {};
}

Text reduced(const Word& w, int i) {
  const auto name = w.name(i), next = w.name(i + 1), prev = w.name(i - 1);
  const auto letters = w.letters(i);
  if (name == "IH" && next == "NG") return "ɪ";
  if (inflection(w, i)) return "ᵻ";
  if (name == "AH") {
    if (prev == "Y" && (w.run(i - 1).find('u') != Text::npos || w.run(i).find('u') != Text::npos)) return "ʊ";
    if (i == 0 && w.spelling.starts_with('a')) return "ɐ";
    if (i == 0 && next == "N" && w.spelling.starts_with("un")) return "ʌ";
    if (letters == "a" && is(w.before(i), {"dis","mis","un","in","re","non","over","pre"}) &&
        w.run(i).starts_with('a')) return "ɐ";
  }
  if (const auto prefix = first_syllable(w, i); !prefix.empty()) return prefix;
  if (letters == "e" && is(next, {"K","G"}) && w.run(i + 1).starts_with('x') && w.next_stress(i)) return "ɛ";
  if (is(letters, {"i","ai","ui","y"})) return weak_i(w, i);
  if (letters == "e") return weak_e(w, i);
  if (letters == "a") {
    if (next == "JH" || (next == "N" && w.name(i + 2) == "JH") ||
        (next == "S" && w.suffix(i, {"S"}) && w.spelling.ends_with("ace")) ||
        (name == "IH" && !(next == "T" && w.suffix(i, {"T"})))) return "ɪ";
    return "ə";
  }
  if (name == "AH" && next == "M" && w.suffix(i, {"M"}) && w.spelling.ends_with("ome")) return "ʌ";
  return name == "IH" && !is(letters, {"o","u","ou"}) ? "ɪ" : "ə";
}

struct Sound {
  Text phone;
  int stress;
};

Sound weak_iy(const Word& w, int i) {
  const auto next = w.name(i + 1);
  if (next.empty() || w.suffix(i, {"Z"}) || w.suffix(i, {"D"})) return {"i", 0};
  if (w.vowel(i + 1)) return {next == "IH" && w.name(i + 2) == "NG" ? "i" : "ɪ", 0};
  if (w.weak_prefix(i)) return w.next_stress(i) == 1 ? Sound{"ᵻ", 0} : Sound{"iː", 2};
  return {"ɪ", 0};
}

std::pair<Text, Text> r_coloured(const Word& w, int i, bool before_vowel) {
  const auto name = w.name(i);
  if (name == "AA") return {"ɑː", "ɑːɹ"};
  if (name == "AO") {
    const auto quality = north_or_force(w, i, before_vowel);
    return {quality, quality == "oː" ? "oːɹ" : "ɔːɹ"};
  }
  if (is(name, {"IH","IY"})) return {w.stress(i) && is(w.letters(i), {"e","eo"}) ? "iə" : "ɪ", "ɪɹ"};
  if (name == "EH") {
    const auto tail = std::string(w.run(i + 1)) + std::string(w.after(i + 1));
    const bool doubled = tail.starts_with("rr") || (w.run(i).ends_with('r') && w.run(i + 1).starts_with('r'));
    return {w.letters(i) == "a" && doubled ? "æ" : "ɛ", "ɛɹ"};
  }
  if (is(name, {"UH","UW"})) return {"ʊɹ", "ʊɹ"};
  return {!w.aligned || is(w.after(i + 1), {"ing","ings","ingly","able","y","er","ers","est"}) ? "aɪɚ" : "aɪ", "aɪɚ"};
}

void settle(std::vector<Sound>& out) {
  for (size_t k = 1; k + 1 < out.size(); ++k) {
    if (out[k].phone != "t") continue;
    const auto before = out[k - 1].phone;
    const auto [after, stress] = out[k + 1];
    if ((!ipa_vowel(before) && before != "ɹ") || is(before, {"n̩","əl"}) || !ipa_vowel(after) || after == "n̩") continue;
    const bool final_o = after == "oʊ" && (k + 2 == out.size() || (k + 3 == out.size() && out[k + 2].phone == "z"));
    if ((stress && !final_o) || (is(after, {"ə","ɚ"}) && k + 2 < out.size() && out[k + 2].phone == "n")) continue;
    out[k].phone = "ɾ";
  }
  for (size_t i = 0; i + 1 < out.size(); ++i) {
    if (out[i].phone == "n" && is(out[i + 1].phone, {"k","ɡ"})) out[i].phone = "ŋ";
  }
  std::vector<size_t> vowels;
  size_t primary = out.size();
  for (size_t i = 0; i < out.size(); ++i) {
    if (!ipa_vowel(out[i].phone)) continue;
    vowels.push_back(i);
    if (out[i].stress == 1) {
      if (primary != out.size()) out[primary].stress = 2;
      primary = i;
    }
  }
  for (size_t i = 0; i < vowels.size(); ++i) {
    auto& sound = out[vowels[i]];
    if (sound.stress == 2 && ((i > 0 && out[vowels[i - 1]].stress == 1) ||
                            (i + 1 < vowels.size() && out[vowels[i + 1]].stress == 1))) sound.stress = 0;
  }
}

}  // namespace

bool is_dizione_arpabet(std::span<const std::string> symbols) {
  return !symbols.empty() && std::all_of(symbols.begin(), symbols.end(), [](Text token) {
    if (consonants.contains(token)) return true;
    return !token.empty() && token.back() >= '0' && token.back() <= '2' &&
           full_vowels.contains(token.substr(0, token.size() - 1));
  });
}

std::vector<Phone> convert_g2p_pronunciation(std::string_view spelling, std::span<const std::string> arpabet,
                                             const std::optional<std::vector<std::string>>& runs) {
  if (runs && runs->size() != arpabet.size()) throw std::invalid_argument("invalid Dizione alignment count");
  Word w{spelling, runs.has_value(), {}};
  size_t offset = 0;
  for (size_t i = 0; i < arpabet.size(); ++i) {
    Text name = arpabet[i];
    int stress = 0;
    if (!name.empty() && name.back() >= '0' && name.back() <= '2') {
      stress = name.back() - '0';
      name.remove_suffix(1);
    }
    if (!consonants.contains(name) && !full_vowels.contains(name)) throw std::invalid_argument("invalid Dizione ARPABET symbol");
    const Text run = runs ? Text((*runs)[i]) : Text{};
    if (runs && !spelling.substr(offset).starts_with(run)) throw std::invalid_argument("Dizione alignment does not match spelling");
    w.segments.push_back({name, run, offset, stress});
    offset += run.size();
  }
  if (runs && offset != spelling.size()) throw std::invalid_argument("incomplete Dizione spelling alignment");

  std::vector<Sound> out;
  const auto emit = [&](Text phone, int stress = 0) { out.push_back({phone, stress}); };
  const auto has_letter = [&](int i, char c) { return w.run(i).find(c) != Text::npos; };
  for (int i = 0; w.has(i); ++i) {
    const auto name = w.name(i), next = w.name(i + 1);
    const auto stress = w.stress(i);
    if (!w.vowel(i)) {
      if (name == "Y" && next == "AH" && w.weak(i + 1) && is(w.name(i - 1), {"N","L"}) &&
          w.name(i + 2) != "L" && (!w.aligned || has_letter(i, 'i') || has_letter(i + 1, 'i'))) {
        emit("iə");
        ++i;
      } else {
        emit(consonants.at(name));
      }
      continue;
    }
    const bool before_vowel = w.vowel(i + 2);
    if (name == "ER") {
      emit(stress ? "ɜː" : "ɚ", stress);
      if (next == "R") ++i;
      if (w.vowel(i + 1)) emit("ɹ");
    } else if (next == "R" && name == "AW") {
      emit("aʊ", stress);
      emit("ɚ");
      if (before_vowel) emit("ɹ");
      ++i;
    } else if (next == "R" && is(name, {"AA","AO","IH","IY","EH","UH","UW","AY"})) {
      const auto [quality, single] = r_coloured(w, i, before_vowel);
      emit(before_vowel ? quality : single, stress);
      if (before_vowel) emit("ɹ");
      ++i;
    } else if (name == "AY" && next == "ER" && w.weak(i + 1)) {
      if (w.run(i + 1) == "er" && w.run(i) != "i") {
        emit("aɪ", stress);
      } else {
        emit("aɪɚ", stress);
        ++i;
        if (w.vowel(i + 1)) emit("ɹ");
      }
    } else if (name == "AY" && next == "AH" && w.weak(i + 1)) {
      emit("aɪə", stress);
      ++i;
    } else if (name == "IY" && next == "AH" && w.weak(i + 1) && !w.weak_prefix(i)) {
      const auto after = w.name(i + 2);
      if (stress != 1 && (is(after, {"L","D","T"}) || (after == "N" && w.name(i + 3) == "S"))) {
        emit("ɪ");
      } else {
        emit("iə", stress);
        ++i;
      }
    } else if (!stress && name == "AH" && next == "N" && w.name(i - 1) == "T" && w.name(i + 2) != "T" &&
               out.size() >= 2 && out.back().phone == "t" && ipa_vowel(out[out.size() - 2].phone) && out[out.size() - 2].stress) {
      out.back().phone = "ʔ";
      emit("n̩");
      ++i;
    } else if (!stress && name == "AH" && next == "W" && w.name(i + 2) == "AH" && w.weak(i + 2) &&
               (has_letter(i, 'u') || has_letter(i + 1, 'u'))) {
      emit("uː");
      ++i;
    } else if (!stress && name == "AH" && next == "L" && i > 0 && !(before_vowel && w.stress(i + 2))) {
      if (w.letters(i) == "i" && before_vowel) {
        emit("ɪ");
      } else if (w.name(i - 1) == "Y" && (has_letter(i - 1, 'u') || has_letter(i, 'u'))) {
        emit("ʊ");
      } else {
        emit("əl");
        ++i;
      }
    } else if (!stress && is(name, {"AH","IH"})) {
      emit(reduced(w, i));
    } else if (name == "IY" && (!stress || (stress == 2 && next.empty()))) {
      out.push_back(weak_iy(w, i));
    } else if (!stress && name == "AE" && i == 0 && starts(spelling, {"ad","acc"}) && is(next, {"D","K"})) {
      emit("ɐ");
    } else if (is(name, {"AA","AO"}) && w.letters(i) == "a" && ends(w.before(i), {"w","qu"}) && next == "N") {
      emit("ɔ", stress);
    } else if (name == "AO" && w.letters(i) == "o") {
      emit("ɔ", stress);
    } else {
      emit(full_vowels.at(name), stress);
    }
  }
  settle(out);
  std::string pronunciation;
  for (const auto& [phone, stress] : out) {
    if (!pronunciation.empty()) pronunciation += ' ';
    if (stress == 1) pronunciation += "ˈ";
    if (stress == 2) pronunciation += "ˌ";
    pronunciation += phone;
  }
  return parse_pronunciation(pronunciation);
}

}  // namespace mm_tiny_voca
