#include "number_rewrite.h"

#include "../mithi/phone/frontend/pystr.h"
#include "numbers.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace mm_tiny_voca {
namespace {

constexpr std::string_view phone_words = "call dial ring phone telephone tel mobile cell fax hotline text sms whatsapp";
constexpr std::string_view phone_links = "to on at or us me him her them back";
constexpr std::string_view pins = "code pin extension ext passcode password zip postcode cvv cvc otp";
constexpr std::string_view strong = "number id reference ref serial account tracking booking confirmation";
constexpr std::string_view weak = "order ticket invoice case claim policy receipt transaction parcel shipment container payment "
                                  "reservation membership customer batch lot item job issue bug request";
constexpr std::string_view linking = "is was are were ends ending in with starts starting begins beginning";
constexpr std::string_view irregular_counts = "people men women children feet miles";
constexpr std::string_view excluded_counts = "is was has does goes ships arrives departs leaves shows needs blocks remains includes contains "
                                             "says reads starts ends closes opens runs takes comes this his its us as yes plus minus less";
constexpr std::string_view year_context = "in since by from until till before after during around circa of year early late mid summer winter "
                                          "spring fall autumn class";
constexpr std::string_view month_prefixes = "jan feb mar apr may jun jul aug sep oct nov dec";
constexpr std::string_view capital_words = "IN ON AT TO OF BY OR IS AS IF NO SO WE HE MY ME DO GO UP AN AM PM BE IT US THE AND FOR BUT NOT ALL";

bool contains_word(std::string_view words, std::string_view token) {
  if (token.empty()) return false;
  auto pos = words.find(token);
  while (pos != std::string_view::npos) {
    const auto end = pos + token.size();
    if ((pos == 0 || words[pos - 1] == ' ') && (end == words.size() || words[end] == ' ')) return true;
    pos = words.find(token, pos + 1);
  }
  return false;
}

bool ascii_letter(char32_t c) { return (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z'); }

std::size_t digits_end(std::u32string_view text, std::size_t start) {
  while (start < text.size() && mfe::isdecimal(text[start])) ++start;
  return start;
}

std::size_t amount_end(std::u32string_view text, std::size_t begin, bool allow_grouping) {
  if (!mfe::isdecimal(text[begin])) {
    return begin;
  }
  auto end = digits_end(text, begin);
  if (allow_grouping && end - begin <= 3) {
    while (end < text.size() && text[end] == U',' && text.size() - end >= 4 && mfe::isdecimal(text[end + 1]) &&
           mfe::isdecimal(text[end + 2]) && mfe::isdecimal(text[end + 3])) end += 4;
  }
  if (end + 1 < text.size() && text[end] == U'.' && mfe::isdecimal(text[end + 1])) end = digits_end(text, end + 1);
  return end;
}

std::size_t number_end(std::u32string_view text, std::size_t begin) {
  const bool separated = begin == 0 || (!mfe::isword(text[begin - 1]) && text[begin - 1] != U'.');
  if (text[begin] == U'.' && separated && begin + 1 < text.size() && mfe::isdecimal(text[begin + 1])) {
    return digits_end(text, begin + 1);
  }
  return amount_end(text, begin, separated);
}

struct Currency {
  std::u32string_view keys;
  std::string_view one;
  std::string_view many;
  std::string_view cent;
  std::string_view cents;
};

constexpr std::array currencies{
    Currency{U"$USD", "dollar", "dollars", "cent", "cents"}, Currency{U"£GBP", "pound", "pounds", "penny", "pence"},
    Currency{U"€EUR", "euro", "euros", "cent", "cents"}, Currency{U"¥JPY", "yen", "yen", "", ""},
    Currency{U"₹INR", "rupee", "rupees", "paisa", "paise"}, Currency{U"CHF", "Swiss franc", "Swiss francs", "centime", "centimes"},
    Currency{U"CAD", "Canadian dollar", "Canadian dollars", "cent", "cents"},
    Currency{U"AUD", "Australian dollar", "Australian dollars", "cent", "cents"}, Currency{U"CNY", "yuan", "yuan", "", ""},
};

const Currency* currency_at(std::u32string_view text, std::size_t start, std::size_t& end) {
  if (start >= text.size()) return nullptr;
  const auto tail = text.substr(start);
  for (const auto& currency : currencies) {
    const auto code = currency.keys.substr(currency.keys.size() - 3);
    if (currency.keys.size() == 4 && tail.front() == currency.keys.front()) {
      end = start + 1;
      return &currency;
    }
    if (tail.starts_with(code) && (start == 0 || !ascii_letter(text[start - 1])) &&
        (tail.size() == code.size() || !ascii_letter(tail[code.size()]))) {
      end = start + code.size();
      return &currency;
    }
  }
  return nullptr;
}

std::string_view currency_scale(std::u32string_view text, std::size_t& end) {
  using namespace std::string_view_literals;
  constexpr std::array scales{std::pair{U"thousand"sv, "thousand"sv}, std::pair{U"million"sv, "million"sv},
      std::pair{U"billion"sv, "billion"sv}, std::pair{U"trillion"sv, "trillion"sv}, std::pair{U"bn"sv, "billion"sv},
      std::pair{U"k"sv, "thousand"sv}, std::pair{U"K"sv, "thousand"sv}, std::pair{U"m"sv, "million"sv},
      std::pair{U"M"sv, "million"sv}, std::pair{U"b"sv, "billion"sv}, std::pair{U"B"sv, "billion"sv}};
  auto start = end;
  if (start < text.size() && mfe::isspace(text[start])) ++start;
  const auto tail = text.substr(start);
  for (const auto& [written, spoken] : scales) {
    if (tail.starts_with(written) && (tail.size() == written.size() || !ascii_letter(tail[written.size()]))) {
      end = start + written.size();
      return spoken;
    }
  }
  return {};
}

std::string currency_amount(const Currency& currency, std::u32string_view input, std::string_view scale) {
  const auto point = input.find(U'.');
  auto whole = input.substr(0, point);
  const auto fraction = point == std::u32string_view::npos ? std::u32string_view{} : input.substr(point + 1);
  std::string major;
  for (const auto c : whole) {
    if (c != U',' && c != U' ') major += static_cast<char>('0' + mfe::decimal_value(c));
  }
  std::string minor;
  for (const auto c : fraction) minor += static_cast<char>('0' + mfe::decimal_value(c));
  if (!scale.empty() || (!minor.empty() && (minor.size() > 2 || currency.cent.empty()))) {
    auto written = major;
    if (!minor.empty()) written += '.' + minor;
    const auto mode = minor.empty() && !whole.starts_with(U'0') && major.starts_with('0') && major.size() <= 18
                          ? NumberReading::Cardinal : NumberReading::NumberWords;
    auto spoken = speak_number(written, mode);
    if (!scale.empty()) spoken += ' ' + std::string(scale);
    return spoken + ' ' + std::string(currency.many);
  }
  const auto nonzero = major.find_first_not_of('0');
  const bool zero_major = nonzero == std::string::npos;
  const bool sing_major = !zero_major && std::string_view(major).substr(nonzero) == "1";
  if (minor.size() == 1) minor += '0';
  const bool zero_minor = minor.find_first_not_of('0') == std::string::npos;
  std::string spoken;
  if (!zero_major || zero_minor) {
    spoken = speak_number(major, NumberReading::Cardinal) + ' ' + std::string(sing_major ? currency.one : currency.many);
  }
  if (!zero_minor) {
    if (!spoken.empty()) spoken += " and ";
    spoken += speak_number(minor, NumberReading::Cardinal) + ' ' + std::string(minor == "01" ? currency.cent : currency.cents);
  }
  return spoken;
}

std::vector<std::string> ascii_words(std::u32string_view text) {
  std::vector<std::string> words;
  for (std::size_t i = 0; i < text.size();) {
    if (!ascii_letter(text[i])) {
      ++i;
      continue;
    }
    std::string word;
    while (i < text.size() && ascii_letter(text[i])) {
      const auto c = text[i++];
      word += static_cast<char>((c >= U'A' && c <= U'Z') ? c + (U'a' - U'A') : c);
    }
    words.push_back(std::move(word));
  }
  return words;
}

std::string following_word(std::u32string_view tail) {
  while (!tail.empty() && mfe::isspace(tail.front())) tail.remove_prefix(1);
  std::string word;
  for (const auto c : tail) {
    if (!ascii_letter(c)) break;
    word += static_cast<char>((c >= U'A' && c <= U'Z') ? c + (U'a' - U'A') : c);
  }
  return word;
}

using Identifier = NumberIdentifier;

Identifier identifier(std::u32string_view before) {
  constexpr std::size_t context = 80;
  if (before.size() > context) before.remove_prefix(before.size() - context);
  std::size_t clause = 0;
  for (std::size_t i = 0; i < before.size(); ++i) {
    const auto c = before[i];
    if (c == U'(' || c == U')' || c == U'"') clause = i + 1;
    if ((c == U'.' || c == U'!' || c == U'?' || c == U';' || c == U'…') && i + 1 < before.size() && mfe::isspace(before[i + 1])) {
      clause = i + 2;
    }
  }
  const auto words = ascii_words(before.substr(clause));
  if (words.empty()) return Identifier::None;
  const auto last = words.size() - 1;
  if (contains_word(phone_words, words[last])) return Identifier::Phone;
  if (contains_word(phone_links, words[last])) {
    for (auto i = last > 1 ? last - 2 : 0; i < last; ++i) {
      if (contains_word(phone_words, words[i])) return Identifier::Phone;
    }
  }
  const auto first = words.size() > 4 ? words.size() - 4 : 0;
  auto i = last;
  while (i > first && contains_word(linking, words[i])) --i;
  if (contains_word(phone_words, words[i])) return Identifier::Phone;
  if (contains_word(pins, words[i])) return Identifier::Pin;
  if (contains_word(strong, words[i])) return Identifier::Strong;
  if (contains_word(weak, words[i])) return Identifier::Weak;
  return words[last] == "enter" ? Identifier::Enter : Identifier::None;
}

bool counted(std::string_view after, const NumberDictionary& is_word) {
  if (contains_word(irregular_counts, after)) return true;
  return after.size() > 3 && after.ends_with('s') && !after.ends_with("ss") &&
         !contains_word(excluded_counts, after) && (!is_word || is_word(after.substr(0, after.size() - 1)));
}

bool model_prefix(std::u32string_view before) {
  if (before.empty() || before.back() != U' ') return false;
  before.remove_suffix(1);
  auto start = before.size();
  while (start && before[start - 1] >= U'A' && before[start - 1] <= U'Z') --start;
  const auto length = before.size() - start;
  return length >= 2 && length <= 5 && (start == 0 || !ascii_letter(before[start - 1])) &&
         !contains_word(capital_words, mfe::to_utf8(mfe::U32(before.substr(start))));
}

std::string read_number(std::u32string_view raw, std::u32string_view before, std::u32string_view after,
                        const NumberDictionary& is_word) {
  std::string value;
  value.reserve(raw.size());
  for (const auto c : raw) {
    const auto digit = mfe::decimal_value(c);
    value += digit < 0 ? static_cast<char>(c) : static_cast<char>('0' + digit);
  }
  const bool whole_run = value.find_first_of(".,") == std::string::npos && raw.front() != U'0';
  int year = 0;
  if (whole_run && value.size() == 4) {
    for (const auto digit : value) year = year * 10 + digit - '0';
  }
  if (whole_run && value.size() > 2) {
    const auto kind = identifier(before);
    constexpr std::array limits{7u, 3u, 3u, 4u, 5u, 4u};
    if (value.size() >= limits[static_cast<int>(kind)] &&
        !(kind == Identifier::None && raw.ends_with(U"000")) &&
        !(kind == Identifier::Enter && year >= 1900 && year <= 2099) &&
        !((kind == Identifier::None || kind == Identifier::Phone || kind == Identifier::Weak) && counted(following_word(after), is_word))) {
      if (kind == Identifier::Phone) {
        std::string result;
        for (std::size_t i = 0; i < value.size(); ++i) {
          if (!result.empty()) result += ' ';
          result += raw[i] == U'0' ? "oh" : speak_number(std::string_view(value).substr(i, 1), NumberReading::Digits);
        }
        return result;
      }
      return speak_number(value, NumberReading::Digits);
    }
  }
  if (whole_run && value.size() == 4) {
    const auto word = following_word(after);
    const bool is_counted = (word.size() > 1 && word.ends_with('s') && !word.ends_with("ss")) || contains_word(irregular_counts, word);
    const auto words = ascii_words(before.substr(before.size() > 24 ? before.size() - 24 : 0));
    const bool dated = !words.empty() && (contains_word(year_context, words.back()) ||
                                         contains_word(month_prefixes, std::string_view(words.back()).substr(0, 3)));
    if (model_prefix(before) && !is_counted) return speak_number(value, NumberReading::Pairs);
    if ((year >= 1100 && year <= 1999) || (year >= 2000 && year <= 2099 && (dated || !is_counted))) {
      return speak_number(value, NumberReading::Year);
    }
  }
  if (value.front() == '0' && raw.front() != U'0' && value.size() <= 18 && value.find_first_of(".,") == std::string::npos) {
    return speak_number(value, NumberReading::Cardinal);
  }
  return speak_number(value, NumberReading::NumberWords);
}

}  // namespace

NumberIdentifier classify_number_identifier(std::u32string_view preceding) {
  return identifier(preceding);
}

bool following_counted_noun(std::u32string_view following, const NumberDictionary& is_word) {
  return counted(following_word(following), is_word);
}


std::string format_currency_amount(std::u32string_view symbol, std::u32string_view amount) {
  std::size_t end = 0;
  const auto* currency = currency_at(symbol, 0, end);
  if (!currency || end != symbol.size()) throw std::invalid_argument("unknown Dizione currency");
  return currency_amount(*currency, amount, {});
}

std::string rewrite_prefixed_currency(std::string_view text) {
  const auto unicode = mfe::from_utf8(text);
  const std::u32string_view all(unicode);
  mfe::U32 output;
  output.reserve(all.size());
  for (std::size_t i = 0; i < all.size();) {
    auto currency_start = i;
    bool negative = all[i] == U'-' && (i == 0 || (!mfe::isword(all[i - 1]) && all[i - 1] != U'.'));
    if (negative) {
      ++currency_start;
      if (currency_start < all.size() && mfe::isspace(all[currency_start])) ++currency_start;
    }
    auto number_start = currency_start;
    const auto* currency = currency_at(all, currency_start, number_start);
    if (!currency) {
      output += all[i++];
      continue;
    }
    if (number_start < all.size() && mfe::isspace(all[number_start])) ++number_start;
    if (number_start < all.size() && all[number_start] == U'-') {
      negative = true;
      ++number_start;
    }
    auto end = number_start < all.size() ? amount_end(all, number_start, true) : number_start;
    if (end == number_start) {
      output += all[i++];
      continue;
    }
    const auto number = all.substr(number_start, end - number_start);
    const auto scale = currency_scale(all, end);
    output += negative ? U" minus " : U" ";
    output += mfe::from_utf8(currency_amount(*currency, number, scale));
    output += U' ';
    i = end;
  }
  return mfe::to_utf8(output);
}

std::string rewrite_remaining_numbers(std::string_view text, const NumberDictionary& is_word) {
  const auto unicode = mfe::from_utf8(text);
  const std::u32string_view all(unicode);
  mfe::U32 output;
  output.reserve(all.size());
  for (std::size_t i = 0; i < all.size();) {
    const auto end = number_end(all, i);
    if (end == i) {
      output += all[i++];
      continue;
    }
    output += U' ';
    output += mfe::from_utf8(read_number(all.substr(i, end - i), all.substr(0, i), all.substr(end), is_word));
    output += U' ';
    i = end;
  }
  return mfe::to_utf8(output);
}

}  // namespace mm_tiny_voca
