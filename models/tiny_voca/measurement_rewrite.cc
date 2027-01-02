#include "measurement_rewrite.h"

#include "../mithi/phone/frontend/regex32.h"
#include "numbers.h"
#include "text_surface.h"

#include <algorithm>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using Text = std::u32string_view;
using String = std::u32string;
using Regex = mfe::Regex32;
using Match = Regex::Match;

std::unique_ptr<Regex> compile(std::string_view source, unsigned flags = 0) {
  std::string error;
  auto result = std::make_unique<Regex>(std::string(source), &error, flags);
  if (!result->ok()) throw std::invalid_argument("invalid Dizione measurement pattern: " + error);
  return result;
}

std::string escape(std::string_view input) {
  std::string result;
  for (const auto c : input) {
    if (std::string_view(R"(\^$.|?*+()[]{})").find(c) != std::string_view::npos) result += '\\';
    result += c;
  }
  return result;
}

String write_number(Text value, NumberReading mode = NumberReading::NumberWords) {
  std::string ascii;
  for (const auto c : value) {
    const auto digit = mfe::decimal_value(c);
    if (c != U',') ascii += digit < 0 ? static_cast<char>(c) : static_cast<char>('0' + digit);
  }
  if (mode == NumberReading::NumberWords && value.front() != U'0' && ascii.starts_with('0') &&
      ascii.size() <= 18 && ascii.find('.') == std::string::npos) mode = NumberReading::Cardinal;
  return mfe::from_utf8(speak_number(ascii, mode));
}

String spelled(Text text) { return U"\ue000" + String(text) + U"\ue001"; }

String chat_expansion(Text key, const ChatWords& chat, String original) {
  const auto found = chat.find(mfe::to_utf8(mfe::lower(String(key))));
  if (found == chat.end()) return original;
  if (found->second.expansion == "-") return U" ";
  auto parts = mfe::split_ws(mfe::from_utf8(found->second.expansion));
  for (auto& part : parts) {
    if (part.starts_with(U'*')) part = spelled(Text(part).substr(1));
  }
  return U" " + mfe::join(parts, U" ") + U" ";
}

String raw_decimal_comma(String value) {
  const auto comma = value.find(U',');
  if (comma != String::npos && comma + 1 < value.size() && value.size() - comma <= 3 &&
      value.find_first_of(U".,", comma + 1) == String::npos && value.find(U'.') == String::npos) value[comma] = U'.';
  return value;
}

}  // namespace

struct MeasurementRewrite::Tables {
  struct Unit { String one; String many; };
  std::map<String, Unit, std::less<>> normal;
  std::map<String, Unit, std::less<>> exact;
  std::unique_ptr<Regex> measure;

  explicit Tables(std::string_view unit_table) {
    std::vector<std::string> names;
    static const auto columns = compile(R"(\t+| {2,})");
    for (const auto& raw : mfe::split_sep(mfe::from_utf8(unit_table), U"\n")) {
      const auto line = mfe::strip(raw);
      if (line.empty() || line.starts_with(U'#')) continue;
      std::vector<String> fields;
      std::size_t first = 0;
      for (const auto& separator : columns->finditer(line)) {
        fields.push_back(mfe::strip(line.substr(first, separator.s - first)));
        first = separator.e;
      }
      fields.push_back(mfe::strip(line.substr(first)));
      if (fields.size() < 3) throw std::invalid_argument("invalid Dizione unit row");
      if (fields.size() > 3 && fields[3] == U"exact") {
        exact.insert_or_assign(fields[0], Unit{fields[1], fields[2]});
      } else {
        normal.insert_or_assign(mfe::lower(fields[0]), Unit{fields[1], fields[2]});
      }
    }
    for (const auto& table : {&exact, &normal}) {
      for (const auto& row : *table) names.push_back(escape(mfe::to_utf8(row.first)));
    }
    std::sort(names.begin(), names.end(), [](const auto& a, const auto& b) {
      const auto left = mfe::from_utf8(a);
      const auto right = mfe::from_utf8(b);
      return left.size() == right.size() ? left < right : left.size() > right.size();
    });
    names.erase(std::unique(names.begin(), names.end()), names.end());
    std::string alternatives;
    for (const auto& name : names) {
      if (!alternatives.empty()) alternatives += '|';
      alternatives += name;
    }
    if (alternatives.empty()) throw std::invalid_argument("empty Dizione unit table");
    measure = compile(R"((?<![\w.])(\d[\d,]*(?:\.\d+)?)(?:[-–](\d[\d,]*(?:\.\d+)?))?\s?()" +
                      alternatives + R"()(?![A-Za-z])(\.(?=\s+(?-i:[a-z])))?)", PCRE2_CASELESS);
  }

  String expand_measured(const String& source, const Match& match) const {
    const auto unit = match.group(source, 3);
    const auto direct = exact.find(unit);
    const auto lower = normal.find(mfe::lower(unit));
    const Unit* names = direct != exact.end() ? &direct->second : lower != normal.end() ? &lower->second : nullptr;
    const auto after_unit = static_cast<std::size_t>(match.g[3].second);
    if (!names || (unit.size() == 1 && after_unit < source.size() && Text(U"-'/").find(source[after_unit]) != Text::npos)) {
      return match.group(source, 0);
    }
    const auto lower_value = raw_decimal_comma(match.group(source, 1));
    const auto upper = raw_decimal_comma(match.group(source, 2));
    if (!upper.empty()) return U" " + write_number(lower_value) + U" to " + write_number(upper) + U" " + names->many + U" ";
    return U" " + write_number(lower_value) + U" " + (lower_value == U"1" || lower_value == U"1.0" ? names->one : names->many) + U" ";
  }
};

MeasurementRewrite::MeasurementRewrite(std::string_view unit_table) : tables_(std::make_unique<Tables>(unit_table)) {}
MeasurementRewrite::~MeasurementRewrite() = default;

std::vector<std::string> MeasurementRewrite::unit_names() const {
  std::vector<std::string> names;
  for (const auto* table : {&tables_->normal, &tables_->exact}) {
    for (const auto& row : *table) names.push_back(mfe::to_utf8(row.first));
  }
  return names;
}

String MeasurementRewrite::rewrite(Text text, const ChatWords& chat) const {
  static const auto negative = compile(R"((?<![\w.])-(?=\d))");
  static const auto dimensions = compile(R"((?:(?<=\d)\s?[xX×]|×)\s?(?=\d[\d.,]*\s?(?:mm|cm|km|m|ft|in|inch|inches|feet|foot|metres?|meters?|yards?|yd|px|pixels?)\b))");
  static const auto multiplication = compile(R"((?<=\d)\s[xX×]\s(?=\d))");
  static const auto chat_form = compile(R"((?<![\w/'])[A-Za-z0-9/]*[0-9/][A-Za-z0-9/]*(?![\w/']))");
  static const auto decades = compile(R"((?<![\w.])'?(\d{2}|\d{4})'?s\b)");
  static const auto ordinals = compile(R"((?<![\w.])(\d+)(?:st|nd|rd|th)\b)");
  static const auto resolution = compile(R"((?<![\w.])(144|240|360|480|540|576|720|900|1080|1440|2160|4320)([pi])\b)");
  static const auto percent = compile(R"((\d[\d,]*(?:\.\d+)?)\s?%)");
  auto source = negative->sub(String(text), U" minus ");
  source = dimensions->sub(source, U" by ");
  source = multiplication->sub(source, U" times ");
  source = chat_form->sub_fn(source, [&](const String& s, const Match& m) {
    const auto raw = m.group(s, 0);
    return chat_expansion(raw, chat, raw);
  });
  source = decades->sub_fn(source, [](const String& s, const Match& m) {
    const auto raw = m.group(s, 1);
    auto words = write_number(raw, raw.size() == 4 ? NumberReading::Year : NumberReading::Cardinal);
    if (words.ends_with(U'y')) {
      words.pop_back();
      words += U"ies";
    } else words += U's';
    return U" " + words + U" ";
  });
  source = ordinals->sub_fn(source, [](const String& s, const Match& m) {
    return U" " + write_number(m.group(s, 1), NumberReading::Ordinal) + U" ";
  });
  source = resolution->sub_fn(source, [](const String& s, const Match& m) {
    return U" " + write_number(m.group(s, 1), NumberReading::Pairs) + U" " + spelled(m.group(s, 2)) + U" ";
  });
  source = percent->sub_fn(source, [](const String& s, const Match& m) { return U" " + write_number(m.group(s, 1)) + U" percent "; });
  source = mfe::from_utf8(expand_area_measurements(mfe::to_utf8(source), AreaNotation::Plain));
  return tables_->measure->sub_fn(source, [&](const String& s, const Match& m) { return tables_->expand_measured(s, m); });
}

}  // namespace mm_tiny_voca
