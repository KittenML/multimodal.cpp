// English text the way it is said: "$5.99" is "5 dollars and 99 cents", "3:05" is "3 oh 5", and "Dr. Smith" loses
// the stop that would make a pause. eSpeak reads the numbers themselves; this only changes what it would read wrongly.
#pragma once
#include <cctype>
#include <map>
#include <regex>
#include <string>

namespace mm_kokoro {
namespace spoken {

// Every match of `pattern` becomes what `say` returns for it; `say` also gets where the match starts and ends.
template <class Say>
std::string rewrite(const std::string& text, const std::regex& pattern, Say say) {
  std::string out;
  size_t rest = 0;
  for (std::sregex_iterator match(text.begin(), text.end(), pattern), none; match != none; ++match) {
    const size_t at = size_t(match->position()), end = at + size_t(match->length());
    out.append(text, rest, at - rest);
    out += say(*match, at, end);
    rest = end;
  }
  return out.append(text, rest, std::string::npos);
}

inline bool alnum(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0; }

// rewrite() for amounts of money, which tries the pattern only at a currency sign and at a minus before it. MSVC's
// std::regex_search reads the rest of the text again and again for a pattern that starts with an optional minus, so a
// long paragraph took minutes' worth of the helper's time.
template <class Say>
std::string rewrite_money(const std::string& text, const std::regex& pattern, Say say) {
  std::string out;
  size_t rest = 0;
  for (size_t sign = 0; sign < text.size(); ++sign) {
    if (sign < rest || (text[sign] != '$' && text.compare(sign, 2, "\xc2\xa3") && text.compare(sign, 3, "\xe2\x82\xac")))
      continue;
    size_t at = sign;
    if (at > rest && text[at - 1] == '-')
      at -= 1;
    else if (at >= rest + 3 && !text.compare(at - 3, 3, "\xe2\x88\x92"))
      at -= 3;
    std::smatch match;
    if (!std::regex_search(text.begin() + std::ptrdiff_t(at), text.end(), match, pattern, std::regex_constants::match_continuous))
      continue;
    const size_t end = at + size_t(match.length());
    out.append(text, rest, at - rest);
    out += say(match, at, end);
    rest = end;
  }
  return out.append(text, rest, std::string::npos);
}

}  // namespace spoken

inline std::string spoken_english(const std::string& text) {
  // The signs as UTF-8: a minus, the pound and the euro.
  static const std::regex money(
      "(-|\xe2\x88\x92)?(\\$|\xc2\xa3|\xe2\x82\xac)(\\d{1,3}(?:,\\d{3}){1,6}(?!\\d)|\\d{1,18})(\\.\\d{1,18})?"
      "(?:( ?(?:[Tt]housand|[Mm]illion|[Bb]illion|[Tt]rillion|bn)\\b)|(mn|tn|[KkMmB])\\b)?");
  static const std::regex clock(
      "\\b([01]?\\d|2[0-3]):([0-5]\\d)(?:( ?[aApP]\\.?[mM])(?![A-Za-z0-9])|(?![A-Za-z0-9]))");
  // Not when the next word starts a sentence: "12 Oak Dr. Then turn left."
  static const std::regex title(
      "\\b(Mr|Mrs|Ms|Dr|Prof|Mt)\\. (?=[A-Z])(?!(?:The|Then|He|She|It|They|This|That|I|We|You|A|An|In|On|At|But|And|So)\\b)");
  static const std::map<std::string, std::string> sizes = {
      {"k", "thousand"}, {"m", "million"},  {"mn", "million"},       {"b", "billion"},  {"bn", "billion"},
      {"tn", "trillion"}, {"thousand", "thousand"}, {"million", "million"}, {"billion", "billion"}, {"trillion", "trillion"}};

  std::string out = spoken::rewrite_money(text, money, [&](const std::smatch& m, size_t at, size_t end) {
    // Part of something longer, as in "$1st" or "$100USD".
    if (end < text.size() && spoken::alnum(text[end])) return m.str(0);
    const bool pound = m.str(2) == "\xc2\xa3";
    const char *unit = pound ? "pound" : m.str(2) == "$" ? "dollar" : "euro", *fraction = pound ? "penny" : "cent";
    const std::string whole = m.str(3), decimals = m.str(4);
    std::string said;
    if (m[1].matched) {  // a minus sign, unless it is the dash of a range: "$100-$200"
      const bool minus = at == 0 || text[at - 1] == ' ' || text[at - 1] == '(';
      said = minus ? "minus " : m.str(1);
    } else if (at && spoken::alnum(text[at - 1])) {
      said = " ";  // US$5
    }
    const auto units = [&](const std::string& count) { return count + " " + unit + (count == "1" ? "" : "s"); };
    if (m[5].matched || m[6].matched) {
      std::string size = m[5].matched ? m.str(5) : m.str(6);
      if (size.front() == ' ') size.erase(0, 1);
      for (char& c : size) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      said += whole + decimals + " " + sizes.at(size) + " " + unit + "s";
    } else if (decimals.size() == 3) {  // two decimals are cents
      const int cents = std::stoi(decimals.substr(1));
      const std::string part =
          std::to_string(cents) + " " + (cents == 1 ? fraction : pound ? "pence" : "cents");
      said += !cents ? units(whole) : whole == "0" ? part : units(whole) + " and " + part;
    } else {
      said += decimals.empty() ? units(whole) : whole + decimals + " " + unit + "s";
    }
    return said;
  });

  const std::string timed = out;
  out = spoken::rewrite(timed, clock, [&](const std::smatch& m, size_t at, size_t end) {
    // Not part of something longer, as in 1:23:45.
    if ((at && (timed[at - 1] == ':' || timed[at - 1] == '.')) || (end < timed.size() && timed[end] == ':')) return m.str(0);
    const int hour = std::stoi(m.str(1)), minute = std::stoi(m.str(2));
    std::string said = std::to_string(hour), half = m.str(3);  // am or pm
    if (!half.empty() && half.front() != ' ') half.insert(0, " ");
    if (minute)
      said += (minute < 10 ? " oh " : " ") + std::to_string(minute);
    else if (!hour && half.empty())
      return m.str(0);
    else if (half.empty() && timed.compare(end, 8, " o'clock") != 0)
      said += hour > 12 ? " hundred" : " o'clock";
    return said + half;
  });

  return spoken::rewrite(out, title, [](const std::smatch& m, size_t, size_t) {
    const std::string name = m.str(1);
    return (name == "Prof" ? "Professor" : name == "Mt" ? "Mount" : name == "Ms" ? "Miz" : name) + " ";
  });
}

}  // namespace mm_kokoro
