// English text the way it is said: "$5.99" is "5 dollars and 99 cents", "3:05" is "3 oh 5", "Dr. Smith" is
// "Doctor Smith". eSpeak reads the numbers themselves; this only changes what it would read wrongly.
#pragma once
#include <cctype>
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

}  // namespace spoken

inline std::string spoken_english(const std::string& text) {
  // The signs as UTF-8: a minus, the pound and the euro.
  static const std::regex money(
      "(-|\xe2\x88\x92)?(\\$|\xc2\xa3|\xe2\x82\xac)(\\d{1,3}(?:,\\d{3}){1,6}|\\d{1,18})(\\.\\d{1,18})?"
      "(?:( ?(?:thousand|million|billion|trillion)\\b)|(bn|[KkMB])\\b)?");
  static const std::regex clock("\\b([01]?\\d|2[0-3]):([0-5]\\d)\\b( ?[aApP]\\.?[mM]\\b)?");
  static const std::regex title("\\b(Mr|Mrs|Ms|Dr|Prof|Mt)\\. (?=[A-Z])");

  std::string out = spoken::rewrite(text, money, [&](const std::smatch& m, size_t at, size_t) {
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
      const std::string size = m[5].matched ? m.str(5).substr(m.str(5)[0] == ' ') : m.str(6);
      said += whole + decimals + " " +
              (size == "K" || size == "k" ? "thousand" : size == "M" ? "million" : size == "B" || size == "bn" ? "billion" : size) +
              " " + unit + "s";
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
    std::string said = std::to_string(hour);
    if (!minute)
      said += m[3].matched ? "" : hour == 0 || hour > 12 ? " hundred" : " o'clock";
    else
      said += (minute < 10 ? " oh " : " ") + std::to_string(minute);
    return said + m.str(3);
  });

  return spoken::rewrite(out, title, [](const std::smatch& m, size_t, size_t) {
    const std::string name = m.str(1);
    return (name == "Prof" ? "Professor" : name == "Mt" ? "Mount" : name == "Ms" ? "Miz" : name) + " ";
  });
}

}  // namespace mm_kokoro
