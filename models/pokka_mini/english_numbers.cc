#include "english_numbers.h"

#include <kt2n/textplan.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace mm_pokka {
namespace {

constexpr std::array<std::string_view, 20> kSmall{
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
};
constexpr std::array<std::string_view, 10> kTens{
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
};
constexpr std::array<std::string_view, 5> kScale{"", "thousand", "million", "billion", "trillion"};
constexpr std::array<std::string_view, 12> kMonth{
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December",
};

bool digit(char c) { return c >= '0' && c <= '9'; }

bool letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A')) : c; }

bool space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f'; }

bool bound(std::string_view s, std::size_t i) { return i == s.size() || (!letter(s[i]) && !digit(s[i]) && s[i] != '/'); }

std::size_t skip_space(std::string_view text, std::size_t i) {
  while (i < text.size() && space(text[i])) ++i;
  return i;
}

std::size_t skip_digits(std::string_view text, std::size_t i) {
  while (i < text.size() && digit(text[i])) ++i;
  return i;
}

unsigned integer(std::string_view raw) {
  unsigned value = 0;
  for (char ch : raw) value = value * 10 + unsigned(ch - '0');
  return value;
}

void add(std::string& text, std::string_view word) {
  if (word.empty()) return;
  if (!text.empty()) text.push_back(' ');
  text.append(word);
}

std::string hundreds(unsigned n) {
  std::string text;
  if (n >= 100) {
    add(text, kSmall[n / 100]);
    add(text, "hundred");
    n %= 100;
    if (n == 0) return text;
  }
  if (n < 20) {
    add(text, kSmall[n]);
  } else {
    add(text, kTens[n / 10]);
    if (n % 10) {
      text.push_back('-');
      text.append(kSmall[n % 10]);
    }
  }
  return text;
}

std::string digits(std::string_view number) {
  std::string result;
  for (char ch : number) if (digit(ch)) add(result, kSmall[ch - '0']);
  return result;
}

std::string cardinal(std::string_view raw) {
  std::string compact(raw);
  std::erase(compact, ',');
  const auto start = compact.find_first_not_of('0');
  if (start == std::string::npos) return "zero";
  const auto number = std::string_view(compact).substr(start);
  if (number.size() > 15) return digits(number);

  std::string result;
  const auto first = (number.size() - 1) % 3 + 1;
  for (std::size_t i = 0, width = first; i < number.size(); i += width, width = 3) {
    const auto part = integer(number.substr(i, width));
    if (part) {
      add(result, hundreds(part));
      add(result, kScale[(number.size() - i - width) / 3]);
    }
  }
  return result;
}

std::string ordinal(std::string_view raw) {
  std::string result = cardinal(raw);
  const auto dash = result.rfind('-');
  const auto split = dash != std::string::npos ? dash + 1 : result.find_last_of(' ') + 1;
  const auto last = std::string_view(result).substr(split);
  const std::pair<std::string_view, std::string_view> irregular[] = {
      {"one", "first"}, {"two", "second"}, {"three", "third"}, {"five", "fifth"}, {"eight", "eighth"},
      {"nine", "ninth"}, {"twelve", "twelfth"},
  };
  for (const auto& [base, inflected] : irregular) {
    if (last == base) {
      result.replace(split, result.size() - split, inflected);
      return result;
    }
  }
  if (last.ends_with('y')) {
    result.pop_back();
    result += "ieth";
  } else {
    result += "th";
  }
  return result;
}

std::string year_words(unsigned year) {
  if (year == 2000) return "two thousand";
  if (year > 2000 && year < 2010) return "two thousand " + std::string(kSmall[year - 2000]);
  if (year >= 2010 && year <= 2099) return "twenty " + hundreds(year % 100);
  const auto end = year % 100;
  auto result = hundreds(year / 100);
  if (!end) return result + " hundred";
  if (end < 10) result += " oh";
  return result + " " + hundreds(end);
}

struct Number {
  char sign = '\0';
  std::string_view whole;
  std::string_view fraction;
  std::size_t finish = 0;
};

std::optional<Number> number_at(std::string_view text, std::size_t i) {
  Number n;
  if (i < text.size() && (text[i] == '-' || text[i] == '+')) n.sign = text[i++];
  const auto start = i;
  i = skip_digits(text, i);
  if (i == start) return std::nullopt;
  if (i - start <= 3) {
    while (i + 3 < text.size() && text[i] == ',' && digit(text[i + 1]) && digit(text[i + 2]) && digit(text[i + 3])) {
      i += 4;
    }
  }
  n.whole = text.substr(start, i - start);
  if (i + 1 < text.size() && text[i] == '.' && digit(text[i + 1])) {
    const auto end = skip_digits(text, i + 1);
    n.fraction = text.substr(i + 1, end - i - 1);
    i = end;
  }
  n.finish = i;
  return n;
}

std::string number_words(const Number& n, bool american, bool read_year = false) {
  if (read_year && !n.sign && n.fraction.empty() && n.whole.size() == 4 && n.whole.find(',') == std::string_view::npos) {
    const auto year = integer(n.whole);
    if (year >= 1500 && year <= 2099) return year_words(year);
  }
  if (read_year && n.fraction.empty()) {
    std::string compact(n.whole);
    std::erase(compact, ',');
    const auto first_nonzero = compact.find_first_not_of('0');
    if (first_nonzero != std::string::npos && compact.size() - first_nonzero > 15) return digits(n.whole);
  }
  std::string text;
  if (n.sign == '+') text = "plus";
  else if (n.sign == '-') text = american ? "negative" : "minus";
  add(text, cardinal(n.whole));
  if (!n.fraction.empty()) {
    add(text, "point");
    add(text, digits(n.fraction));
  }
  return text;
}

struct Rewrite {
  std::string words;
  std::size_t finish;
};

std::optional<Rewrite> doctor_title_at(std::string_view text, std::size_t i) {
  if (!text.substr(i).starts_with("Dr.") || (i && text[i - 1] == '_')) return std::nullopt;
  const auto end = i + 3;
  const auto next = skip_space(text, end);
  if (next == end || next == text.size() || text[next] < 'A' || text[next] > 'Z') return std::nullopt;

  if (i && static_cast<unsigned char>(text[i - 1]) >= 0x80) {
    auto previous = i - 1;
    while (previous && (static_cast<unsigned char>(text[previous]) & 0xc0) == 0x80) --previous;
    const auto points = kt2n::textplan::from_utf8(text.substr(previous, i - previous));
    if (kt2n::textplan::py_isalpha(points.back())) return std::nullopt;
  }
  return Rewrite{"Doctor", end};
}

// "+1 (555) 010-4477" or "(555) 010-4477": every digit on its own, a pause between groups.
std::optional<Rewrite> bracketed_phone_at(std::string_view text, std::size_t i) {
  std::string speech;
  if (text[i] == '+') {
    const auto end = skip_digits(text, i + 1);
    if (end == i + 1 || end - i > 4) return std::nullopt;
    speech = "plus " + digits(text.substr(i + 1, end - i - 1)) + ", ";
    i = skip_space(text, end);
  }
  const auto group = [&](std::size_t length) {
    if (text.size() - i < length || skip_digits(text, i) != i + length) return false;
    speech += digits(text.substr(i, length));
    i += length;
    return true;
  };
  const auto skip = [&](char c) {
    if (i >= text.size() || text[i] != c) return false;
    ++i;
    return true;
  };
  if (!skip('(') || !group(3) || !skip(')')) return std::nullopt;
  speech += ", ";
  i = skip_space(text, i);
  if (!group(3) || !(skip('-') || skip(' '))) return std::nullopt;
  speech += ", ";
  if (!group(4) || !bound(text, i)) return std::nullopt;
  return Rewrite{std::move(speech), i};
}

std::optional<Rewrite> phone_at(std::string_view text, std::size_t i) {
  if (text.size() - i < 12 || text[i + 3] != '-' || text[i + 7] != '-' || !bound(text, i + 12)) return std::nullopt;
  const auto area = text.substr(i, 3);
  const auto prefix = text.substr(i + 4, 3);
  const auto line = text.substr(i + 8, 4);
  if (!std::all_of(area.begin(), area.end(), digit) || !std::all_of(prefix.begin(), prefix.end(), digit)
      || !std::all_of(line.begin(), line.end(), digit)) return std::nullopt;
  return Rewrite{digits(area) + ", " + digits(prefix) + ", " + digits(line), i + 12};
}

bool duration_delimiter(char ch) {
  return static_cast<unsigned char>(ch) < 0x80 && !letter(ch) && !digit(ch) && ch != '_';
}

std::optional<Rewrite> duration_at(std::string_view text, std::size_t start, const Number& hours) {
  if (hours.sign || !hours.fraction.empty() || hours.whole.size() > 2 ||
      (start && !duration_delimiter(text[start - 1])) ||
      (start > 1 && text[start - 1] == '.' && digit(text[start - 2]))) return std::nullopt;
  const auto h = skip_space(text, hours.finish);
  if (h == text.size() || text[h] != 'h') return std::nullopt;
  const auto minute_start = skip_space(text, h + 1);
  if (text.size() - minute_start < 2 || text[minute_start] < '0' || text[minute_start] > '5' ||
      !digit(text[minute_start + 1])) return std::nullopt;
  auto end = minute_start + 2;
  const auto boundary = [&](std::size_t at) { return at == text.size() || duration_delimiter(text[at]); };
  const auto suffix = skip_space(text, end);
  if (text.substr(suffix).starts_with("min") && boundary(suffix + 3)) end = suffix + 3;
  else if (text.substr(suffix).starts_with('m') && boundary(suffix + 1)) end = suffix + 1;
  if (!boundary(end)) return std::nullopt;

  const auto h_value = integer(hours.whole);
  const auto m_value = integer(text.substr(minute_start, 2));
  auto words = hundreds(h_value) + (h_value == 1 ? " hour" : " hours");
  if (m_value) add(words, hundreds(m_value));
  return Rewrite{std::move(words), end};
}

std::optional<Rewrite> fraction_at(std::string_view text, const Number& n) {
  if (n.sign || !n.fraction.empty() || n.finish >= text.size() || text[n.finish] != '/') return std::nullopt;
  const auto start = n.finish + 1;
  const auto end = skip_digits(text, start);
  if (end == start || end - start > 2 || !bound(text, end)) return std::nullopt;
  const auto denominator = integer(text.substr(start, end - start));
  if (n.whole == "24" && denominator == 7) return Rewrite{"twenty-four seven", end};
  if (n.whole.size() != 1 || n.whole == "0") return std::nullopt;
  struct Fraction { unsigned denominator; std::string_view singular, plural; };
  constexpr Fraction names[]{
      {2, "half", "halves"}, {3, "third", "thirds"}, {4, "quarter", "quarters"}, {5, "fifth", "fifths"},
      {6, "sixth", "sixths"}, {8, "eighth", "eighths"}, {10, "tenth", "tenths"},
  };
  for (const auto& name : names) {
    if (denominator == name.denominator) {
      auto speech = cardinal(n.whole);
      add(speech, n.whole == "1" ? name.singular : name.plural);
      return Rewrite{std::move(speech), end};
    }
  }
  return std::nullopt;
}

std::optional<Rewrite> units_at(std::string_view text, const Number& n, std::size_t unit_start, bool american) {
  struct Unit { std::string_view name, singular, plural; };
  constexpr Unit units[]{
      {"km/h", "kilometer per hour", "kilometers per hour"}, {"m/s²", "meter per second squared", "meters per second squared"},
      {"m/s", "meter per second", "meters per second"}, {"mph", "mile per hour", "miles per hour"},
      {"kph", "kilometer per hour", "kilometers per hour"}, {"°C", "degree Celsius", "degrees Celsius"},
      {"℃", "degree Celsius", "degrees Celsius"}, {"°F", "degree Fahrenheit", "degrees Fahrenheit"},
      {"℉", "degree Fahrenheit", "degrees Fahrenheit"}, {"°", "degree", "degrees"},
      {"m²", "square meter", "square meters"}, {"m³", "cubic meter", "cubic meters"},
      {"km²", "square kilometer", "square kilometers"}, {"kWh", "kilowatt hour", "kilowatt hours"},
      {"Wh", "watt hour", "watt hours"}, {"kHz", "kilohertz", "kilohertz"},
      {"MHz", "megahertz", "megahertz"}, {"GHz", "gigahertz", "gigahertz"}, {"Hz", "hertz", "hertz"},
      {"KB", "kilobyte", "kilobytes"}, {"MB", "megabyte", "megabytes"}, {"GB", "gigabyte", "gigabytes"},
      {"TB", "terabyte", "terabytes"}, {"Mbps", "megabit per second", "megabits per second"},
      {"Gbps", "gigabit per second", "gigabits per second"}, {"kW", "kilowatt", "kilowatts"},
      {"MW", "megawatt", "megawatts"}, {"GW", "gigawatt", "gigawatts"}, {"dB", "decibel", "decibels"},
      {"km", "kilometer", "kilometers"}, {"cm", "centimeter", "centimeters"},
      {"mm", "millimeter", "millimeters"}, {"kg", "kilogram", "kilograms"}, {"mg", "milligram", "milligrams"},
      {"ml", "milliliter", "milliliters"}, {"ms", "millisecond", "milliseconds"}, {"oz", "ounce", "ounces"},
      {"lbs", "pound", "pounds"}, {"lb", "pound", "pounds"}, {"ft", "foot", "feet"}, {"yd", "yard", "yards"},
      {"g", "gram", "grams"}, {"m", "meter", "meters"},
  };
  for (const auto& unit : units) {
    if (unit.name == "m" && unit_start == n.finish) continue;
    if (!text.substr(unit_start).starts_with(unit.name)) continue;
    const auto end = unit_start + unit.name.size();
    if (!bound(text, end)) continue;
    const bool one = cardinal(n.whole) == "one" && n.fraction.find_first_not_of('0') == std::string_view::npos;
    auto speech = number_words(n, american);
    add(speech, one ? unit.singular : unit.plural);
    return Rewrite{std::move(speech), end};
  }
  return std::nullopt;
}

std::optional<Rewrite> numeric_date(std::string_view text, std::size_t i, bool american) {
  const auto start = i;
  const auto first_end = skip_digits(text, i);
  if (first_end == i || first_end - i > 4 || first_end == text.size()) return std::nullopt;
  const char separator = text[first_end];
  if (separator != '-' && separator != '/') return std::nullopt;
  const auto second_start = first_end + 1;
  const auto second_end = skip_digits(text, second_start);
  if (second_end == second_start || second_end - second_start > 2 || second_end == text.size()
      || text[second_end] != separator) return std::nullopt;
  const auto third_start = second_end + 1;
  const auto third_end = skip_digits(text, third_start);
  if (third_end == third_start || third_end - third_start > 4 || !bound(text, third_end)) return std::nullopt;
  const auto first = integer(text.substr(start, first_end - start));
  const auto second = integer(text.substr(second_start, second_end - second_start));
  const auto third = integer(text.substr(third_start, third_end - third_start));
  unsigned yr, month, day;
  if (separator == '-' && first_end - start == 4 && second_end - second_start == 2 && third_end - third_start == 2) {
    yr = first;
    month = second;
    day = third;
  } else if (separator == '/' && first_end - start <= 2 && third_end - third_start == 4) {
    yr = third;
    const bool month_first = first <= 12 && (american || second > 12);
    month = month_first ? first : second;
    day = month_first ? second : first;
  } else {
    return std::nullopt;
  }
  if (!month || month > 12 || !day || day > 31) return std::nullopt;
  auto result = std::string(kMonth[month - 1]) + " " + ordinal(std::to_string(day)) + ", " + year_words(yr);
  return Rewrite{std::move(result), third_end};
}

std::optional<Rewrite> time_at(std::string_view text, std::size_t i) {
  const auto hour_end = skip_digits(text, i);
  if (hour_end == i || hour_end - i > 2 || hour_end + 2 >= text.size() || text[hour_end] != ':'
      || !digit(text[hour_end + 1]) || !digit(text[hour_end + 2])) return std::nullopt;
  const auto hour = integer(text.substr(i, hour_end - i));
  const auto minute = integer(text.substr(hour_end + 1, 2));
  if (hour > 23 || minute > 59) return std::nullopt;
  const auto ampm = skip_space(text, hour_end + 3);
  std::string_view period;
  std::size_t end = hour_end + 3;
  if (ampm + 1 < text.size() && (lower(text[ampm]) == 'a' || lower(text[ampm]) == 'p')) {
    auto m = ampm + 1;
    if (text[m] == '.') ++m;
    if (m < text.size() && lower(text[m]) == 'm' && bound(text, m + 1)) {
      period = lower(text[ampm]) == 'a' ? "A M" : "P M";
      end = m + 1;
    }
  }
  if (period.empty() && !bound(text, end)) return std::nullopt;
  auto words = hundreds(hour);
  if (!minute && period.empty()) add(words, "o'clock");
  if (minute && minute < 10) add(words, "oh");
  if (minute) add(words, hundreds(minute));
  add(words, period);
  return Rewrite{std::move(words), end};
}

std::optional<Rewrite> currency_at(std::string_view text, std::size_t i, bool american) {
  const auto start = i;
  char sign = '\0';
  if (text[i] == '+' || text[i] == '-') sign = text[i++];
  struct Currency { std::string_view symbol, singular, plural, part, parts; };
  constexpr Currency currencies[]{
      {"$", "dollar", "dollars", "cent", "cents"}, {"€", "euro", "euros", "cent", "cents"},
      {"£", "pound", "pounds", "penny", "pence"}, {"¥", "yen", "yen", "", ""},
  };
  for (const auto& currency : currencies) {
    if (!text.substr(i).starts_with(currency.symbol)) continue;
    auto amount = number_at(text, skip_space(text, i + currency.symbol.size()));
    if (!amount || amount->sign || !bound(text, amount->finish)) return std::nullopt;
    amount->sign = sign;
    // "£1.2 billion" is one point two billion pounds.
    const auto word = skip_space(text, amount->finish);
    for (const std::string_view scale : {"thousand", "million", "billion", "trillion"}) {
      if (word == amount->finish || !text.substr(word).starts_with(scale) || !bound(text, word + scale.size())) continue;
      auto words = number_words(*amount, american);
      add(words, scale);
      add(words, currency.plural);
      return Rewrite{std::move(words), word + scale.size()};
    }
    if (amount->fraction.size() == 2 && !currency.part.empty()) {
      auto integral = *amount;
      integral.fraction = {};
      const auto value = cardinal(integral.whole);
      const auto count = integer(amount->fraction);
      std::string words;
      if (value != "zero" || !count) {
        words = number_words(integral, american);
        add(words, value == "one" ? currency.singular : currency.plural);
        if (count) add(words, "and");
      } else if (sign) {
        words = sign == '+' ? "plus" : (american ? "negative" : "minus");
      }
      if (count) {
        add(words, hundreds(count));
        add(words, count == 1 ? currency.part : currency.parts);
      }
      return Rewrite{std::move(words), amount->finish};
    }
    auto words = number_words(*amount, american);
    const bool one = amount->fraction.empty() && cardinal(amount->whole) == "one";
    add(words, one ? currency.singular : currency.plural);
    if (amount->finish > start) return Rewrite{std::move(words), amount->finish};
  }
  return std::nullopt;
}

std::optional<Rewrite> calendar_at(std::string_view text, std::size_t i) {
  for (auto month : kMonth) {
    const auto abbreviation = month == "September" ? "Sept" : month.substr(0, 3);
    std::size_t end;
    if (text.substr(i).starts_with(month)) end = i + month.size();
    else if (text.substr(i).starts_with(abbreviation)) end = i + abbreviation.size();
    else if (month == "September" && text.substr(i).starts_with("Sep")) end = i + 3;
    else continue;
    if (end < text.size() && text[end] == '.') ++end;
    const auto start = skip_space(text, end);
    if (start == end) continue;
    const auto day_end = skip_digits(text, start);
    if (day_end == start || day_end - start > 2 || !bound(text, day_end)) continue;
    const auto day = text.substr(start, day_end - start);
    if (integer(day) < 1 || integer(day) > 31) continue;
    return Rewrite{std::string(month) + " " + ordinal(day), day_end};
  }
  return std::nullopt;
}

bool upper_letter(char c) { return c >= 'A' && c <= 'Z'; }

// "St.", "Ave.", "Rd." and "vs.": "St. Paul" is Saint, "Baker St." is Street.
std::optional<Rewrite> abbreviation_at(std::string_view text, std::size_t i) {
  const auto rest = text.substr(i);
  if (rest.starts_with("vs.")) return Rewrite{"versus", i + 3};
  if (rest.starts_with("Mrs.")) return Rewrite{"Missus", i + 4};
  std::string_view word;
  std::size_t end = 0;
  if (rest.starts_with("St.")) word = "Street", end = i + 3;
  else if (rest.starts_with("Ave.")) word = "Avenue", end = i + 4;
  else if (rest.starts_with("Rd.")) word = "Road", end = i + 3;
  else return std::nullopt;
  const auto next = skip_space(text, end);
  const bool capital_next = next < text.size() && upper_letter(text[next]);
  auto before = i;
  while (before && space(text[before - 1])) --before;
  auto first = before;
  while (first && (letter(text[first - 1]) || text[first - 1] == '\'')) --first;
  const auto previous = text.substr(first, before - first);
  const bool named = !previous.empty() && upper_letter(previous.front()) && previous != "The" && previous != "A" &&
                     previous != "In" && previous != "On" && previous != "At" && previous != "Near" && previous != "To";
  if (word == "Street" && !named) {
    if (!capital_next) return std::nullopt;
    return Rewrite{"Saint", end};
  }
  std::string speech(word);
  if (next == text.size() || capital_next) speech += '.';  // the dot also ended the sentence
  return Rewrite{std::move(speech), end};
}

// "1990s" is the nineteen nineties, "1800s" the eighteen hundreds.
std::optional<Rewrite> decade_at(std::string_view text, const Number& n) {
  if (n.sign || !n.fraction.empty() || n.whole.size() != 4 || n.whole.back() != '0' || n.finish >= text.size() ||
      text[n.finish] != 's' || !bound(text, n.finish + 1) || n.whole.find(',') != std::string_view::npos) {
    return std::nullopt;
  }
  const auto year = integer(n.whole);
  if (year < 1000 || year > 2099) return std::nullopt;
  auto words = year % 100 ? year_words(year) : hundreds(year / 100) + " hundred";
  if (words.ends_with('y')) words.replace(words.size() - 1, 1, "ies");
  else words += 's';
  return Rewrite{std::move(words), n.finish + 1};
}

// "2.0.1": every part after a further dot is another "point".
std::optional<Rewrite> version_at(std::string_view text, const Number& n) {
  auto end = n.finish;
  const auto more = [&] { return end + 1 < text.size() && text[end] == '.' && digit(text[end + 1]); };
  if (n.sign || n.fraction.empty() || !more()) return std::nullopt;
  auto words = cardinal(n.whole);
  add(words, "point");
  add(words, cardinal(n.fraction));
  while (more()) {
    const auto start = end + 1;
    end = skip_digits(text, start);
    add(words, "point");
    add(words, cardinal(text.substr(start, end - start)));
  }
  if (!bound(text, end)) return std::nullopt;
  return Rewrite{std::move(words), end};
}

// A digit group inside a word: "B12" is twelve, "RTX4090" forty ninety, "007" and long runs digit by digit.
std::string group_words(const Number& n, bool american) {
  if (!n.fraction.empty() || n.whole.find(',') != std::string_view::npos) return number_words(n, american);
  if ((n.whole.size() > 1 && n.whole.front() == '0') || n.whole.size() > 4) return digits(n.whole);
  const auto value = integer(n.whole);
  if (n.whole.size() == 4 && value % 1000) return year_words(value);
  return cardinal(n.whole);
}

// How a run of letters beside digits is said: "5G", "MP3" and "50cc" have letter names, "iPhone15" has a word.
std::string letter_words(std::string_view letters) {
  const bool capitals = std::all_of(letters.begin(), letters.end(), [](char c) { return c >= 'A' && c <= 'Z'; });
  const bool vowel = std::any_of(letters.begin(), letters.end(), [](char c) {
    return std::string_view("aeiouy").find(lower(c)) != std::string_view::npos;
  });
  if (letters.size() > 1 && !(capitals && letters.size() <= 3) && (vowel || letters.size() > 4)) return std::string(letters);
  std::string words;
  for (const char c : letters) {
    const char upper = c >= 'a' && c <= 'z' ? static_cast<char>(c - ('a' - 'A')) : c;
    add(words, std::string_view(&upper, 1));
  }
  return words;
}

// "5G", "B12", "MP3", "v2.0": a word of letters and digits is read group by group. The model makes no sense of digits
// left as they are. A run longer than a product name (a hash, base64) stays as written.
std::optional<Rewrite> mixed_word_at(std::string_view text, std::size_t i, bool american) {
  constexpr std::size_t kLongest = 24;
  if (!letter(text[i]) && !digit(text[i])) return std::nullopt;
  if (i && (text[i - 1] == '<' || (i > 1 && text[i - 1] == '.' && digit(text[i - 2])))) return std::nullopt;
  std::string words;
  bool letters = false, numbers = false, after_number = false;
  auto end = i;
  while (end < text.size() && end - i <= kLongest && (letter(text[end]) || digit(text[end]))) {
    if (digit(text[end])) {
      const auto number = number_at(text, end);
      auto group = group_words(*number, american);
      end = number->finish;
      while (end + 1 < text.size() && text[end] == '.' && digit(text[end + 1])) {  // "v2.0.1"
        const auto next = skip_digits(text, end + 1);
        add(group, "point");
        add(group, cardinal(text.substr(end + 1, next - end - 1)));
        end = next;
      }
      add(words, group);
      numbers = after_number = true;
      continue;
    }
    const auto start = end;
    while (end < text.size() && end - i <= kLongest && letter(text[end])) ++end;
    const auto run = text.substr(start, end - start);
    // "2h15" is a duration, read by its own rule or left as the publisher leaves it.
    if (after_number && (run.front() == 'h' || run.front() == 'H')) return std::nullopt;
    const auto folded_am = run.size() == 2 && lower(run[1]) == 'm' && (lower(run[0]) == 'a' || lower(run[0]) == 'p');
    if (after_number && run == "s" && (end == text.size() || !digit(text[end]))) {  // "80s", "MP3s"
      if (words.ends_with('y')) words.replace(words.size() - 1, 1, "ies");
      else words += words.ends_with('x') ? "es" : "s";
    } else if (after_number && folded_am) {
      add(words, lower(run[0]) == 'a' ? "A M" : "P M");
    } else {
      add(words, letter_words(run));
    }
    letters = true;
    after_number = false;
  }
  if (!letters || !numbers || end - i > kLongest) return std::nullopt;
  return Rewrite{std::move(words), end};
}

std::optional<Rewrite> expression_at(std::string_view text, std::size_t i, bool american) {
  if (auto title = doctor_title_at(text, i)) return title;
  if (auto abbreviation = abbreviation_at(text, i)) return abbreviation;
  if (auto phone = bracketed_phone_at(text, i)) return phone;
  if (auto currency = currency_at(text, i, american)) return currency;
  if (auto calendar = calendar_at(text, i)) return calendar;
  if (auto date = numeric_date(text, i, american)) return date;
  if (auto phone = phone_at(text, i)) return phone;
  if (auto time = time_at(text, i)) return time;
  const auto n = number_at(text, i);
  if (!n) return std::nullopt;
  if (auto duration = duration_at(text, i, *n)) return duration;
  if (auto decade = decade_at(text, *n)) return decade;
  if (auto version = version_at(text, *n)) return version;
  const auto tail = text.substr(n->finish);
  const auto after_space = skip_space(text, n->finish);
  if (after_space < text.size() && text[after_space] == '%') {
    return Rewrite{number_words(*n, american) + " percent", after_space + 1};
  }
  if (!n->sign && n->fraction.empty() && tail.size() >= 2 && bound(text, n->finish + 2)) {
    const std::array<char, 2> suffix_chars{lower(tail[0]), lower(tail[1])};
    const std::string_view suffix(suffix_chars.data(), suffix_chars.size());
    if (suffix == "st" || suffix == "nd" || suffix == "rd" || suffix == "th") {
      return Rewrite{ordinal(n->whole), n->finish + 2};
    }
  }
  if (!n->sign && after_space < text.size() && text[after_space] == '-') {
    if (const auto end = number_at(text, skip_space(text, after_space + 1)); end && !end->sign && bound(text, end->finish)) {
      const auto right_unit = units_at(text, *end, skip_space(text, end->finish), american);
      return Rewrite{number_words(*n, american) + " to " + (right_unit ? right_unit->words : number_words(*end, american)),
                     right_unit ? right_unit->finish : end->finish};
    }
  }
  if (auto unit = units_at(text, *n, after_space, american)) return unit;
  if (auto fraction = fraction_at(text, *n)) return fraction;
  if (bound(text, n->finish)) return Rewrite{number_words(*n, american, true), n->finish};
  return std::nullopt;
}

std::optional<Rewrite> rewrite(std::string_view text, std::size_t i, bool american) {
  if (i && (letter(text[i - 1]) || digit(text[i - 1]))) return std::nullopt;
  // After a slash ("km/h", a web address) only a word of letters and digits is read: the second of "3G/4G".
  if (!i || text[i - 1] != '/') {
    if (auto expression = expression_at(text, i, american)) return expression;
  }
  return mixed_word_at(text, i, american);
}

}  // namespace

std::string normalize_english_numbers(std::string_view text, bool american, std::vector<TextSpan>* expansions) {
  std::string result;
  result.reserve(text.size());
  // "a,b" and "$3;$4" are read like "a, b": the model drops words from a list written without spaces. Not in the IPA
  // of [word](/IPA/).
  bool ipa = false;
  const auto space_list = [&](char next) {
    if (!ipa && letter(next) && !result.empty() && std::string_view(",;:").find(result.back()) != std::string_view::npos)
      result.push_back(' ');
  };
  for (std::size_t i = 0; i < text.size();) {
    if (text.substr(i).starts_with("](/")) ipa = true;
    else if (text.substr(i).starts_with("/)")) ipa = false;
    if (auto changed = rewrite(text, i, american)) {
      space_list(changed->words.front());
      if (expansions) expansions->push_back({result.size(), result.size() + changed->words.size()});
      result.append(changed->words);
      i = changed->finish;
    } else {
      space_list(text[i]);
      result.push_back(text[i++]);
    }
  }
  return result;
}

std::string clean_english_text(std::string_view text) {
  const auto points = kt2n::textplan::normalize_nfc(kt2n::textplan::from_utf8(text));
  std::u32string result;
  result.reserve(points.size());
  bool pending_space = false;
  for (auto point : points) {
    if (point == 0x0b) continue;
    if (kt2n::textplan::py_isspace(point)) {
      pending_space = !result.empty();
      continue;
    }
    if (point < 0x20 || (point >= 0x7f && point <= 0x9f) || (point >= 0x200b && point <= 0x200f)
        || (point >= 0x202a && point <= 0x202e) || (point >= 0x2060 && point <= 0x206f) || point == 0xfeff) continue;
    if (point == U'‘' || point == U'’') point = U'\'';
    if (point == U'−') point = U'-';
    if (pending_space) result.push_back(U' ');
    result.push_back(point);
    pending_space = false;
  }
  return kt2n::textplan::to_utf8(result);
}

}  // namespace mm_pokka
