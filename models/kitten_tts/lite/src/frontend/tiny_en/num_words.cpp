// Part of kitten-inference (Apache-2.0). See num_words.hpp.
//
// How a cardinal is spoken:
//   - Split the number into groups of three digits from the right (units, thousands, millions, ...).
//   - Each non-zero group is said as "<d> hundred and <rest>" (or just "<d> hundred", or just "<rest>"), where
//     <rest> below 100 is a word up to nineteen or "<tens>-<unit>"; groups above the units add their scale word
//     ("thousand", "million", ...).
//   - Groups are joined with ", ", except that the units group is joined with " and " when it is below 100.
#include "num_words.hpp"

namespace kt_tinyen {
namespace {

// Keep the existing input limits while spelling the number directly from its digits.
#if defined(__SIZEOF_INT128__)
constexpr size_t kMaxDigits = 36;
#else
constexpr size_t kMaxDigits = 19;
#endif

const char* const kUnder20[20] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                                  "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
                                  "seventeen", "eighteen", "nineteen"};
const char* const kTensWord[10] = {"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty",
                                   "ninety"};
// Scale word of group g (g = 0 is the units group). 36 digits need groups 0..11.
const char* const kScale[12] = {"", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion",
                                "sextillion", "septillion", "octillion", "nonillion", "decillion"};

void say_below_100(unsigned n, std::string& out) {
    if (n < 20) { out += kUnder20[n]; return; }
    out += kTensWord[n / 10];
    if (n % 10) { out += '-'; out += kUnder20[n % 10]; }
}

void say_group(unsigned n, std::string& out) {  // 1 <= n <= 999
    unsigned h = n / 100, r = n % 100;
    if (h) {
        out += kUnder20[h];
        out += " hundred";
        if (r) out += " and ";
    }
    if (r) say_below_100(r, out);
}

bool trim_number(std::string_view& digits) {
    if (digits.empty()) return false;
    const size_t first = digits.find_first_not_of('0');
    digits.remove_prefix(first == std::string_view::npos ? digits.size() : first);
    return digits.size() <= kMaxDigits && digits.find_first_not_of("0123456789") == std::string_view::npos;
}

unsigned read_group(std::string_view digits) {  // one to three validated decimal digits
    unsigned value = 0;
    for (char digit : digits) value = value * 10 + static_cast<unsigned>(digit - '0');
    return value;
}

std::string say_cardinal(std::string_view digits) {
    if (digits.empty()) return "zero";
    std::string out;
    size_t end = (digits.size() - 1) % 3 + 1;
    for (size_t start = 0; start < digits.size(); start = end, end += 3) {
        const unsigned n = read_group(digits.substr(start, end - start));
        if (!n) continue;
        const size_t g = (digits.size() - end) / 3;
        if (!out.empty()) out += (g == 0 && n < 100) ? " and " : ", ";
        say_group(n, out);
        if (g) { out += ' '; out += kScale[g]; }
    }
    return out;
}

// The ordinal of one cardinal word: "one" -> "first", "twenty" -> "twentieth", "hundred" -> "hundredth".
std::string ordinal_word(const std::string& w) {
    if (w == "one") return "first";
    if (w == "two") return "second";
    if (w == "three") return "third";
    if (w == "five") return "fifth";
    if (w == "eight") return "eighth";
    if (w == "nine") return "ninth";
    if (w == "twelve") return "twelfth";
    if (!w.empty() && w.back() == 'y') return w.substr(0, w.size() - 1) + "ieth";
    return w + "th";
}

}  // namespace

std::string num_cardinal(std::string_view digits) {
    auto number = digits;
    return trim_number(number) ? say_cardinal(number) : std::string(digits);
}

std::string num_cardinal(long long v) {
    if (v < 0) return "minus " + num_cardinal(std::to_string(-v));
    return num_cardinal(std::to_string(v));
}

std::string num_ordinal(std::string_view digits) {
    // Only the last word changes: "one hundred and twenty-one" -> "one hundred and twenty-first".
    std::string c = num_cardinal(digits);
    size_t cut = c.find_last_of(" -");
    size_t start = cut == std::string::npos ? 0 : cut + 1;
    return c.substr(0, start) + ordinal_word(c.substr(start));
}

std::string num_year(std::string_view digits) {
    // A year is said in two halves ("nineteen eighty-four", "nineteen hundred", "nineteen oh-five"), except when the
    // first half is 0 or 100+, or a whole ten with a second half below 10 ("two thousand and five", "one thousand").
    auto number = digits;
    if (!trim_number(number)) return std::string(digits);
    if (number.size() < 3 || number.size() > 4) return say_cardinal(number);
    const auto first = number.substr(0, number.size() - 2);
    const unsigned century = read_group(first);
    const unsigned rest = read_group(number.substr(first.size()));
    if (century % 10 == 0 && rest < 10) return say_cardinal(number);
    std::string out = say_cardinal(first);
    out += ' ';
    if (rest == 0) out += "hundred";
    else if (rest < 10) { out += "oh-"; out += kUnder20[rest]; }
    else say_below_100(rest, out);
    return out;
}

std::string num_float(std::string_view dec) {
    // The shortest float form of an ordinary decimal is the input with trailing zeros of the fraction dropped
    // (keeping at least one digit); each fraction digit is said on its own.
    size_t dot = dec.find('.');
    std::string_view whole = dot == std::string_view::npos ? dec : dec.substr(0, dot);
    std::string_view frac = dot == std::string_view::npos ? std::string_view() : dec.substr(dot + 1);
    while (frac.size() > 1 && frac.back() == '0') frac.remove_suffix(1);
    std::string out = num_cardinal(whole.empty() ? std::string_view("0") : whole);
    out += " point";
    if (frac.empty()) frac = "0";
    for (char c : frac) { out += ' '; out += kUnder20[c - '0']; }
    return out;
}

}  // namespace kt_tinyen
