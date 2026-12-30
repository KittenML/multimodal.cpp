// Part of kitten-inference (Apache-2.0). See spoken_numbers.hpp.
#include "spoken_numbers.hpp"

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <regex>
#include <string_view>
#include <vector>

#include "tiny_en/num_words.hpp"

namespace kt_numbers {
namespace {

using std::string;
using kt_tinyen::num_cardinal;

bool digit(char c) { return c >= '0' && c <= '9'; }
bool alpha(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool alnum(char c) { return digit(c) || alpha(c); }
char at(const string& s, size_t i) { return i < s.size() ? s[i] : '\0'; }
// The character before position i is one of `set`, a letter or a digit: what starts at i is part of something longer.
bool joined(const string& s, size_t i, const char* set) {
    return i && (alnum(s[i - 1]) || std::string_view(set).find(s[i - 1]) != std::string_view::npos);
}
bool ends_with(const string& s, size_t end, const string& tail) {
    return end >= tail.size() && s.compare(end - tail.size(), tail.size(), tail) == 0;
}

// The number at `from` is a price: after a currency sign, "9.50 pm" is per month.
bool priced(const string& s, size_t from) {
    if (from && s[from - 1] == ' ') --from;
    for (const char* sign : {"$", "\xc2\xa3", "\xe2\x82\xac", "\xc2\xa5", "\xe2\x82\xb9", "USD", "GBP", "EUR", "Rs", "Rs."})
        if (ends_with(s, from, sign)) return true;
    return false;
}
// `re` matches in the few characters that end at `end`.
bool preceded(const string& s, size_t end, const std::regex& re) {
    const size_t from = end > 40 ? end - 40 : 0;
    return std::regex_search(s.begin() + from, s.begin() + end, re,
                             from ? std::regex_constants::match_prev_avail : std::regex_constants::match_default);
}

// Every match of `re` becomes what `say` returns for it; `say` also gets where the match starts and ends.
template <class Say>
string rewrite(const string& s, const std::regex& re, Say say) {
    string out;
    size_t rest = 0;
    for (std::sregex_iterator m(s.begin(), s.end(), re), none; m != none; ++m) {
        const size_t from = static_cast<size_t>(m->position()), to = from + static_cast<size_t>(m->length());
        out.append(s, rest, from - rest);
        out += say(*m, from, to);
        rest = to;
    }
    out.append(s, rest, string::npos);
    return out;
}

// Digit by digit, with "oh" for 0: the 0.8 voices slur "zero" inside a run of digits.
string one_by_one(const string& digits) {
    string out;
    for (char c : digits) {
        if (!out.empty()) out += ' ';
        out += c == '0' ? string("oh") : num_cardinal(string(1, c));
    }
    return out;
}

// A bracket is part of a telephone number only around an area code: "(415) 555-0132", not "(555-0132)".
bool area_code(const string& s, size_t i) {
    if (at(s, i) != '(') return false;
    size_t j = i + 1;
    while (digit(at(s, j))) ++j;
    return j > i + 1 && at(s, j) == ')';
}

// A spaced "415 555 0132" or a bare "+442079460958" is a telephone number only after a word that says so.
bool cued(const string& s, size_t i) {
    static const std::regex cue(
        "\\b(?:call|phone|telephone|tel|ring|dial|fax|mobile|cell|text|whatsapp|contact|reach|number)\\b\\.?[^0-9.!?]*$",
        std::regex::icase);
    return preceded(s, i, cue);
}

// Telephone numbers are said digit by digit with a pause between the groups. Recognised: "+44 20 7946 0958",
// "(415) 555-0132", "415-555-0132", "1-800-555-0199", "555-0132" and numbers with a leading zero.
string phones(const string& s) {
    string out;
    size_t i = 0;
    while (i < s.size()) {
        const bool plus = s[i] == '+' && (digit(at(s, i + 1)) || at(s, i + 1) == '(');
        const bool label = i >= 2 && s[i - 1] == ':' && alpha(s[i - 2]);  // "Tel:+44 ..."
        if (!(plus || digit(s[i]) || area_code(s, i)) || (!label && joined(s, i, ".,-:/$+_"))) {
            out += s[i++];
            continue;
        }
        std::vector<string> groups;
        string separators;
        size_t j = i + (plus ? 1 : 0), end = j, total = 0;
        // No telephone number has more than 15 digits or 8 groups; stopping there keeps a long list linear.
        while (groups.size() <= 8 && total <= 15) {
            const bool bracket = at(s, j) == '(';
            if (bracket) ++j;
            const size_t first = j;
            while (digit(at(s, j))) ++j;
            if (j == first || (bracket && at(s, j) != ')')) break;
            groups.push_back(s.substr(first, j - first));
            total += j - first;
            if (bracket) ++j;
            end = j;
            const char c = at(s, j);
            if ((c == ' ' || c == '-' || c == '.') && (digit(at(s, j + 1)) || at(s, j + 1) == '(')) {
                separators += c;
                ++j;
            } else if (!(bracket && digit(c)) && c != '(') {
                break;
            }
        }
        const char after = at(s, end);
        const bool whole = !groups.empty() && groups.size() <= 8 && total <= 15 && !alnum(after) &&
                           !(digit(at(s, end + 1)) && (after == ',' || after == ':' || after == '/' || after == '.')) &&
                           after != '-';
        const size_t n = groups.size();
        bool phone = false;
        if (whole && plus) {  // not "+51.507400", "+12 500 000" or "+12500000"
            const bool thousands = n > 1 && separators == string(n - 1, ' ') &&
                                   std::all_of(groups.begin() + 1, groups.end(), [](const string& g) { return g.size() == 3; });
            phone = total >= 8 && !thousands && !(n == 2 && separators == ".") && (n > 1 || cued(s, i));
        } else if (whole && n == 3) {  // not the list "100 200 3000"
            phone = groups[0].size() == 3 && groups[1].size() == 3 && groups[2].size() == 4 &&
                    (separators != "  " || std::string_view(s).substr(i, end - i).find('(') != std::string_view::npos ||
                     cued(s, i));
        } else if (whole && n == 4) {
            phone = groups[0] == "1" && groups[1].size() == 3 && groups[2].size() == 3 && groups[3].size() == 4;
        } else if (whole && n == 2) {  // not the range "500-1000"
            phone = groups[0].size() == 3 && groups[1].size() == 4 && separators == "-" &&
                    !(ends_with(groups[0], 3, "00") && ends_with(groups[1], 4, "00"));
        }
        if (whole && !phone && !plus && n >= 2 && groups[0][0] == '0' && groups[0].size() >= 2 && groups[0].size() <= 5 &&
            total >= 9 && total <= 11 && separators.find('.') == string::npos) {
            phone = true;
            for (size_t g = 1; g < n; ++g) phone = phone && groups[g].size() >= 3;
        }
        if (!phone) {  // keep the first group and look again from the next one
            do out += s[i++];
            while (digit(at(s, i)));
            continue;
        }
        if (plus) out += "plus ";
        for (size_t g = 0; g < n; ++g) out += (g ? ", " : "") + one_by_one(groups[g]);
        i = end;
    }
    return out;
}

// After "p.m." a capital ends the sentence, except on a weekday, month or time zone: "5 p.m. Monday", "9 a.m. GMT".
bool sentence_ends(const string& s, size_t i) {
    static const std::regex goes_on(
        "(?:(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day|January|February|March|April|May|June|July|August|September|"
        "October|November|December|GMT|UTC|BST|CET|IST|ET|CT|PT|EST|EDT|CST|CDT|PST|PDT|Eastern|Central|Pacific)\\b");
    while (at(s, i) == ' ') ++i;
    if (i == s.size() || s[i] == '\n') return true;
    return s[i] >= 'A' && s[i] <= 'Z' &&
           !std::regex_search(s.begin() + i, s.end(), goes_on, std::regex_constants::match_continuous);
}

// "9am", "9.30 p.m.", "14:05", and ranges of them ("9am-5pm"). Only an unspaced dash makes a range: "July 4 - 6pm"
// is a date and a time.
string times(const string& s, const Letters& letters) {
    static const std::regex between(
        "((?:\\d:[0-5]\\d|\\d ?[AaPp]\\.?[Mm]\\.?))(?:-|\xe2\x80\x93|\xe2\x80\x94)"
        "(?=\\d{1,2}(?::[0-5]\\d|(?:\\.[0-5]\\d)? ?[AaPp]\\.?[Mm](?![A-Za-z])))");
    static const std::regex from_hour(
        "(^|[^A-Za-z0-9.:/_-])(\\d{1,2})(?:-|\xe2\x80\x93|\xe2\x80\x94)"
        "(?=\\d{1,2}(?::[0-5]\\d)? ?[AaPp]\\.?[Mm](?![A-Za-z]))");
    static const std::regex clock("(\\d{1,2})(?:([:.])([0-5]\\d))?(?:( ?)([AaPp])\\.?[Mm](\\.?)(?![A-Za-z0-9]))?");
    const string ranged = std::regex_replace(std::regex_replace(s, between, "$1 to "), from_hour, "$1$2 to ");
    return rewrite(ranged, clock, [&](const std::smatch& m, size_t from, size_t to) {
        const bool half = m[5].matched, colon = m[2].matched && m.str(2) == ":";
        if ((!colon && !half) || joined(ranged, from, ".,:$_") || priced(ranged, from)) return m.str(0);
        if (!half && (digit(at(ranged, to)) || at(ranged, to) == ':')) return m.str(0);  // 1:23:45
        if (half && m.length(4) && ranged.compare(to - 2, 2, "am") == 0 && ranged.compare(to, 2, " I") == 0 &&
            !alnum(at(ranged, to + 2)) && at(ranged, to + 2) != '\'')
            return m.str(0);  // "At level 5 am I eligible?"
        const int hour = std::stoi(m.str(1)), minute = m[3].matched ? std::stoi(m.str(3)) : 0;
        if (hour > 23 || (!colon && (hour < 1 || hour > 12))) return m.str(0);
        if (!hour && !half) return m.str(0);  // "0:30 into the video" is not a time of day
        const char meridiem = half ? static_cast<char>(m.str(5)[0] | 0x20) : '\0';
        string said = num_cardinal(static_cast<long long>(hour));
        if (minute)
            said += (minute < 10 ? " oh " : " ") + num_cardinal(static_cast<long long>(minute));
        else if (!meridiem && ranged.compare(to, 8, " o'clock") != 0)
            said += hour > 12 ? " hundred" : " o'clock";
        if (meridiem) said += string(" ") + (meridiem == 'a' ? letters.am : "PM");
        // The last stop of "p.m." can also end the sentence.
        if (m[6].matched && m.length(6) && sentence_ends(ranged, to)) said += '.';
        if (alpha(at(ranged, to))) said += ' ';  // "14:05h", "12:30GMT"
        return said;
    });
}

// "10-15", "2-3%", "1914-1918", "$100-$200": between rising numbers the dash is "to". "3080-12GB", dates and longer
// codes keep their dashes.
string ranges(const string& s) {
    // The first number is bounded: an open "\\d+" is tried from every digit of a long run, which is quadratic.
    static const std::regex range(
        "(\\d{1,15}(?:,\\d{3}){0,5}(?:\\.\\d{1,15})?)(%?)(?:-|\xe2\x80\x93)"
        "(?=(?:\\$|\xc2\xa3|\xe2\x82\xac)?(\\d+(?:,\\d{3})*(?:\\.\\d+)?)(?![\\d]|[-/:.,]\\d))");
    const auto value = [](string digits) {
        digits.erase(std::remove(digits.begin(), digits.end(), ','), digits.end());
        return std::strtod(digits.c_str(), nullptr);
    };
    return rewrite(s, range, [&](const std::smatch& m, size_t from, size_t) {
        if (joined(s, from, ".,-:/_+") || !(value(m.str(1)) < value(m.str(3)))) return m.str(0);
        return m.str(1) + m.str(2) + " to ";
    });
}

// "-5", "-$3": a minus sign, which both front ends could lose before a currency sign or a unit.
string minus_signs(const string& s) {
    static const std::regex sign("(?:-|\xe2\x88\x92)(?=(?:\\$|\xc2\xa3|\xe2\x82\xac)?\\d)");
    return rewrite(s, sign, [&](const std::smatch& m, size_t from, size_t) {
        const bool starts = !from || string(" \t\n(\"'").find(s[from - 1]) != string::npos;
        return starts ? string("minus ") : m.str(0);
    });
}

// "flat 4B" or "221B Baker Street": anywhere else a number with a B is billions.
bool address(const string& s, size_t from, size_t to) {
    static const std::regex before(
        "(?:\\b(?:flats?|rooms?|seats?|gates?|units?|apartments?|apt|suite|door|house|building|block|platform|stand|bay|"
        "class|grade|bus|route|exit|terminal|pier|desk|locker|section|question|exhibit|appendix|figure|table|item|"
        "live[sd]? at|living at|address)\\.?:?|\\bno\\.) ?#?$",
        std::regex::icase);
    static const std::regex street(
        ",? (?:[A-Z][A-Za-z']* ){1,3}(?:Street|St|Road|Rd|Avenue|Ave|Lane|Drive|Way|Close|Court|Place|Square|Terrace|"
        "Crescent|Boulevard|Blvd|Gardens|Grove|Walk|Mews|Parade|Quay)\\b");
    return preceded(s, from, before) ||
           std::regex_search(s.begin() + to, s.begin() + std::min(s.size(), to + 60), street,
                             std::regex_constants::match_continuous);
}

// House, flat, seat and gate numbers: "221B", "4a". "$2B", "1.5B" and, away from an address, "175B" are left to the
// front end as money or billions.
string letter_suffixes(const string& s, const Letters& letters) {
    static const std::regex suffix("(\\d{1,4})([A-Ha-cef])(?![A-Za-z0-9_'])");
    return rewrite(s, suffix, [&](const std::smatch& m, size_t from, size_t to) {
        if (joined(s, from, ".,_") || priced(s, from)) return m.str(0);
        for (const char* money : {" dollar", " pound", " euro"})
            if (s.compare(to, std::string(money).size(), money) == 0) return m.str(0);
        const char letter = m.str(2)[0];
        if (letter == 'B' && !address(s, from, to)) return m.str(0);
        if ((letter | 0x20) == 'e' && (at(s, to) == '+' || at(s, to) == '-') && digit(at(s, to + 1)))
            return m.str(0);  // 1e-5
        return num_cardinal(m.str(1)) + " " +
               ((letter | 0x20) == 'a' ? string(letters.a) : string(1, static_cast<char>(letter & ~0x20)));
    });
}

// Pounds, euros and "$1.5 billion". Both front ends already say the other dollar amounts.
string money(const string& s) {
    static const std::regex amount(
        "(\\$|\xc2\xa3|\xe2\x82\xac) ?"
        "(\\d{1,2}(?:,\\d{2}){1,6},\\d{3}(?!\\d)|\\d{1,3}(?:,\\d{3}){1,6}(?!\\d)|\\d{1,18})(?:\\.(\\d{1,18}))?"
        // A lone letter is a scale when attached, or a capital one space off: not "5 k-pop", "6 B-52", "10 M&S" or "30 m2".
        "(?: ?([Tt]housand|[Mm]illion|[Bb]illion|[Tt]rillion|bn|mn|tn)(?![A-Za-z0-9])|"
        "((?: (?=[KMB](?!&|-[A-Za-z0-9]|\x27[A-RT-Za-rt-z])))?[KkMmBb])(?![A-Za-z0-9]|\xc2[\xb2\xb3]))?");
    return rewrite(s, amount, [&](const std::smatch& m, size_t, size_t to) {
        if (alnum(at(s, to))) return m.str(0);
        const bool pound = m.str(1) == "\xc2\xa3", dollar = m.str(1) == "$";
        if (dollar && (m.length(4) < 2)) return m.str(0);
        const string unit = pound ? "pound" : dollar ? "dollar" : "euro", cents = m[3].matched ? m.str(3) : "";
        string whole;
        for (char c : m.str(2))
            if (c != ',') whole += c;
        const auto decimal = [&] {
            string said = num_cardinal(whole);
            if (!cents.empty()) said += " point " + one_by_one(cents);
            return said;
        };
        if (m[4].matched || m[5].matched) {
            string size = m[4].matched ? m.str(4) : m.str(5);
            if (size[0] == ' ') size.erase(0, 1);
            for (char& c : size) c = static_cast<char>(c | 0x20);
            const char* scale = size == "k" || size == "thousand"               ? "thousand"
                                : size[0] == 'm'                               ? "million"
                                : size[0] == 'b'                               ? "billion"
                                                                               : "trillion";
            return decimal() + " " + scale + " " + unit + "s";
        }
        if (cents.size() > 2) return decimal() + " " + unit + "s";
        const int part = cents.empty() ? 0 : std::stoi(cents) * (cents.size() == 1 ? 10 : 1);
        const bool none = whole.find_first_not_of('0') == string::npos;
        const string units = num_cardinal(whole) + " " + unit + (whole == "1" ? "" : "s");
        if (!part) return units;
        const string small = num_cardinal(static_cast<long long>(part)) + " " +
                             (pound ? (part == 1 ? "penny" : "pence") : (part == 1 ? "cent" : "cents"));
        return none ? small : units + " and " + small;
    });
}

// "007", "0800": digit by digit, so the zeros are not dropped. "0900" is "oh nine hundred".
string leading_zeros(const string& s) {
    static const std::regex zeros("0\\d{2,}");
    return rewrite(s, zeros, [&](const std::smatch& m, size_t from, size_t to) {
        const char after = at(s, to);
        const bool spaced = from >= 2 && s[from - 1] == ' ' && digit(s[from - 2]);  // "1 000 000"
        const bool part = spaced || joined(s, from, ".,:/-$_") || alpha(after) || after == ':' || after == '/' ||
                          after == '-' || (after == '.' && digit(at(s, to + 1)));
        if (part) return m.str(0);
        const string digits = m.str(0);
        if (digits.size() == 4 && digits[1] != '0' && digits.compare(2, 2, "00") == 0)
            return "oh " + num_cardinal(string(1, digits[1])) + " hundred";
        return one_by_one(digits);
    });
}

// Fraction signs are written out, "2 1/2" gets its "and" and "1/2 lb" its unit; the front ends then say the "1/2".
string fractions(string s) {
    static const struct { const char *sign, *written; } signs[] = {
        {"\xc2\xbd", "1/2"}, {"\xc2\xbc", "1/4"}, {"\xc2\xbe", "3/4"}, {"\xe2\x85\x93", "1/3"}, {"\xe2\x85\x94", "2/3"},
        {"\xe2\x85\x95", "1/5"}, {"\xe2\x85\x96", "2/5"}, {"\xe2\x85\x97", "3/5"}, {"\xe2\x85\x98", "4/5"},
        {"\xe2\x85\x99", "1/6"}, {"\xe2\x85\x9a", "5/6"}, {"\xe2\x85\x9b", "1/8"}, {"\xe2\x85\x9c", "3/8"},
        {"\xe2\x85\x9d", "5/8"}, {"\xe2\x85\x9e", "7/8"}};
    for (const auto& f : signs)
        for (size_t i = 0; (i = s.find(f.sign, i)) != string::npos;)
            s.replace(i, std::string_view(f.sign).size(),
                      string(i && alnum(s[i - 1]) ? " " : "") + (&f == signs && priced(s, i) ? "0.5" : f.written));
    if (s.find('/') == string::npos) return s;

    static const struct { const char *written, *one, *more; } units[] = {
        {"%", "percent", "percent"}, {"lb", "pound", "pounds"}, {"lbs", "pound", "pounds"},
        {"oz", "ounce", "ounces"}, {"kg", "kilogram", "kilograms"}, {"mg", "milligram", "milligrams"},
        {"ml", "milliliter", "milliliters"}, {"km", "kilometer", "kilometers"}, {"cm", "centimeter", "centimeters"},
        {"mm", "millimeter", "millimeters"}, {"mi", "mile", "miles"}, {"ft", "foot", "feet"}, {"hr", "hour", "hours"},
        {"hrs", "hour", "hours"}, {"min", "minute", "minutes"}, {"mins", "minute", "minutes"},
        {"sec", "second", "seconds"}, {"secs", "second", "seconds"}, {"tsp", "teaspoon", "teaspoons"},
        {"tbsp", "tablespoon", "tablespoons"}, {"mb", "megabyte", "megabytes"}, {"gb", "gigabyte", "gigabytes"},
        {"tb", "terabyte", "terabytes"}, {"mph", "mile per hour", "miles per hour"}};
    // Capitals matter: "Mb" is megabits, "mM" and "Mg" are chemistry, and "NE 1/4 Sec. 14" is a section of land.
    static const std::regex fraction(
        "(\\d[ -])?(\\d{1,2})/(\\d{1,2})(?:(?:rd|th|RD|TH)[Ss]\\b)?(?![\\d/]|(?:st|nd|rd|th|ST|ND|RD|TH)\\b)"
        "(?: ?(%|(?:[Ll][Bb][Ss]?|[Oo][Zz]|[Kk][Gg]|mg|MG|m[Ll]|ML|[Kk][Mm]|cm|CM|mm|[Mm]i|[Ff][Tt]|[Hh]rs?|HRS|"
        "mins?|MINS?|secs?|SECS|[Tt]sp|TSP|[Tt]bsp|TBSP|[MGT]B|mph|MPH)\\b)|([AaBbKkM])\\b)?((?:-|\xe2\x80\x93)(?=\\d))?");
    return rewrite(s, fraction, [&](const std::smatch& m, size_t from, size_t to) {
        size_t first = from;  // where the number starts
        while (first && digit(s[first - 1])) --first;
        const bool whole = m[1].matched && from - first < 3;  // not the year of "In 2024 1/2 of us"
        // Not "24/7", "50/60 Hz", "$3/4 lb", a date, or the end of "10/4 1/2" or "2.5 1/2".
        if (!is_fraction(m.str(2), m.str(3)) || (!m[1].matched && (first != from || priced(s, from))) ||
            joined(s, first, "/.:"))
            return m.str(0);
        string said = (whole ? string(1, s[from]) + " and " : m.str(1)) + m.str(2) + "/" + m.str(3), unit = m.str(4);
        for (char& c : unit) c = static_cast<char>(c | 0x20);
        for (const auto& u : units)
            if (unit == u.written) said += string(" ") + (whole ? u.more : u.one);
        if (m[5].matched) {  // "2 1/2M" is millions; the letter of "Phase 1/2a" and "Scale 1/5K" stays on its number
            const char letter = m.str(5)[0];
            if (!whole || letter == 'A' || (letter != 'k' && letter >= 'a')) return m.str(0);
            said += letter == 'M' ? " million" : letter == 'B' ? " billion" : " thousand";
        }
        if (!m[6].matched) return said + (alnum(at(s, to)) ? " " : "");
        // "1/2-3/4", "1/2-1" and "9 1/2-12" are ranges; "1/4-20" and "1 1/4-7" are screw threads.
        size_t end = to;
        while (digit(at(s, end))) ++end;
        const double limit = whole ? 4 * std::max(1.0, std::strtod(s.c_str() + first, nullptr)) : 4;
        return said + (at(s, end) == '/' || std::strtod(s.c_str() + to, nullptr) <= limit ? " to " : m.str(6));
    });
}

}  // namespace

bool is_fraction(const std::string& numerator, const std::string& denominator) {
    if (numerator.size() > 2 || denominator.size() > 2) return false;
    const int n = std::atoi(numerator.c_str()), d = std::atoi(denominator.c_str());
    return n < d && std::gcd(n, d) == 1;
}

std::string spoken_numbers(const std::string& text, const Letters& letters) {
    const string said = fractions(text);
    if (said.find_first_of("0123456789") == string::npos) return said;
    return leading_zeros(money(letter_suffixes(minus_signs(ranges(times(phones(said), letters))), letters)));
}

}  // namespace kt_numbers
