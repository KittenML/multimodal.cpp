// Part of kitten-inference (Apache-2.0). See spoken_numbers.hpp.
#include "spoken_numbers.hpp"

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
        if (whole && plus) {
            phone = total >= 8;
        } else if (whole && n == 3) {
            phone = groups[0].size() == 3 && groups[1].size() == 3 && groups[2].size() == 4;
        } else if (whole && n == 4) {
            phone = groups[0] == "1" && groups[1].size() == 3 && groups[2].size() == 3 && groups[3].size() == 4;
        } else if (whole && n == 2) {
            phone = groups[0].size() == 3 && groups[1].size() == 4 && separators == "-";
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

// "9am", "9.30 p.m.", "14:05", and ranges of them ("9am-5pm").
string times(const string& s, const Letters& letters) {
    static const std::regex between(
        "((?:\\d:[0-5]\\d|\\d ?[AaPp]\\.?[Mm]\\.?)) ?(?:-|\xe2\x80\x93|\xe2\x80\x94) ?"
        "(?=\\d{1,2}(?::[0-5]\\d|(?:\\.[0-5]\\d)? ?[AaPp]\\.?[Mm](?![A-Za-z])))");
    static const std::regex from_hour(
        "\\b(\\d{1,2}) ?(?:-|\xe2\x80\x93|\xe2\x80\x94) ?(?=\\d{1,2}(?::[0-5]\\d)? ?[AaPp]\\.?[Mm](?![A-Za-z]))");
    static const std::regex clock("(\\d{1,2})(?:([:.])([0-5]\\d))?(?:( ?)([AaPp])\\.?[Mm](\\.?)(?![A-Za-z0-9]))?");
    const string ranged = std::regex_replace(std::regex_replace(s, between, "$1 to "), from_hour, "$1 to ");
    return rewrite(ranged, clock, [&](const std::smatch& m, size_t from, size_t to) {
        const bool half = m[5].matched, colon = m[2].matched && m.str(2) == ":";
        if ((!colon && !half) || joined(ranged, from, ".,:$_")) return m.str(0);
        if (!half && (digit(at(ranged, to)) || at(ranged, to) == ':')) return m.str(0);  // 1:23:45
        int hour = std::stoi(m.str(1));
        const int minute = m[3].matched ? std::stoi(m.str(3)) : 0;
        if (hour > 23 || (!colon && (hour < 1 || hour > 12))) return m.str(0);
        char meridiem = half ? static_cast<char>(m.str(5)[0] | 0x20) : '\0';
        if (!hour && !half) hour = 12, meridiem = 'a';
        string said = num_cardinal(static_cast<long long>(hour));
        if (minute)
            said += (minute < 10 ? " oh " : " ") + num_cardinal(static_cast<long long>(minute));
        else if (!meridiem && ranged.compare(to, 8, " o'clock") != 0)
            said += hour > 12 ? " hundred" : " o'clock";
        if (meridiem) said += string(" ") + (meridiem == 'a' ? letters.am : "PM");
        if (m[6].matched && m.length(6)) {  // the last stop of "p.m." also ends the sentence
            size_t next = to;
            while (at(ranged, next) == ' ') ++next;
            if (next == ranged.size() || (ranged[next] >= 'A' && ranged[next] <= 'Z')) said += '.';
        }
        return said;
    });
}

// "10-15", "2-3%", "1914-1918", "$100-$200": the dash is "to". Dates and longer codes keep their dashes.
string ranges(const string& s) {
    static const std::regex range(
        "(\\d+(?:,\\d{3})*(?:\\.\\d+)?%?)(?:-|\xe2\x80\x93| \xe2\x80\x93 )"
        "(?=(?:\\$|\xc2\xa3|\xe2\x82\xac)?\\d+(?:,\\d{3})*(?:\\.\\d+)?(?![\\d]|[-/:.,]\\d))");
    return rewrite(s, range, [&](const std::smatch& m, size_t from, size_t) {
        return joined(s, from, ".,-:/_+") ? m.str(0) : m.str(1) + " to ";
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

// House, flat, seat and gate numbers: "221B", "4a". A whole number with a B is the letter; "$2B" and "1.5B" are money
// or billions and are left to the front end.
string letter_suffixes(const string& s, const Letters& letters) {
    static const std::regex suffix("(\\d{1,4})([A-Ha-cef])(?![A-Za-z0-9_'])");
    return rewrite(s, suffix, [&](const std::smatch& m, size_t from, size_t to) {
        size_t before = from;
        if (before && s[before - 1] == ' ') --before;
        if (joined(s, from, ".,_") || ends_with(s, before, "$") || ends_with(s, before, "\xc2\xa3") ||
            ends_with(s, before, "\xe2\x82\xac"))
            return m.str(0);
        for (const char* money : {" dollar", " pound", " euro"})
            if (s.compare(to, std::string(money).size(), money) == 0) return m.str(0);
        const char letter = m.str(2)[0];
        if ((letter | 0x20) == 'e' && (at(s, to) == '+' || at(s, to) == '-') && digit(at(s, to + 1)))
            return m.str(0);  // 1e-5
        return num_cardinal(m.str(1)) + " " +
               ((letter | 0x20) == 'a' ? string(letters.a) : string(1, static_cast<char>(letter & ~0x20)));
    });
}

// Pounds, euros and "$1.5 billion". Both front ends already say the other dollar amounts.
string money(const string& s) {
    static const std::regex amount(
        "(\\$|\xc2\xa3|\xe2\x82\xac) ?(\\d{1,3}(?:,\\d{3}){1,6}(?!\\d)|\\d{1,18})(?:\\.(\\d{1,18}))?"
        "(?: ?([Tt]housand|[Mm]illion|[Bb]illion|[Tt]rillion|bn|mn|tn|[KkMmBb])(?![A-Za-z0-9]))?");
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
        if (m[4].matched) {
            string size = m.str(4);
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

// "007", "0800": digit by digit, so the zeros are not dropped.
string leading_zeros(const string& s) {
    static const std::regex zeros("0\\d{2,}");
    return rewrite(s, zeros, [&](const std::smatch& m, size_t from, size_t to) {
        const char after = at(s, to);
        const bool part = joined(s, from, ".,:/-$_") || alpha(after) || after == ':' || after == '/' || after == '-' ||
                          (after == '.' && digit(at(s, to + 1)));
        return part ? m.str(0) : one_by_one(m.str(0));
    });
}

}  // namespace

std::string spoken_numbers(const std::string& text, const Letters& letters) {
    if (text.find_first_of("0123456789") == std::string::npos) return text;
    return leading_zeros(money(letter_suffixes(minus_signs(ranges(times(phones(text), letters))), letters)));
}

}  // namespace kt_numbers
