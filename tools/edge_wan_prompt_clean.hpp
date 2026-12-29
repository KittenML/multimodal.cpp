#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>

// The Wan publisher cleans a prompt before tokenizing it (wan/modules/tokenizers.py: ftfy.fix_text, html.unescape,
// runs of white space become one space, ends trimmed). Without this a line break, a curly quote or a full-width comma
// reaches umT5 as other tokens than the model's own pipeline produces. Plain single-spaced text passes unchanged.
// Not covered, all rare: ftfy's repair of wrongly decoded text, which includes the control characters U+0080 to U+009F;
// NFC normalization; the letter ligatures U+0149, U+01C4 to U+01CC, U+01F1 to U+01F3 and U+FB05; half- and full-width
// forms from U+FF5F on, such as half-width kana and currency signs; terminal escape codes. Of the HTML entities: other
// names, no semicolon, more than 11 characters (numbers padded with zeros), nested more than twice, and the numbers of
// other control characters than 9 to 13, of surrogates and of noncharacters. In a text with a '<' the publisher also
// keeps a curly quote, ligature or full-width character that was written as an entity; here it becomes plain.
namespace wan_prompt {

inline void append_utf8(std::string& out, uint32_t c) {
    if (c < 0x80) {
        out += static_cast<char>(c);
    } else if (c < 0x800) {
        out += static_cast<char>(0xC0 | (c >> 6));
        out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        out += static_cast<char>(0xE0 | (c >> 12));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (c >> 18));
        out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
    }
}

// Next code point of `s` at `i` (advances `i`). A malformed byte is returned as 0x110000 + byte and copied through.
// Overlong forms are not checked: they come back as the character they spell.
inline uint32_t next_code_point(const std::string& s, size_t& i) {
    const auto byte     = [&](size_t k) { return static_cast<uint32_t>(static_cast<unsigned char>(s[k])); };
    const uint32_t lead = byte(i);
    const size_t length = lead < 0x80 ? 1 : (lead >> 5) == 6 ? 2 : (lead >> 4) == 14 ? 3 : (lead >> 3) == 30 ? 4 : 0;
    if (length <= 1 || i + length > s.size()) {
        ++i;
        return lead < 0x80 ? lead : 0x110000 + lead;
    }
    uint32_t c = lead & (0x7Fu >> length);
    for (size_t k = 1; k < length; ++k) {
        if ((byte(i + k) >> 6) != 2) {
            ++i;
            return 0x110000 + lead;
        }
        c = (c << 6) | (byte(i + k) & 0x3F);
    }
    if (c > 0x10FFFF) {
        ++i;
        return 0x110000 + lead;
    }
    i += length;
    return c;
}

inline std::string unescape_html(const std::string& s) {
    static const std::pair<const char*, uint32_t> names[] = {
        {"amp", '&'}, {"lt", '<'}, {"gt", '>'}, {"quot", '"'}, {"apos", '\''}, {"nbsp", 0xA0}, {"copy", 0xA9}, {"reg", 0xAE},
        {"deg", 0xB0}, {"times", 0xD7}, {"ndash", 0x2013}, {"mdash", 0x2014}, {"lsquo", 0x2018}, {"rsquo", 0x2019},
        {"ldquo", 0x201C}, {"rdquo", 0x201D}, {"hellip", 0x2026}, {"trade", 0x2122}};
    std::string out;
    for (size_t i = 0; i < s.size();) {
        const size_t length = s[i] == '&' ? s.substr(i, 11).find(';') : std::string::npos;  // "&#x10FFFF;" is the longest
        uint32_t c          = 0;
        if (length != std::string::npos) {
            const std::string name = s.substr(i + 1, length - 1);
            if (name.size() > 1 && name[0] == '#') {
                const bool hex     = name[1] == 'x' || name[1] == 'X';
                const char* digits = hex ? "0123456789abcdefABCDEF" : "0123456789";
                const size_t start = hex ? 2 : 1;
                const bool number  = name.find_first_not_of(digits, start) == std::string::npos;
                const auto v       = std::strtoul(name.c_str() + start, nullptr, hex ? 16 : 10);
                // 9 to 13 become white space in clean(), except 11, which it removes like the publisher
                if (number && ((v >= 9 && v <= 13) || v >= 0x20) && v < 0x110000 && (v < 0xD800 || v > 0xDFFF)) {
                    c = static_cast<uint32_t>(v);
                }
            }
            for (const auto& item : names) {
                if (name == item.first) {
                    c = item.second;
                }
            }
        }
        if (c != 0) {
            append_utf8(out, c);
            i += length + 1;
        } else {
            out += s[i++];
        }
    }
    return out;
}

inline std::string clean(const std::string& text) {
    std::string source = text;
    for (int pass = 0; pass < 3 && source.find('&') != std::string::npos; ++pass) {
        source = unescape_html(source);
    }
    static const std::pair<uint32_t, const char*> ligatures[] = {
        {0x0132, "IJ"}, {0x0133, "ij"}, {0xFB00, "ff"}, {0xFB01, "fi"}, {0xFB02, "fl"}, {0xFB03, "ffi"}, {0xFB04, "ffl"}, {0xFB06, "st"}};
    std::string out;
    bool space = false;
    for (size_t i = 0; i < source.size();) {
        uint32_t c = next_code_point(source, i);
        if (c >= 0x110000) {
            out += space && !out.empty() ? " " : "";
            space = false;
            out += static_cast<char>(c - 0x110000);
            continue;
        }
        if ((c >= 9 && c <= 13) || c == ' ' || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
            c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000) {
            space = space || c != 11;  // a vertical tab is a control character to ftfy: removed, not a space
            continue;
        }
        if (c < 0x20 || c == 0x7F || (c >= 0x206A && c <= 0x206F) || c == 0xFEFF || (c >= 0xFFF9 && c <= 0xFFFC)) {
            continue;
        }
        if (space && !out.empty()) {
            out += ' ';
        }
        space = false;
        if (c == 0x02BC || (c >= 0x2018 && c <= 0x201B)) {
            c = '\'';
        } else if (c >= 0x201C && c <= 0x201F) {
            c = '"';
        } else if (c >= 0xFF01 && c <= 0xFF5E) {
            c -= 0xFEE0;  // full-width ASCII, e.g. the commas of a Chinese prompt
        }
        const char* expanded = nullptr;
        for (const auto& item : ligatures) {
            if (c == item.first) {
                expanded = item.second;
            }
        }
        if (expanded != nullptr) {
            out += expanded;
        } else {
            append_utf8(out, c);
        }
    }
    return out;
}

}  // namespace wan_prompt
