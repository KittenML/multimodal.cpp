// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
// Minimal JSON field readers for flat request objects (no allocation games).
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sano::json {

inline void put_utf8(uint32_t cp, std::string & out) {
    if (cp < 0x80) out.push_back(static_cast<char>(cp));
    else if (cp < 0x800) { out.push_back(static_cast<char>(0xC0 | (cp >> 6))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
    else if (cp < 0x10000) { out.push_back(static_cast<char>(0xE0 | (cp >> 12))); out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
    else { out.push_back(static_cast<char>(0xF0 | (cp >> 18))); out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F))); out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
}

// Finds "key" at the top level of a flat object and returns the position after ':'.
inline size_t find_value(const std::string & s, const std::string & key) {
    const std::string needle = "\"" + key + "\"";
    size_t at = 0;
    while ((at = s.find(needle, at)) != std::string::npos) {
        // reject matches inside string values: count unescaped quotes before 'at'
        size_t quotes = 0;
        for (size_t i = 0; i < at; ++i) {
            if (s[i] == '\\') { ++i; continue; }
            if (s[i] == '"') ++quotes;
        }
        size_t p = at + needle.size();
        if (quotes % 2 == 0) {
            while (p < s.size() && isspace(static_cast<unsigned char>(s[p]))) ++p;
            if (p < s.size() && s[p] == ':') {
                ++p;
                while (p < s.size() && isspace(static_cast<unsigned char>(s[p]))) ++p;
                return p;
            }
        }
        at = p;
    }
    return std::string::npos;
}

inline std::optional<std::string> get_string(const std::string & s, const std::string & key) {
    size_t p = find_value(s, key);
    if (p == std::string::npos || p >= s.size() || s[p] != '"') return std::nullopt;
    std::string out;
    for (++p; p < s.size(); ++p) {
        const char c = s[p];
        if (c == '"') return out;
        if (c != '\\') { out.push_back(c); continue; }
        if (++p >= s.size()) return std::nullopt;
        switch (s[p]) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (p + 4 >= s.size()) return std::nullopt;
                uint32_t cp = std::stoul(s.substr(p + 1, 4), nullptr, 16);
                p += 4;
                if (cp >= 0xD800 && cp < 0xDC00 && p + 6 < s.size() && s[p + 1] == '\\' && s[p + 2] == 'u') {
                    const uint32_t lo = std::stoul(s.substr(p + 3, 4), nullptr, 16);
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    p += 6;
                }
                put_utf8(cp, out);
                break;
            }
            default: return std::nullopt;
        }
    }
    return std::nullopt;
}

inline std::optional<double> get_number(const std::string & s, const std::string & key) {
    size_t p = find_value(s, key);
    if (p == std::string::npos) return std::nullopt;
    try { size_t used = 0; double v = std::stod(s.substr(p, 32), &used); if (used == 0) return std::nullopt; return v; }
    catch (...) { return std::nullopt; }
}

inline std::optional<bool> get_bool(const std::string & s, const std::string & key) {
    size_t p = find_value(s, key);
    if (p == std::string::npos) return std::nullopt;
    if (s.compare(p, 4, "true") == 0) return true;
    if (s.compare(p, 5, "false") == 0) return false;
    return std::nullopt;
}

// Top-level keys of a flat or nested JSON object (values are skipped, nesting balanced). Malformed input -> {}.
inline std::vector<std::string> keys(const std::string & s) {
    std::vector<std::string> out;
    size_t p = 0;
    auto ws = [&] { while (p < s.size() && isspace(static_cast<unsigned char>(s[p]))) ++p; };
    auto skip_string = [&]() -> bool {  // at '"'
        for (++p; p < s.size(); ++p) {
            if (s[p] == '\\') { ++p; continue; }
            if (s[p] == '"') { ++p; return true; }
        }
        return false;
    };
    ws();
    if (p >= s.size() || s[p] != '{') return {};
    ++p;
    for (;;) {
        ws();
        if (p < s.size() && s[p] == '}') return out;
        if (p >= s.size() || s[p] != '"') return {};
        const size_t k0 = p + 1;
        if (!skip_string()) return {};
        out.push_back(s.substr(k0, p - 1 - k0));
        ws();
        if (p >= s.size() || s[p] != ':') return {};
        ++p;
        ws();
        int depth = 0;
        while (p < s.size()) {
            const char c = s[p];
            if (c == '"') { if (!skip_string()) return {}; continue; }
            if (c == '{' || c == '[') ++depth;
            else if (c == '}' || c == ']') { if (depth == 0) break; --depth; }
            else if (c == ',' && depth == 0) break;
            ++p;
        }
        if (p >= s.size()) return {};
        if (s[p] == ',') { ++p; continue; }
        if (s[p] == '}') return out;
        return {};
    }
}

inline std::string escape(const std::string & v) {
    std::string o;
    for (char c : v) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (static_cast<unsigned char>(c) < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o.push_back(c);
    }
    return o;
}

}  // namespace sano::json
