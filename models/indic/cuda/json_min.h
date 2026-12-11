// Minimal JSON reader for the Indic plugin (safetensors headers and options_json). Header-only, no allocation
// tricks: objects keep insertion order in a vector plus an index. Numbers are doubles. Strings decode the JSON
// escapes including \uXXXX (with surrogate pairs) to UTF-8. Throws std::runtime_error on malformed input.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vci {

struct JValue {
  enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
  bool b = false;
  double num = 0;
  std::string str;
  std::vector<JValue> arr;
  std::vector<std::pair<std::string, JValue>> obj;
  std::map<std::string, size_t> idx;

  const JValue* get(const std::string& k) const {
    auto it = idx.find(k);
    return it == idx.end() ? nullptr : &obj[it->second].second;
  }
  std::string get_str(const std::string& k, const std::string& def = "") const {
    const JValue* v = get(k);
    return v && v->kind == Str ? v->str : def;
  }
  double get_num(const std::string& k, double def) const {
    const JValue* v = get(k);
    if (!v) return def;
    if (v->kind == Num) return v->num;
    if (v->kind == Bool) return v->b ? 1 : 0;
    if (v->kind == Str) return std::strtod(v->str.c_str(), nullptr);
    return def;
  }
  bool get_bool(const std::string& k, bool def) const {
    const JValue* v = get(k);
    if (!v) return def;
    if (v->kind == Bool) return v->b;
    if (v->kind == Num) return v->num != 0;
    if (v->kind == Str) return v->str == "true" || v->str == "1";
    return def;
  }
};

class JParser {
 public:
  explicit JParser(const std::string& s) : s_(s) {}
  JValue parse() {
    JValue v = value(0);
    ws();
    if (p_ != s_.size()) fail("trailing characters");
    return v;
  }

 private:
  const std::string& s_;
  size_t p_ = 0;

  [[noreturn]] void fail(const char* what) {
    throw std::runtime_error(std::string("json: ") + what + " at byte " + std::to_string(p_));
  }
  void ws() {
    while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) ++p_;
  }
  bool lit(const char* t) {
    size_t n = 0;
    while (t[n]) ++n;
    if (s_.compare(p_, n, t) == 0) { p_ += n; return true; }
    return false;
  }
  static void utf8(std::string& o, uint32_t c) {
    if (c < 0x80) o += char(c);
    else if (c < 0x800) { o += char(0xC0 | (c >> 6)); o += char(0x80 | (c & 0x3F)); }
    else if (c < 0x10000) { o += char(0xE0 | (c >> 12)); o += char(0x80 | ((c >> 6) & 0x3F)); o += char(0x80 | (c & 0x3F)); }
    else { o += char(0xF0 | (c >> 18)); o += char(0x80 | ((c >> 12) & 0x3F)); o += char(0x80 | ((c >> 6) & 0x3F)); o += char(0x80 | (c & 0x3F)); }
  }
  uint32_t hex4() {
    if (p_ + 4 > s_.size()) fail("short \\u escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = s_[p_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
      else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
      else fail("bad \\u escape");
    }
    return v;
  }
  std::string string() {
    if (s_[p_] != '"') fail("expected string");
    ++p_;
    std::string o;
    while (true) {
      if (p_ >= s_.size()) fail("unterminated string");
      char c = s_[p_++];
      if (c == '"') break;
      if (c != '\\') { o += c; continue; }
      if (p_ >= s_.size()) fail("bad escape");
      char e = s_[p_++];
      switch (e) {
        case '"': o += '"'; break;
        case '\\': o += '\\'; break;
        case '/': o += '/'; break;
        case 'b': o += '\b'; break;
        case 'f': o += '\f'; break;
        case 'n': o += '\n'; break;
        case 'r': o += '\r'; break;
        case 't': o += '\t'; break;
        case 'u': {
          uint32_t c1 = hex4();
          if (c1 >= 0xD800 && c1 < 0xDC00 && p_ + 6 <= s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
            p_ += 2;
            uint32_t c2 = hex4();
            c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
          }
          utf8(o, c1);
          break;
        }
        default: fail("bad escape");
      }
    }
    return o;
  }
  JValue value(int depth) {
    if (depth > 64) fail("nesting too deep");
    ws();
    if (p_ >= s_.size()) fail("unexpected end");
    JValue v;
    char c = s_[p_];
    if (c == '{') {
      v.kind = JValue::Obj;
      ++p_;
      ws();
      if (p_ < s_.size() && s_[p_] == '}') { ++p_; return v; }
      while (true) {
        ws();
        std::string k = string();
        ws();
        if (p_ >= s_.size() || s_[p_] != ':') fail("expected ':'");
        ++p_;
        JValue x = value(depth + 1);
        v.idx[k] = v.obj.size();
        v.obj.emplace_back(std::move(k), std::move(x));
        ws();
        if (p_ < s_.size() && s_[p_] == ',') { ++p_; continue; }
        if (p_ < s_.size() && s_[p_] == '}') { ++p_; break; }
        fail("expected ',' or '}'");
      }
    } else if (c == '[') {
      v.kind = JValue::Arr;
      ++p_;
      ws();
      if (p_ < s_.size() && s_[p_] == ']') { ++p_; return v; }
      while (true) {
        v.arr.push_back(value(depth + 1));
        ws();
        if (p_ < s_.size() && s_[p_] == ',') { ++p_; continue; }
        if (p_ < s_.size() && s_[p_] == ']') { ++p_; break; }
        fail("expected ',' or ']'");
      }
    } else if (c == '"') {
      v.kind = JValue::Str;
      v.str = string();
    } else if (lit("true")) {
      v.kind = JValue::Bool; v.b = true;
    } else if (lit("false")) {
      v.kind = JValue::Bool; v.b = false;
    } else if (lit("null")) {
      v.kind = JValue::Null;
    } else {
      const char* b = s_.c_str() + p_;
      char* e = nullptr;
      v.num = std::strtod(b, &e);
      if (e == b) fail("bad value");
      v.kind = JValue::Num;
      p_ += size_t(e - b);
    }
    return v;
  }
};

inline JValue json_parse(const std::string& s) { return JParser(s).parse(); }

inline std::string json_escape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 2);
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += char(c);
    }
  }
  return o;
}

}  // namespace vci
