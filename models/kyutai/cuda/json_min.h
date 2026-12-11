// Minimal JSON value + parser for the Kyutai pack (config.json, safetensors headers, tool inputs). Header-only,
// namespace kyutai::mj so it never clashes with the core's or the server's JSON libraries.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace kyutai::mj {

struct Value {
  enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<Value> a;
  std::map<std::string, Value> o;

  bool has(const std::string& k) const { return t == Obj && o.count(k); }
  const Value& operator[](const std::string& k) const {
    auto it = o.find(k);
    if (t != Obj || it == o.end()) throw std::runtime_error("json: missing key '" + k + "'");
    return it->second;
  }
  const Value& operator[](size_t i) const {
    if (t != Arr || i >= a.size()) throw std::runtime_error("json: bad index");
    return a[i];
  }
  size_t size() const { return t == Arr ? a.size() : o.size(); }
  double num() const {
    if (t == Num) return n;
    if (t == Bool) return b ? 1 : 0;
    throw std::runtime_error("json: not a number");
  }
  int64_t i64() const { return (int64_t)num(); }
  int i32() const { return (int)num(); }
  const std::string& str() const {
    if (t != Str) throw std::runtime_error("json: not a string");
    return s;
  }
  double num_or(const std::string& k, double d) const { return has(k) && (*this)[k].t == Num ? (*this)[k].n : d; }
  std::string str_or(const std::string& k, const std::string& d) const {
    return has(k) && (*this)[k].t == Str ? (*this)[k].s : d;
  }
  bool bool_or(const std::string& k, bool d) const { return has(k) && (*this)[k].t == Bool ? (*this)[k].b : d; }
};

struct Parser {
  const char* p;
  const char* e;
  [[noreturn]] void fail(const char* what) { throw std::runtime_error(std::string("json parse: ") + what); }
  void ws() {
    while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
  }
  static void put_utf8(std::string& out, uint32_t c) {
    if (c < 0x80) out += (char)c;
    else if (c < 0x800) {
      out += (char)(0xC0 | (c >> 6));
      out += (char)(0x80 | (c & 63));
    } else if (c < 0x10000) {
      out += (char)(0xE0 | (c >> 12));
      out += (char)(0x80 | ((c >> 6) & 63));
      out += (char)(0x80 | (c & 63));
    } else {
      out += (char)(0xF0 | (c >> 18));
      out += (char)(0x80 | ((c >> 12) & 63));
      out += (char)(0x80 | ((c >> 6) & 63));
      out += (char)(0x80 | (c & 63));
    }
  }
  uint32_t hex4() {
    if (e - p < 4) fail("short \\u");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = *p++;
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0';
      else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
      else fail("bad hex");
    }
    return v;
  }
  std::string string() {
    if (*p != '"') fail("expected string");
    ++p;
    std::string out;
    while (p < e && *p != '"') {
      if (*p == '\\') {
        ++p;
        if (p >= e) fail("bad escape");
        char c = *p++;
        switch (c) {
          case '"': out += '"'; break;
          case '\\': out += '\\'; break;
          case '/': out += '/'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'n': out += '\n'; break;
          case 'r': out += '\r'; break;
          case 't': out += '\t'; break;
          case 'u': {
            uint32_t c1 = hex4();
            if (c1 >= 0xD800 && c1 < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
              p += 2;
              uint32_t c2 = hex4();
              c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
            }
            put_utf8(out, c1);
            break;
          }
          default: fail("bad escape");
        }
      } else {
        out += *p++;
      }
    }
    if (p >= e) fail("unterminated string");
    ++p;
    return out;
  }
  Value value(int depth = 0) {
    if (depth > 64) fail("too deep");
    ws();
    if (p >= e) fail("unexpected end");
    Value v;
    if (*p == '{') {
      v.t = Value::Obj;
      ++p;
      ws();
      if (*p == '}') {
        ++p;
        return v;
      }
      for (;;) {
        ws();
        std::string k = string();
        ws();
        if (*p != ':') fail("expected :");
        ++p;
        v.o[k] = value(depth + 1);
        ws();
        if (*p == ',') {
          ++p;
          continue;
        }
        if (*p == '}') {
          ++p;
          return v;
        }
        fail("expected , or }");
      }
    }
    if (*p == '[') {
      v.t = Value::Arr;
      ++p;
      ws();
      if (*p == ']') {
        ++p;
        return v;
      }
      for (;;) {
        v.a.push_back(value(depth + 1));
        ws();
        if (*p == ',') {
          ++p;
          continue;
        }
        if (*p == ']') {
          ++p;
          return v;
        }
        fail("expected , or ]");
      }
    }
    if (*p == '"') {
      v.t = Value::Str;
      v.s = string();
      return v;
    }
    if (e - p >= 4 && std::string(p, 4) == "true") {
      p += 4;
      v.t = Value::Bool;
      v.b = true;
      return v;
    }
    if (e - p >= 5 && std::string(p, 5) == "false") {
      p += 5;
      v.t = Value::Bool;
      return v;
    }
    if (e - p >= 4 && std::string(p, 4) == "null") {
      p += 4;
      return v;
    }
    char* end = nullptr;
    std::string tmp(p, std::min<size_t>(64, e - p));
    v.n = std::strtod(tmp.c_str(), &end);
    if (end == tmp.c_str()) fail("bad value");
    p += end - tmp.c_str();
    v.t = Value::Num;
    return v;
  }
};

inline Value parse(const std::string& text) {
  Parser ps{text.data(), text.data() + text.size()};
  Value v = ps.value();
  ps.ws();
  if (ps.p != ps.e) ps.fail("trailing garbage");
  return v;
}

inline std::string quote(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          snprintf(buf, sizeof buf, "\\u%04x", c);
          out += buf;
        } else {
          out += (char)c;
        }
    }
  }
  return out + "\"";
}

}  // namespace kyutai::mj
