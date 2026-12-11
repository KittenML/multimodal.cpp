// kjson.h: minimal JSON reader for the Kyutai pack metadata (pack.json) and safetensors headers.
// Parses objects, arrays, strings (with \uXXXX escapes, BMP + surrogate pairs), numbers, true/false/null.
// Throws std::runtime_error on malformed input. Header-only, no dependencies.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace kjson {

struct Value {
  enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<Value> arr;
  std::vector<std::pair<std::string, Value>> obj;

  const Value* find(const std::string& k) const {
    if (type != OBJ) return nullptr;
    for (const auto& kv : obj)
      if (kv.first == k) return &kv.second;
    return nullptr;
  }
  const Value& at(const std::string& k) const {
    const Value* v = find(k);
    if (!v) throw std::runtime_error("json: missing key '" + k + "'");
    return *v;
  }
  const Value& operator[](size_t i) const {
    if (type != ARR || i >= arr.size()) throw std::runtime_error("json: index out of range");
    return arr[i];
  }
  double as_num() const {
    if (type != NUM) throw std::runtime_error("json: not a number");
    return num;
  }
  long long as_int() const { return (long long)as_num(); }
  const std::string& as_str() const {
    if (type != STR) throw std::runtime_error("json: not a string");
    return str;
  }
  bool as_bool() const {
    if (type != BOOL) throw std::runtime_error("json: not a bool");
    return b;
  }
  size_t size() const { return type == ARR ? arr.size() : type == OBJ ? obj.size() : 0; }
};

class Parser {
 public:
  Parser(const char* p, size_t n) : p_(p), e_(p + n) {}
  Value parse() {
    Value v = value();
    ws();
    if (p_ != e_) fail("trailing data");
    return v;
  }

 private:
  const char* p_;
  const char* e_;
  [[noreturn]] void fail(const char* m) { throw std::runtime_error(std::string("json: ") + m); }
  void ws() {
    while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
  }
  char peek() {
    ws();
    if (p_ >= e_) fail("unexpected end");
    return *p_;
  }
  void expect(char c) {
    if (peek() != c) fail("unexpected character");
    ++p_;
  }
  static void put_utf8(std::string& s, uint32_t cp) {
    if (cp < 0x80) s += (char)cp;
    else if (cp < 0x800) { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
      s += (char)(0xE0 | (cp >> 12)); s += (char)(0x80 | ((cp >> 6) & 0x3F)); s += (char)(0x80 | (cp & 0x3F));
    } else {
      s += (char)(0xF0 | (cp >> 18)); s += (char)(0x80 | ((cp >> 12) & 0x3F));
      s += (char)(0x80 | ((cp >> 6) & 0x3F)); s += (char)(0x80 | (cp & 0x3F));
    }
  }
  uint32_t hex4() {
    if (e_ - p_ < 4) fail("bad \\u escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
      const char c = *p_++;
      v <<= 4;
      if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
      else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
      else fail("bad hex digit");
    }
    return v;
  }
  std::string string() {
    expect('"');
    std::string s;
    while (true) {
      if (p_ >= e_) fail("unterminated string");
      const char c = *p_++;
      if (c == '"') break;
      if (c != '\\') { s += c; continue; }
      if (p_ >= e_) fail("bad escape");
      const char x = *p_++;
      switch (x) {
        case '"': s += '"'; break;
        case '\\': s += '\\'; break;
        case '/': s += '/'; break;
        case 'b': s += '\b'; break;
        case 'f': s += '\f'; break;
        case 'n': s += '\n'; break;
        case 'r': s += '\r'; break;
        case 't': s += '\t'; break;
        case 'u': {
          uint32_t cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && e_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
            p_ += 2;
            const uint32_t lo = hex4();
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          put_utf8(s, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
    return s;
  }
  Value value() {
    const char c = peek();
    Value v;
    if (c == '{') {
      ++p_;
      v.type = Value::OBJ;
      if (peek() == '}') { ++p_; return v; }
      while (true) {
        std::string k = string();
        expect(':');
        v.obj.emplace_back(std::move(k), value());
        const char d = peek();
        ++p_;
        if (d == '}') break;
        if (d != ',') fail("expected , or }");
      }
    } else if (c == '[') {
      ++p_;
      v.type = Value::ARR;
      if (peek() == ']') { ++p_; return v; }
      while (true) {
        v.arr.push_back(value());
        const char d = peek();
        ++p_;
        if (d == ']') break;
        if (d != ',') fail("expected , or ]");
      }
    } else if (c == '"') {
      v.type = Value::STR;
      v.str = string();
    } else if (c == 't' && e_ - p_ >= 4 && std::string(p_, 4) == "true") {
      p_ += 4; v.type = Value::BOOL; v.b = true;
    } else if (c == 'f' && e_ - p_ >= 5 && std::string(p_, 5) == "false") {
      p_ += 5; v.type = Value::BOOL; v.b = false;
    } else if (c == 'n' && e_ - p_ >= 4 && std::string(p_, 4) == "null") {
      p_ += 4;
    } else {
      const char* s = p_;
      while (p_ < e_ && (std::strchr("+-.eE0123456789", *p_) != nullptr)) ++p_;
      if (s == p_) fail("unexpected token");
      v.type = Value::NUM;
      v.num = std::strtod(std::string(s, p_).c_str(), nullptr);
    }
    return v;
  }
};

inline Value parse(const std::string& s) { return Parser(s.data(), s.size()).parse(); }

}  // namespace kjson
