#include "json_lite.h"

#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace vc::json {

const Value* Value::get(std::string_view key) const {
  if (type != Type::Object) return nullptr;
  for (const auto& kv : obj)
    if (kv.first == key) return &kv.second;
  return nullptr;
}

std::string Value::string_or(std::string_view key, std::string fallback) const {
  const Value* v = get(key);
  return v && v->is_string() ? v->str : fallback;
}

double Value::number_or(std::string_view key, double fallback) const {
  const Value* v = get(key);
  return v && v->is_number() ? v->num : fallback;
}

bool Value::bool_or(std::string_view key, bool fallback) const {
  const Value* v = get(key);
  return v && v->is_bool() ? v->b : fallback;
}

namespace {

struct Parser {
  std::string_view s;
  size_t i = 0;
  std::string err;

  bool fail(const char* what) {
    if (err.empty()) {
      size_t line = 1, col = 1;
      for (size_t k = 0; k < i && k < s.size(); ++k) {
        if (s[k] == '\n') { ++line; col = 1; } else { ++col; }
      }
      err = "line " + std::to_string(line) + " col " + std::to_string(col) + ": " + what;
    }
    return false;
  }
  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }
  bool lit(std::string_view w) {
    if (s.substr(i, w.size()) != w) return false;
    i += w.size();
    return true;
  }
  static void put_utf8(std::string& o, uint32_t cp) {
    if (cp < 0x80) {
      o += char(cp);
    } else if (cp < 0x800) {
      o += char(0xC0 | (cp >> 6));
      o += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      o += char(0xE0 | (cp >> 12));
      o += char(0x80 | ((cp >> 6) & 0x3F));
      o += char(0x80 | (cp & 0x3F));
    } else {
      o += char(0xF0 | (cp >> 18));
      o += char(0x80 | ((cp >> 12) & 0x3F));
      o += char(0x80 | ((cp >> 6) & 0x3F));
      o += char(0x80 | (cp & 0x3F));
    }
  }
  bool hex4(uint32_t* out) {
    if (i + 4 > s.size()) return fail("short \\u escape");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = s[i++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
      else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
      else return fail("bad \\u escape");
    }
    *out = v;
    return true;
  }
  bool string(std::string* o) {
    ++i;  // opening quote
    while (true) {
      if (i >= s.size()) return fail("unterminated string");
      const char c = s[i++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) return fail("control character in string");
      if (c != '\\') {
        *o += c;
        continue;
      }
      if (i >= s.size()) return fail("unterminated escape");
      const char e = s[i++];
      switch (e) {
        case '"': *o += '"'; break;
        case '\\': *o += '\\'; break;
        case '/': *o += '/'; break;
        case 'b': *o += '\b'; break;
        case 'f': *o += '\f'; break;
        case 'n': *o += '\n'; break;
        case 'r': *o += '\r'; break;
        case 't': *o += '\t'; break;
        case 'u': {
          uint32_t cp = 0;
          if (!hex4(&cp)) return false;
          if (cp >= 0xD800 && cp < 0xDC00) {
            uint32_t lo = 0;
            if (!lit("\\u") || !hex4(&lo) || lo < 0xDC00 || lo >= 0xE000) return fail("bad surrogate pair");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else if (cp >= 0xDC00 && cp < 0xE000) {
            return fail("lone low surrogate");
          }
          put_utf8(*o, cp);
          break;
        }
        default: return fail("bad escape");
      }
    }
  }
  bool number(Value* v) {
    const size_t start = i;
    if (i < s.size() && s[i] == '-') ++i;
    if (i >= s.size() || !(s[i] >= '0' && s[i] <= '9')) return fail("bad number");
    while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.' || s[i] == 'e' || s[i] == 'E' ||
                            s[i] == '+' || s[i] == '-'))
      ++i;
    const std::string tok(s.substr(start, i - start));
    char* end = nullptr;
    v->num = std::strtod(tok.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(v->num)) return fail("bad number");
    v->type = Value::Type::Number;
    return true;
  }
  bool value(Value* v, int depth) {
    if (depth > 64) return fail("nesting too deep");
    ws();
    if (i >= s.size()) return fail("unexpected end");
    const char c = s[i];
    if (c == '{') {
      ++i;
      v->type = Value::Type::Object;
      ws();
      if (i < s.size() && s[i] == '}') { ++i; return true; }
      while (true) {
        ws();
        if (i >= s.size() || s[i] != '"') return fail("expected key");
        std::string key;
        if (!string(&key)) return false;
        ws();
        if (i >= s.size() || s[i] != ':') return fail("expected ':'");
        ++i;
        Value child;
        if (!value(&child, depth + 1)) return false;
        v->obj.push_back(Member{std::move(key), std::move(child)});
        ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == '}') { ++i; return true; }
        return fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      ++i;
      v->type = Value::Type::Array;
      ws();
      if (i < s.size() && s[i] == ']') { ++i; return true; }
      while (true) {
        Value child;
        if (!value(&child, depth + 1)) return false;
        v->arr.push_back(std::move(child));
        ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        return fail("expected ',' or ']'");
      }
    }
    if (c == '"') {
      v->type = Value::Type::String;
      return string(&v->str);
    }
    if (lit("true")) { v->type = Value::Type::Bool; v->b = true; return true; }
    if (lit("false")) { v->type = Value::Type::Bool; v->b = false; return true; }
    if (lit("null")) { v->type = Value::Type::Null; return true; }
    return number(v);
  }
};

void dump_to(const Value& v, std::string& o) {
  switch (v.type) {
    case Value::Type::Null: o += "null"; return;
    case Value::Type::Bool: o += v.b ? "true" : "false"; return;
    case Value::Type::Number: {
      char buf[64];
      if (v.num == std::floor(v.num) && std::fabs(v.num) < 9.007199254740992e15)
        std::snprintf(buf, sizeof buf, "%.0f", v.num);
      else
        std::snprintf(buf, sizeof buf, "%.17g", v.num);
      o += buf;
      return;
    }
    case Value::Type::String: o += quote(v.str); return;
    case Value::Type::Array:
      o += '[';
      for (size_t k = 0; k < v.arr.size(); ++k) {
        if (k) o += ',';
        dump_to(v.arr[k], o);
      }
      o += ']';
      return;
    case Value::Type::Object:
      o += '{';
      for (size_t k = 0; k < v.obj.size(); ++k) {
        if (k) o += ',';
        o += quote(v.obj[k].first);
        o += ':';
        dump_to(v.obj[k].second, o);
      }
      o += '}';
      return;
  }
}

}  // namespace

bool parse(std::string_view text, Value* out, std::string* error) {
  Parser p;
  p.s = text;
  Value v;
  if (!p.value(&v, 0)) {
    if (error) *error = p.err;
    return false;
  }
  p.ws();
  if (p.i != text.size()) {
    p.fail("trailing characters");
    if (error) *error = p.err;
    return false;
  }
  *out = std::move(v);
  return true;
}

std::string quote(std::string_view s) {
  std::string o;
  o.reserve(s.size() + 2);
  o += '"';
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      case '\b': o += "\\b"; break;
      case '\f': o += "\\f"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", c);
          o += buf;
        } else {
          o += ch;
        }
    }
  }
  o += '"';
  return o;
}

std::string dump(const Value& v) {
  std::string o;
  dump_to(v, o);
  return o;
}

}  // namespace vc::json
