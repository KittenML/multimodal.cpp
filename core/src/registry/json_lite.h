// Minimal JSON reader/writer for the registry (lanes.json, pack.json, options_json). Not a general library:
// UTF-8 passthrough, \uXXXX escapes decoded to UTF-8, numbers as double, depth limit 64.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace vc::json {

class Value;

// One object member. Not std::pair<std::string, Value>: a pair needs Value complete, which it is not inside Value
// (clang with libstdc++ rejects it); std::vector of an incomplete type is fine (C++17).
struct Member;

class Value {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool b = false;
  double num = 0;
  std::string str;
  std::vector<Value> arr;
  std::vector<Member> obj;  // insertion order kept

  bool is_null() const { return type == Type::Null; }
  bool is_object() const { return type == Type::Object; }
  bool is_array() const { return type == Type::Array; }
  bool is_string() const { return type == Type::String; }
  bool is_number() const { return type == Type::Number; }
  bool is_bool() const { return type == Type::Bool; }
  const Value* get(std::string_view key) const;
  std::string string_or(std::string_view key, std::string fallback) const;
  double number_or(std::string_view key, double fallback) const;
  bool bool_or(std::string_view key, bool fallback) const;
};

struct Member {
  std::string first;  // key
  Value second;       // value
};

// Returns false and sets *error ("line L col C: what") on malformed input or trailing garbage.
bool parse(std::string_view text, Value* out, std::string* error);

// Serialises (compact). Strings are escaped; numbers that are integers print without a fraction.
std::string dump(const Value& v);
std::string quote(std::string_view s);

}  // namespace vc::json
