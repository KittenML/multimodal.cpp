// Multimodal.cpp shim for audio.cpp's io/json.h: the subset g2p_multilingual.cpp uses, parsed with the
// repository's json_lite (core/src/registry/json_lite.h) instead of cJSON.
#pragma once
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../../../../../../../../core/src/registry/json_lite.h"

namespace engine::io::json {

class Value {
 public:
  using Array = std::vector<Value>;
  using Object = std::unordered_map<std::string, Value>;

  Value() = default;
  explicit Value(const vc::json::Value& v) : type_(v.type), num_(v.num), str_(v.str) {
    if (v.is_array()) {
      arr_.reserve(v.arr.size());
      for (const auto& e : v.arr) arr_.emplace_back(e);
    } else if (v.is_object()) {
      obj_.reserve(v.obj.size());
      for (const auto& m : v.obj) obj_.emplace(m.first, Value(m.second));
    }
  }
  bool is_number() const { return type_ == vc::json::Value::Type::Number; }
  double as_number() const { need(vc::json::Value::Type::Number, "number"); return num_; }
  int64_t as_i64() const {
    need(vc::json::Value::Type::Number, "number");
    if (std::floor(num_) != num_) throw std::runtime_error("JSON number is not an integer");
    return static_cast<int64_t>(num_);
  }
  const std::string& as_string() const { need(vc::json::Value::Type::String, "string"); return str_; }
  const Array& as_array() const { need(vc::json::Value::Type::Array, "array"); return arr_; }
  const Object& as_object() const { need(vc::json::Value::Type::Object, "object"); return obj_; }
  const Value* find(const std::string& key) const noexcept {
    if (type_ != vc::json::Value::Type::Object) return nullptr;
    auto it = obj_.find(key);
    return it == obj_.end() ? nullptr : &it->second;
  }
  const Value& require(const std::string& key) const {
    const Value* v = find(key);
    if (!v) throw std::runtime_error("missing JSON key: " + key);
    return *v;
  }

 private:
  void need(vc::json::Value::Type t, const char* what) const {
    if (type_ != t) throw std::runtime_error(std::string("JSON value is not a ") + what);
  }
  vc::json::Value::Type type_ = vc::json::Value::Type::Null;
  double num_ = 0;
  std::string str_;
  Array arr_;
  Object obj_;
};

inline Value parse_file(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path.string());
  std::stringstream ss;
  ss << f.rdbuf();
  vc::json::Value v;
  std::string error;
  if (!vc::json::parse(ss.str(), &v, &error)) throw std::runtime_error(path.string() + ": " + error);
  return Value(v);
}

}  // namespace engine::io::json
