#include "vn_pack.h"
#include "../../turbo/gguf_table.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>

namespace vnh {
namespace {

struct Parser {
  const char* p;
  const char* e;
  std::string err;
  void ws() {
    while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
  }
  bool fail(const char* m) {
    if (err.empty()) err = m;
    return false;
  }
  static void put_utf8(std::string& s, uint32_t c) {
    if (c < 0x80) {
      s += static_cast<char>(c);
    } else if (c < 0x800) {
      s += static_cast<char>(0xC0 | (c >> 6));
      s += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      s += static_cast<char>(0xE0 | (c >> 12));
      s += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      s += static_cast<char>(0x80 | (c & 0x3F));
    } else {
      s += static_cast<char>(0xF0 | (c >> 18));
      s += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
      s += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      s += static_cast<char>(0x80 | (c & 0x3F));
    }
  }
  bool hex4(uint32_t* v) {
    if (e - p < 4) return fail("bad \\u escape");
    *v = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = *p++;
      *v <<= 4;
      if (c >= '0' && c <= '9') *v |= c - '0';
      else if (c >= 'a' && c <= 'f') *v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') *v |= c - 'A' + 10;
      else return fail("bad hex digit");
    }
    return true;
  }
  bool str(std::string* s) {
    if (p >= e || *p != '"') return fail("expected string");
    ++p;
    while (p < e && *p != '"') {
      if (*p == '\\') {
        ++p;
        if (p >= e) return fail("bad escape");
        const char c = *p++;
        switch (c) {
          case '"': *s += '"'; break;
          case '\\': *s += '\\'; break;
          case '/': *s += '/'; break;
          case 'b': *s += '\b'; break;
          case 'f': *s += '\f'; break;
          case 'n': *s += '\n'; break;
          case 'r': *s += '\r'; break;
          case 't': *s += '\t'; break;
          case 'u': {
            uint32_t v;
            if (!hex4(&v)) return false;
            if (v >= 0xD800 && v < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
              p += 2;
              uint32_t lo;
              if (!hex4(&lo)) return false;
              v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
            }
            put_utf8(*s, v);
            break;
          }
          default: return fail("bad escape");
        }
      } else {
        *s += *p++;
      }
    }
    if (p >= e) return fail("unterminated string");
    ++p;
    return true;
  }
  bool val(Json* j, int depth) {
    if (depth > 64) return fail("too deep");
    ws();
    if (p >= e) return fail("unexpected end");
    if (*p == '{') {
      j->type = Json::Obj;
      ++p;
      ws();
      if (p < e && *p == '}') { ++p; return true; }
      for (;;) {
        ws();
        std::string k;
        if (!str(&k)) return false;
        ws();
        if (p >= e || *p != ':') return fail("expected ':'");
        ++p;
        if (!val(&j->o[k], depth + 1)) return false;
        ws();
        if (p < e && *p == ',') { ++p; continue; }
        if (p < e && *p == '}') { ++p; return true; }
        return fail("expected ',' or '}'");
      }
    }
    if (*p == '[') {
      j->type = Json::Arr;
      ++p;
      ws();
      if (p < e && *p == ']') { ++p; return true; }
      for (;;) {
        j->a.emplace_back();
        if (!val(&j->a.back(), depth + 1)) return false;
        ws();
        if (p < e && *p == ',') { ++p; continue; }
        if (p < e && *p == ']') { ++p; return true; }
        return fail("expected ',' or ']'");
      }
    }
    if (*p == '"') { j->type = Json::Str; return str(&j->s); }
    if (e - p >= 4 && !std::strncmp(p, "true", 4)) { j->type = Json::Bool; j->b = true; p += 4; return true; }
    if (e - p >= 5 && !std::strncmp(p, "false", 5)) { j->type = Json::Bool; p += 5; return true; }
    if (e - p >= 4 && !std::strncmp(p, "null", 4)) { j->type = Json::Null; p += 4; return true; }
    char* end = nullptr;
    std::string tmp(p, std::min<size_t>(64, e - p));
    const double v = std::strtod(tmp.c_str(), &end);
    if (end == tmp.c_str()) return fail("bad value");
    j->type = Json::Num;
    j->n = v;
    p += end - tmp.c_str();
    return true;
  }
};

}  // namespace

bool json_parse(const std::string& text, Json* out, std::string* err) {
  Parser ps{text.data(), text.data() + text.size(), {}};
  *out = Json{};
  if (!ps.val(out, 0)) {
    if (err) *err = ps.err;
    return false;
  }
  return true;
}

Pack::~Pack() {
  if (map_) munmap(map_, map_bytes_);
}

std::unique_ptr<Pack> Pack::open(const std::string& path, std::string* err) {
  auto pk = std::unique_ptr<Pack>(new Pack());
  pk->path_ = path;
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    *err = "cannot open pack " + path;
    return nullptr;
  }
  struct stat st {};
  if (fstat(fd, &st) != 0 || st.st_size < 16) {
    ::close(fd);
    *err = "pack too small: " + path;
    return nullptr;
  }
  pk->map_bytes_ = static_cast<size_t>(st.st_size);
  pk->map_ = mmap(nullptr, pk->map_bytes_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (pk->map_ == MAP_FAILED) {
    pk->map_ = nullptr;
    *err = "mmap failed: " + path;
    return nullptr;
  }
  const uint8_t* base = static_cast<const uint8_t*>(pk->map_);
  if (turbo_gguf::is_gguf(base, pk->map_bytes_)) {  // the published pack (tools/vieneu_to_gguf.py)
    try {
      const turbo_gguf::Table t = turbo_gguf::table(base, pk->map_bytes_, pk->map_bytes_);
      for (const auto& [k, v] : t.kv)
        if (k.rfind("vieneu.meta.", 0) == 0) pk->meta_[k.substr(12)] = v;
      for (const auto& [name, s] : t.tensors) {
        if (s.type != 0 && s.type != 30 && s.type != 26) throw std::runtime_error("unsupported tensor type: " + name);
        pk->tensors_[name] = {s.type == 0 ? "F32" : s.type == 30 ? "BF16" : "I32", s.shape, base + s.offset,
                              (size_t)s.nbytes};
      }
    } catch (const std::exception& e) {
      *err = path + ": " + e.what();
      return nullptr;
    }
    if (const auto sha = pk->meta_.find("pack_sha256"); sha != pk->meta_.end()) pk->sha_ = sha->second;
    return pk;
  }
  uint64_t hlen = 0;
  std::memcpy(&hlen, base, 8);
  if (hlen > pk->map_bytes_ - 8) {
    *err = "bad safetensors header length";
    return nullptr;
  }
  Json h;
  std::string jerr;
  if (!json_parse(std::string(reinterpret_cast<const char*>(base + 8), hlen), &h, &jerr) || h.type != Json::Obj) {
    *err = "bad safetensors header: " + jerr;
    return nullptr;
  }
  const uint8_t* data = base + 8 + hlen;
  const size_t data_bytes = pk->map_bytes_ - 8 - hlen;
  for (auto& [k, v] : h.o) {
    if (k == "__metadata__") {
      for (auto& [mk, mv] : v.o)
        if (mv.type == Json::Str) pk->meta_[mk] = mv.s;
      continue;
    }
    const Json* off = v.get("data_offsets");
    const Json* shp = v.get("shape");
    if (!off || off->a.size() != 2 || !shp) {
      *err = "bad tensor entry " + k;
      return nullptr;
    }
    TensorView t;
    t.dtype = v.str("dtype");
    for (const Json& d : shp->a) t.shape.push_back(static_cast<int64_t>(d.n));
    const size_t a = static_cast<size_t>(off->a[0].n), b = static_cast<size_t>(off->a[1].n);
    if (b < a || b > data_bytes) {
      *err = "tensor out of range " + k;
      return nullptr;
    }
    t.data = data + a;
    t.bytes = b - a;
    pk->tensors_[k] = t;
  }
  auto it = pk->meta_.find("pack_sha256");
  if (it != pk->meta_.end()) pk->sha_ = it->second;
  return pk;
}

const TensorView* Pack::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

}  // namespace vnh
