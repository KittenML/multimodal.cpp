#include "pack.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace vc::turbo_cpu {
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
  bool str(std::string* out) {
    if (p >= e || *p != '"') return fail("expected string");
    ++p;
    out->clear();
    while (p < e && *p != '"') {
      char c = *p++;
      if (c != '\\') { out->push_back(c); continue; }
      if (p >= e) return fail("bad escape");
      c = *p++;
      switch (c) {
        case '"': out->push_back('"'); break;
        case '\\': out->push_back('\\'); break;
        case '/': out->push_back('/'); break;
        case 'b': out->push_back('\b'); break;
        case 'f': out->push_back('\f'); break;
        case 'n': out->push_back('\n'); break;
        case 'r': out->push_back('\r'); break;
        case 't': out->push_back('\t'); break;
        case 'u': {
          if (e - p < 4) return fail("bad \\u");
          unsigned cp = static_cast<unsigned>(std::strtoul(std::string(p, 4).c_str(), nullptr, 16));
          p += 4;
          if (cp >= 0xD800 && cp < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
            unsigned lo = static_cast<unsigned>(std::strtoul(std::string(p + 2, 4).c_str(), nullptr, 16));
            if (lo >= 0xDC00 && lo < 0xE000) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); p += 6; }
          }
          if (cp < 0x80) out->push_back(static_cast<char>(cp));
          else if (cp < 0x800) { out->push_back(static_cast<char>(0xC0 | (cp >> 6))); out->push_back(static_cast<char>(0x80 | (cp & 63))); }
          else if (cp < 0x10000) {
            out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
            out->push_back(static_cast<char>(0x80 | (cp & 63)));
          } else {
            out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 63)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
            out->push_back(static_cast<char>(0x80 | (cp & 63)));
          }
          break;
        }
        default: return fail("bad escape");
      }
    }
    if (p >= e) return fail("unterminated string");
    ++p;
    return true;
  }
  bool val(Json* v) {
    ws();
    if (p >= e) return fail("unexpected end");
    if (*p == '{') {
      ++p;
      v->kind = Json::Obj;
      ws();
      if (p < e && *p == '}') { ++p; return true; }
      for (;;) {
        ws();
        std::string k;
        if (!str(&k)) return false;
        ws();
        if (p >= e || *p != ':') return fail("expected :");
        ++p;
        Json x;
        if (!val(&x)) return false;
        v->o.emplace(std::move(k), std::move(x));
        ws();
        if (p < e && *p == ',') { ++p; continue; }
        if (p < e && *p == '}') { ++p; return true; }
        return fail("expected , or }");
      }
    }
    if (*p == '[') {
      ++p;
      v->kind = Json::Arr;
      ws();
      if (p < e && *p == ']') { ++p; return true; }
      for (;;) {
        Json x;
        if (!val(&x)) return false;
        v->a.push_back(std::move(x));
        ws();
        if (p < e && *p == ',') { ++p; continue; }
        if (p < e && *p == ']') { ++p; return true; }
        return fail("expected , or ]");
      }
    }
    if (*p == '"') { v->kind = Json::Str; return str(&v->s); }
    if (e - p >= 4 && !std::strncmp(p, "true", 4)) { v->kind = Json::Bool; v->b = true; p += 4; return true; }
    if (e - p >= 5 && !std::strncmp(p, "false", 5)) { v->kind = Json::Bool; p += 5; return true; }
    if (e - p >= 4 && !std::strncmp(p, "null", 4)) { v->kind = Json::Null; p += 4; return true; }
    if (e - p >= 3 && !std::strncmp(p, "NaN", 3)) { v->kind = Json::Num; v->n = 0.0 / 0.0; p += 3; return true; }
    char* end = nullptr;
    std::string tmp(p, std::min<size_t>(64, e - p));
    v->n = std::strtod(tmp.c_str(), &end);
    if (end == tmp.c_str()) return fail("bad value");
    v->kind = Json::Num;
    p += end - tmp.c_str();
    return true;
  }
};

}  // namespace

bool Json::parse(const char* p, size_t len, Json* out, std::string* err) {
  Parser ps{p, p + len, {}};
  if (!ps.val(out)) {
    if (err) *err = ps.err;
    return false;
  }
  return true;
}

Pack::~Pack() {
  if (base_) munmap(base_, size_);
  if (fd_ >= 0) close(fd_);
}

std::unique_ptr<Pack> Pack::open(const std::string& path, std::string* err) {
  std::unique_ptr<Pack> pk(new Pack());
  pk->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (pk->fd_ < 0) { *err = "cannot open pack " + path; return nullptr; }
  struct stat st{};
  if (fstat(pk->fd_, &st) != 0 || st.st_size < 16) { *err = "bad pack size"; return nullptr; }
  pk->size_ = static_cast<size_t>(st.st_size);
  pk->base_ = mmap(nullptr, pk->size_, PROT_READ, MAP_PRIVATE, pk->fd_, 0);
  if (pk->base_ == MAP_FAILED) { pk->base_ = nullptr; *err = "mmap failed"; return nullptr; }
  const auto* b = static_cast<const uint8_t*>(pk->base_);
  if (std::memcmp(b, "GGUF", 4) == 0) {  // the GGML route's Chatterbox Turbo GGUF (pack_gguf.cc)
    if (!pk->load_gguf(err)) return nullptr;
    madvise(pk->base_, pk->size_, MADV_DONTNEED);  // every tensor was copied out; drop the file pages
    std::ifstream sf(path + ".sha256");
    if (sf) sf >> pk->sha256_;
    return pk;
  }
  uint64_t hl = 0;
  std::memcpy(&hl, b, 8);
  if (hl == 0 || 8 + hl > pk->size_) { *err = "bad header length"; return nullptr; }
  Json h;
  std::string perr;
  if (!Json::parse(reinterpret_cast<const char*>(b + 8), hl, &h, &perr) || h.kind != Json::Obj) {
    *err = "bad pack header: " + perr;
    return nullptr;
  }
  const uint8_t* data = b + 8 + hl;
  const size_t dsize = pk->size_ - 8 - hl;
  for (auto& [name, v] : h.o) {
    if (name == "__metadata__") {
      for (auto& [k, mv] : v.o) {
        Json parsed;
        if (mv.kind == Json::Str && Json::parse(mv.s.data(), mv.s.size(), &parsed, nullptr)) pk->meta_[k] = parsed;
        else pk->meta_[k] = mv;
      }
      continue;
    }
    Tensor t;
    const Json* dt = v.get("dtype");
    const Json* sh = v.get("shape");
    const Json* off = v.get("data_offsets");
    if (!dt || !sh || !off || off->a.size() != 2) { *err = "bad tensor entry " + name; return nullptr; }
    t.dtype = dt->s;
    for (auto& d : sh->a) t.shape.push_back(static_cast<int64_t>(d.n));
    const size_t o0 = static_cast<size_t>(off->a[0].n), o1 = static_cast<size_t>(off->a[1].n);
    if (o1 < o0 || o1 > dsize) { *err = "tensor out of range " + name; return nullptr; }
    t.data = data + o0;
    t.bytes = o1 - o0;
    const size_t esz = t.dtype == "U8" ? 1 : 4;
    if (static_cast<size_t>(t.numel()) * esz != t.bytes) { *err = "tensor size mismatch " + name; return nullptr; }
    pk->t_.emplace(name, std::move(t));
  }
  std::ifstream sf(path + ".sha256");
  if (sf) sf >> pk->sha256_;
  return pk;
}

const Tensor* Pack::find(const std::string& name) const {
  auto it = t_.find(name);
  return it == t_.end() ? nullptr : &it->second;
}

const Tensor& Pack::need(const std::string& name, const char* dtype, int64_t n) const {
  const Tensor* t = find(name);
  if (!t) throw std::runtime_error("pack: missing tensor " + name);
  if (t->dtype != dtype) throw std::runtime_error("pack: dtype of " + name + " is " + t->dtype);
  if (n >= 0 && t->numel() != n)
    throw std::runtime_error("pack: " + name + " has " + std::to_string(t->numel()) + " elements, expected " +
                             std::to_string(n));
  return *t;
}

const Json& Pack::meta(const std::string& key) const {
  static const Json kNull;
  auto it = meta_.find(key);
  return it == meta_.end() ? kNull : it->second;
}

void Pack::release(const Tensor& t) const {
  if (gguf_ && owned_.erase(t.data)) return;  // a rebuilt copy: free it; a GGUF reference: drop its file pages below
  static const uintptr_t pg = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
  uintptr_t a = (reinterpret_cast<uintptr_t>(t.data) + pg - 1) & ~(pg - 1);
  uintptr_t z = (reinterpret_cast<uintptr_t>(t.data) + t.bytes) & ~(pg - 1);
  if (z > a) madvise(reinterpret_cast<void*>(a), z - a, MADV_DONTNEED);
}

}  // namespace vc::turbo_cpu
