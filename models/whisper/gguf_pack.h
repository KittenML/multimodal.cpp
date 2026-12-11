// models/whisper/gguf_pack.h: dependency-free reader for the Whisper GGUF pack (models/whisper/ggml/tools/whisper_gguf.py),
// shared by the hand-written fast paths (vck-cuda, vck-hip, cpu-avx2) so every backend reads the same file.
// The file is memory-mapped read-only; tensor data pointers stay valid while the Pack lives.
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::whisper::gguf {

enum : uint32_t { kF32 = 0, kF16 = 1, kI8 = 24 };

struct Tensor {
  uint32_t type = 0;
  std::vector<int64_t> ne;  // ggml order: ne[0] is the contiguous dimension
  const uint8_t* data = nullptr;
  size_t nbytes = 0;
  int64_t elements() const {
    int64_t n = 1;
    for (auto d : ne) n *= d;
    return n;
  }
};

class Pack {
 public:
  explicit Pack(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    struct stat st {};
    if (::fstat(fd_, &st) != 0) throw std::runtime_error("cannot stat " + path);
    size_ = static_cast<size_t>(st.st_size);
    void* map = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (map == MAP_FAILED) throw std::runtime_error("cannot map " + path);
    base_ = static_cast<const uint8_t*>(map);
    parse();
  }
  ~Pack() {
    if (base_) ::munmap(const_cast<uint8_t*>(base_), size_);
    if (fd_ >= 0) ::close(fd_);
  }
  Pack(const Pack&) = delete;
  Pack& operator=(const Pack&) = delete;

  bool has(const std::string& name) const { return tensors_.count(name) != 0; }
  const Tensor& tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Whisper GGUF lacks tensor " + name);
    return it->second;
  }
  const std::vector<std::string>& order() const { return order_; }
  int64_t integer(const std::string& key) const {
    auto it = ints_.find(key);
    if (it == ints_.end()) throw std::runtime_error("Whisper GGUF lacks integer " + key);
    return it->second;
  }
  const std::string& string(const std::string& key) const {
    auto it = strings_.find(key);
    if (it == strings_.end()) throw std::runtime_error("Whisper GGUF lacks string " + key);
    return it->second;
  }
  bool has_string(const std::string& key) const { return strings_.count(key) != 0; }
  // Drop the resident pages of [data, data + nbytes) once its values have been copied out, so loading never holds the
  // whole file plus its converted copy (peak RSS). Only ranges inside this read-only file mapping are touched; the pages
  // are re-read from the file if used again.
  void release(const void* data, size_t nbytes) const {
    const auto at = reinterpret_cast<uintptr_t>(data), base = reinterpret_cast<uintptr_t>(base_);
    if (at < base || at + nbytes > base + size_) return;
    const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t first = (at + page - 1) & ~(page - 1), last = (at + nbytes) & ~(page - 1);
    if (last > first) ::madvise(reinterpret_cast<void*>(first), last - first, MADV_DONTNEED);
  }
  void release(const Tensor& t) const { release(t.data, t.nbytes); }

  // Element i of an F16 or F32 tensor as an IEEE half (bit pattern). F32 values must be exactly representable.
  static uint16_t half_at(const Tensor& t, int64_t i) {
    if (t.type == kF16) {
      uint16_t h;
      std::memcpy(&h, t.data + 2 * i, 2);
      return h;
    }
    float f;
    std::memcpy(&f, t.data + 4 * i, 4);
    const uint16_t h = to_half(f);
    if (from_half(h) != f && f == f) throw std::runtime_error("F32 value is not exactly representable in FP16");
    return h;
  }
  static float float_at(const Tensor& t, int64_t i) {
    if (t.type == kF32) {
      float f;
      std::memcpy(&f, t.data + 4 * i, 4);
      return f;
    }
    uint16_t h;
    std::memcpy(&h, t.data + 2 * i, 2);
    return from_half(h);
  }
  static float from_half(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
      if (mant == 0) {
        bits = sign;
      } else {  // subnormal: normalise
        int e = -1;
        uint32_t m = mant;
        do { ++e; m <<= 1; } while ((m & 0x400u) == 0);
        bits = sign | ((127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
      }
    } else if (exp == 31) {
      bits = sign | 0x7f800000u | (mant << 13);
    } else {
      bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  }
  static uint16_t to_half(float f) {  // round to nearest even
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x200u : 0));
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp <= 0) {
      if (exp < -10) return static_cast<uint16_t>(sign);
      mant |= 0x800000u;
      const uint32_t shift = static_cast<uint32_t>(14 - exp);
      uint32_t half = mant >> shift;
      const uint32_t rem = mant & ((1u << shift) - 1), mid = 1u << (shift - 1);
      if (rem > mid || (rem == mid && (half & 1))) ++half;
      return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1))) ++half;
    return static_cast<uint16_t>(sign | half);
  }

 private:
  template <class T> T read() {
    if (at_ + sizeof(T) > size_) throw std::runtime_error("truncated Whisper GGUF");
    T v;
    std::memcpy(&v, base_ + at_, sizeof(T));
    at_ += sizeof(T);
    return v;
  }
  std::string read_string() {
    const uint64_t n = read<uint64_t>();
    if (n > size_ - at_) throw std::runtime_error("truncated Whisper GGUF string");
    std::string s(reinterpret_cast<const char*>(base_ + at_), n);
    at_ += n;
    return s;
  }
  void skip_value(uint32_t type, const std::string& key) {
    static const size_t kSize[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) {
      strings_[key] = read_string();
    } else if (type == 9) {
      const uint32_t inner = read<uint32_t>();
      const uint64_t n = read<uint64_t>();
      for (uint64_t i = 0; i < n; ++i) skip_value(inner, std::string());
    } else if (type < 13) {
      if (at_ + kSize[type] > size_) throw std::runtime_error("truncated Whisper GGUF value");
      int64_t v = 0;
      switch (type) {
        case 4: v = read<uint32_t>(); break;
        case 5: v = read<int32_t>(); break;
        case 10: v = static_cast<int64_t>(read<uint64_t>()); break;
        case 11: v = read<int64_t>(); break;
        default: at_ += kSize[type]; return;
      }
      if (!key.empty()) ints_[key] = v;
    } else {
      throw std::runtime_error("unknown GGUF value type in " + key);
    }
  }
  void parse() {
    if (size_ < 24 || std::memcmp(base_, "GGUF", 4) != 0) throw std::runtime_error("not a GGUF file");
    at_ = 4;
    const uint32_t version = read<uint32_t>();
    if (version < 2) throw std::runtime_error("unsupported GGUF version");
    const uint64_t n_tensors = read<uint64_t>(), n_kv = read<uint64_t>();
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string key = read_string();
      skip_value(read<uint32_t>(), key);
    }
    struct Info { std::string name; Tensor t; uint64_t offset; };
    std::vector<Info> infos(n_tensors);
    for (auto& info : infos) {
      info.name = read_string();
      const uint32_t dims = read<uint32_t>();
      if (dims > 4) throw std::runtime_error("bad GGUF tensor rank");
      for (uint32_t d = 0; d < dims; ++d) info.t.ne.push_back(static_cast<int64_t>(read<uint64_t>()));
      info.t.type = read<uint32_t>();
      info.offset = read<uint64_t>();
    }
    const auto align = ints_.count("general.alignment") ? static_cast<size_t>(ints_["general.alignment"]) : 32;
    const size_t data = (at_ + align - 1) / align * align;
    for (auto& info : infos) {
      const size_t width = info.t.type == kF32 ? 4 : info.t.type == kF16 ? 2 : info.t.type == kI8 ? 1 : 0;
      if (!width) throw std::runtime_error("unsupported GGUF tensor type for " + info.name);
      info.t.nbytes = static_cast<size_t>(info.t.elements()) * width;
      if (data + info.offset + info.t.nbytes > size_) throw std::runtime_error("GGUF tensor out of range: " + info.name);
      info.t.data = base_ + data + info.offset;
      order_.push_back(info.name);
      tensors_.emplace(info.name, std::move(info.t));
    }
  }

  int fd_ = -1;
  const uint8_t* base_ = nullptr;
  size_t size_ = 0;
  size_t at_ = 0;
  std::map<std::string, Tensor> tensors_;
  std::vector<std::string> order_;
  std::map<std::string, int64_t> ints_;
  std::map<std::string, std::string> strings_;
};

// The legacy whisper.cpp model stream (byte-identical to the source ggml .bin; see whisper_gguf.py verify).
inline std::vector<uint8_t> legacy_stream(const Pack& pack) {
  std::vector<uint8_t> out;
  auto i32 = [&](int64_t v) {
    const int32_t x = static_cast<int32_t>(v);
    const auto* p = reinterpret_cast<const uint8_t*>(&x);
    out.insert(out.end(), p, p + 4);
  };
  auto bytes = [&](const uint8_t* p, size_t n) { out.insert(out.end(), p, p + n); };
  i32(0x67676d6c);
  for (const char* key : {"n_vocab", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer", "n_text_ctx",
                          "n_text_state", "n_text_head", "n_text_layer", "n_mels", "ftype"})
    i32(pack.integer(std::string("whisper.") + key));
  const Tensor& mel = pack.tensor("whisper.mel_filters");
  i32(mel.ne.at(1));
  i32(mel.ne.at(0));
  bytes(mel.data, mel.nbytes);
  const Tensor& vocab = pack.tensor("whisper.vocab");
  bytes(vocab.data, vocab.nbytes);
  for (const auto& name : pack.order()) {
    if (name.rfind("whisper.", 0) == 0) continue;
    const Tensor& t = pack.tensor(name);
    i32(static_cast<int64_t>(t.ne.size()));
    i32(static_cast<int64_t>(name.size()));
    i32(t.type);
    for (auto d : t.ne) i32(d);
    bytes(reinterpret_cast<const uint8_t*>(name.data()), name.size());
    bytes(t.data, t.nbytes);
  }
  return out;
}

// Resolve a pack argument (the .gguf file, or a directory holding the default file name) to a GGUF path, or "".
inline std::string find_pack(const std::string& path) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return {};
  if (S_ISREG(st.st_mode)) return path.size() > 5 && path.compare(path.size() - 5, 5, ".gguf") == 0 ? path : std::string();
  const std::string candidate = path + "/whisper-large-v3-turbo-f16.gguf";
  return ::stat(candidate.c_str(), &st) == 0 && S_ISREG(st.st_mode) ? candidate : std::string();
}

}  // namespace vc::whisper::gguf
