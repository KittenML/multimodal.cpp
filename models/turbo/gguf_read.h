// Chatterbox Turbo GGUF (the GGML route's pack: audio.cpp tensor names, Q8_0/F16/F32/I32) for the hand-tuned CUDA and
// HIP routes. Parses a memory-mapped file; tensors keep pointers into the mapping. Throws std::runtime_error.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace turbo_gguf {

struct Tensor {
  std::vector<int64_t> shape;  // logical (torch) order
  uint32_t type = 0;           // ggml type: 0 F32, 1 F16, 8 Q8_0, 26 I32
  const uint8_t* data = nullptr;
  int64_t numel() const {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
  }
};

struct File {
  std::map<std::string, Tensor> tensors;     // by logical name (audiocpp.tensor_names)
  std::string perth_meta;                     // multimodal.perth JSON ("" without the Perth tensors)
  std::map<std::string, std::string> files;  // audiocpp.embedded_files by name
  bool has(const std::string& n) const { return tensors.count(n) != 0; }
  const Tensor& at(const std::string& n) const {
    auto it = tensors.find(n);
    if (it == tensors.end()) throw std::runtime_error("GGUF has no tensor " + n);
    return it->second;
  }
  const std::string& file(std::string_view suffix) const {
    for (const auto& kv : files)
      if (kv.first.size() >= suffix.size() && kv.first.compare(kv.first.size() - suffix.size(), suffix.size(), suffix) == 0)
        return kv.second;
    throw std::runtime_error("GGUF has no embedded file *" + std::string(suffix));
  }
};

inline bool is_gguf(const void* p, size_t n) { return n >= 4 && std::memcmp(p, "GGUF", 4) == 0; }

namespace detail {
struct Cursor {
  const uint8_t* p;
  const uint8_t* end;
  void need(size_t n) const {
    if ((size_t)(end - p) < n) throw std::runtime_error("truncated GGUF");
  }
  template <class T>
  T get() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
  }
  std::string_view str() {
    const uint64_t n = get<uint64_t>();
    need(n);
    std::string_view s(reinterpret_cast<const char*>(p), n);
    p += n;
    return s;
  }
};
inline size_t scalar_size(uint32_t type) {
  switch (type) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
  }
  throw std::runtime_error("unknown GGUF value type " + std::to_string(type));
}
inline size_t tensor_bytes(uint32_t type, int64_t n) {
  switch (type) {
    case 0: case 26: return (size_t)n * 4;
    case 1: return (size_t)n * 2;
    case 8: return (size_t)n / 32 * 34;
  }
  throw std::runtime_error("unsupported GGUF tensor type " + std::to_string(type));
}
struct Array {
  uint32_t type = 0;
  uint64_t n = 0;
  const uint8_t* data = nullptr;
  std::vector<std::string_view> strs;
};
}  // namespace detail

inline float f16_to_f32(uint16_t h) {
  const uint32_t sign = (uint32_t)(h >> 15) << 31, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
  float f;
  if (exp == 0) {
    f = std::ldexp((float)man, -24);
    return sign ? -f : f;
  }
  const uint32_t bits = sign | (exp == 31 ? 0x7f800000u | (man << 13) : ((exp + 112) << 23) | (man << 13));
  std::memcpy(&f, &bits, 4);
  return f;
}

// FP32 copy of an F32 / F16 / Q8_0 tensor.
inline std::vector<float> dequant(const Tensor& t) {
  const int64_t n = t.numel();
  std::vector<float> out((size_t)n);
  if (t.type == 0) {
    std::memcpy(out.data(), t.data, (size_t)n * 4);
  } else if (t.type == 1) {
    for (int64_t i = 0; i < n; ++i) {
      uint16_t h;
      std::memcpy(&h, t.data + 2 * i, 2);
      out[(size_t)i] = f16_to_f32(h);
    }
  } else if (t.type == 8) {  // blocks of {f16 d; int8 q[32]}
    if (n % 32) throw std::runtime_error("Q8_0 tensor size is not a multiple of 32");
    for (int64_t b = 0; b < n / 32; ++b) {
      const uint8_t* blk = t.data + 34 * b;
      uint16_t h;
      std::memcpy(&h, blk, 2);
      const float d = f16_to_f32(h);
      for (int i = 0; i < 32; ++i) out[(size_t)(32 * b + i)] = d * (float)(int8_t)blk[2 + i];
    }
  } else {
    throw std::runtime_error("unsupported GGUF tensor type " + std::to_string(t.type));
  }
  return out;
}

inline File parse(const uint8_t* base, size_t len) {
  if (!is_gguf(base, len)) throw std::runtime_error("not a GGUF file");
  detail::Cursor c{base + 4, base + len};
  const uint32_t version = c.get<uint32_t>();
  if (version != 2 && version != 3) throw std::runtime_error("unsupported GGUF version");
  const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
  uint64_t alignment = 32;
  std::map<std::string, detail::Array> arrays;
  File f;
  bool has_perth = false;  // multimodal.perth seen, even if empty
  for (uint64_t i = 0; i < n_kv; ++i) {
    const std::string key(c.str());
    const uint32_t type = c.get<uint32_t>();
    if (type == 8) {
      const auto v = c.str();
      // the legacy voicecpp.perth never overrides the new name
      if (key == "multimodal.perth" || (key == "voicecpp.perth" && !has_perth)) f.perth_meta.assign(v);
      has_perth |= key == "multimodal.perth";
    } else if (type == 9) {
      detail::Array a;
      a.type = c.get<uint32_t>();
      a.n = c.get<uint64_t>();
      if (a.type == 8) {
        a.strs.reserve(a.n);
        for (uint64_t k = 0; k < a.n; ++k) a.strs.push_back(c.str());
      } else {
        const size_t sz = detail::scalar_size(a.type);
        c.need(sz * a.n);
        a.data = c.p;
        c.p += sz * a.n;
      }
      if (key.rfind("audiocpp.", 0) == 0) arrays[key] = std::move(a);
    } else {
      const size_t sz = detail::scalar_size(type);
      c.need(sz);
      if (key == "general.alignment" && type == 4) {
        uint32_t a;
        std::memcpy(&a, c.p, 4);
        alignment = a ? a : 32;
      }
      c.p += sz;
    }
  }
  struct Info {
    std::string phys;
    std::vector<int64_t> ne;
    uint32_t type;
    uint64_t offset;
  };
  std::vector<Info> infos(n_tensors);
  for (auto& in : infos) {
    in.phys = std::string(c.str());
    const uint32_t nd = c.get<uint32_t>();
    if (nd > 8) throw std::runtime_error("bad GGUF tensor rank");
    for (uint32_t d = 0; d < nd; ++d) in.ne.push_back((int64_t)c.get<uint64_t>());
    in.type = c.get<uint32_t>();
    in.offset = c.get<uint64_t>();
  }
  const size_t data_begin = ((size_t)(c.p - base) + alignment - 1) / alignment * alignment;
  const auto names = arrays.find("audiocpp.tensor_names");
  const auto ranks = arrays.find("audiocpp.tensor_ranks");
  const auto shapes = arrays.find("audiocpp.tensor_shapes");
  if (names == arrays.end() || names->second.strs.size() != n_tensors)
    throw std::runtime_error("GGUF lacks audiocpp.tensor_names");
  const bool exact = ranks != arrays.end() && shapes != arrays.end() && ranks->second.type == 5 &&
                     shapes->second.type == 11 && ranks->second.n == n_tensors;
  size_t cursor = 0;
  for (uint64_t i = 0; i < n_tensors; ++i) {
    Tensor t;
    t.type = infos[i].type;
    if (exact) {
      int32_t r;
      std::memcpy(&r, ranks->second.data + 4 * i, 4);
      if (r < 0 || cursor + (size_t)r > shapes->second.n) throw std::runtime_error("bad GGUF exact shapes");
      for (int32_t d = 0; d < r; ++d) {
        int64_t v;
        std::memcpy(&v, shapes->second.data + 8 * (cursor + d), 8);
        t.shape.push_back(v);
      }
      cursor += (size_t)r;
    } else {
      for (auto it = infos[i].ne.rbegin(); it != infos[i].ne.rend(); ++it) t.shape.push_back(*it);
    }
    const size_t off = data_begin + infos[i].offset, bytes = detail::tensor_bytes(t.type, t.numel());
    if (off + bytes > len) throw std::runtime_error("GGUF tensor out of range: " + infos[i].phys);
    t.data = base + off;
    f.tensors[std::string(names->second.strs[i])] = std::move(t);
  }
  const auto fn = arrays.find("audiocpp.embedded_files.names");
  const auto fo = arrays.find("audiocpp.embedded_files.offsets");
  const auto fd = arrays.find("audiocpp.embedded_files.data");
  if (fn != arrays.end() && fo != arrays.end() && fd != arrays.end()) {
    if (fo->second.type != 10 || fo->second.n != fn->second.strs.size() + 1 || fd->second.type != 0)
      throw std::runtime_error("bad GGUF embedded files");
    for (size_t i = 0; i < fn->second.strs.size(); ++i) {
      uint64_t a, b;
      std::memcpy(&a, fo->second.data + 8 * i, 8);
      std::memcpy(&b, fo->second.data + 8 * (i + 1), 8);
      if (a > b || b > fd->second.n) throw std::runtime_error("bad GGUF embedded file range");
      f.files[std::string(fn->second.strs[i])] = std::string(reinterpret_cast<const char*>(fd->second.data + a), b - a);
    }
  }
  return f;
}

// --- values computed from the GGUF the same way for every hand-tuned route ---

// T3 conditioning prefix (T3CondEnc, Turbo): [spkr_enc(speaker_emb); speech_emb[prompt tokens]] -> [1 + P][D]
inline std::vector<float> t3_prefix(const File& g, int64_t* rows, int64_t* dim) {
  const Tensor &W = g.at("t3/cond.spkr_enc.weight"), &B = g.at("t3/cond.spkr_enc.bias"), &S = g.at("conds/t3.speaker_emb"),
               &T = g.at("conds/t3.speech_prompt_tokens"), &E = g.at("t3/speech_emb.weight");
  if (T.type != 26 || E.shape.size() != 2 || W.shape.size() != 2) throw std::runtime_error("unexpected T3 conditioning");
  const int64_t D = E.shape[1], P = 1 + T.numel(), I = W.shape[1];
  std::vector<float> out((size_t)(P * D));
  const auto w = dequant(W), b = dequant(B), s = dequant(S), e = dequant(E);
  for (int64_t o = 0; o < D; ++o) {
    double acc = b[(size_t)o];
    for (int64_t i = 0; i < I; ++i) acc += (double)w[(size_t)(o * I + i)] * s[(size_t)i];
    out[(size_t)o] = (float)acc;
  }
  const int32_t* tok = reinterpret_cast<const int32_t*>(T.data);
  for (int64_t r = 1; r < P; ++r) {
    if (tok[r - 1] < 0 || tok[r - 1] >= E.shape[0]) throw std::runtime_error("prompt speech token out of range");
    std::memcpy(&out[(size_t)(r * D)], &e[(size_t)tok[r - 1] * D], (size_t)D * 4);
  }
  *rows = P;
  *dim = D;
  return out;
}

// S3Gen speaker conditioning: spk_embed_affine_layer(normalize(embedding))
inline std::vector<float> spk_cond(const File& g) {
  const Tensor &W = g.at("s3gen/flow.spk_embed_affine_layer.weight"), &B = g.at("s3gen/flow.spk_embed_affine_layer.bias"),
               &X = g.at("conds/gen.embedding");
  const int64_t O = W.shape[0], I = W.shape[1];
  const auto w = dequant(W), b = dequant(B), x = dequant(X);
  double nrm = 0;
  for (float v : x) nrm += (double)v * v;
  nrm = std::max(std::sqrt(nrm), 1e-12);
  std::vector<float> out((size_t)O);
  for (int64_t o = 0; o < O; ++o) {
    double acc = b[(size_t)o];
    for (int64_t i = 0; i < I; ++i) acc += (double)w[(size_t)(o * I + i)] * (x[(size_t)i] / nrm);
    out[(size_t)o] = (float)acc;
  }
  return out;
}

// S3Gen trim_fade buffer: n_trim = 24000 // 50 zeros, then (cos(linspace(pi, 0, n_trim)) + 1) / 2
inline std::vector<float> trim_fade() {
  std::vector<float> f(960, 0.f);
  for (int i = 0; i < 480; ++i) f[480 + i] = (float)((std::cos(M_PI - M_PI * i / 479.0) + 1.0) / 2.0);
  return f;
}

}  // namespace turbo_gguf
