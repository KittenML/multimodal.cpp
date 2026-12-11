#include "gguf_pack.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <filesystem>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace mm_kokoro {

namespace {

struct Cursor {
  const uint8_t* p;
  size_t n, o = 0;
  void need(size_t k) const {
    if (k > n || o > n - k) throw std::runtime_error("truncated GGUF");
  }
  template <class T>
  T get() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p + o, sizeof(T));
    o += sizeof(T);
    return v;
  }
  std::string str() {
    const uint64_t len = get<uint64_t>();
    need(len);
    std::string s(reinterpret_cast<const char*>(p + o), len);
    o += len;
    return s;
  }
  void skip_value(uint32_t type) {
    static const size_t sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type > 12) throw std::runtime_error("bad GGUF value type");
    if (type == 8) {
      str();
    } else if (type == 9) {
      const uint32_t et = get<uint32_t>();
      const uint64_t count = get<uint64_t>();
      if (et == 8 || et == 9) {
        for (uint64_t i = 0; i < count; ++i) skip_value(et);
      } else {
        if (et > 12) throw std::runtime_error("bad GGUF array type");
        if (count > (n - o) / sizes[et]) throw std::runtime_error("truncated GGUF");
        o += size_t(count) * sizes[et];
      }
    } else {
      need(sizes[type]);
      o += sizes[type];
    }
  }
};

float half_to_float(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
  uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {  // subnormal: normalise
      int e = -1;
      uint32_t m = man;
      do { ++e; m <<= 1; } while (!(m & 0x400));
      bits = sign | uint32_t(127 - 15 - e) << 23 | (m & 0x3ff) << 13;
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | man << 13;
  } else {
    bits = sign | (exp + 112) << 23 | man << 13;
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

float load_half(const uint8_t* p) {
  uint16_t h;
  std::memcpy(&h, p, sizeof h);
  return half_to_float(h);
}

// GGUF block sizes and scalar decode per GGML's Q8_0 and Q4_K formats.
size_t tensor_bytes(uint32_t type, size_t count) {
  size_t stride, bytes;
  switch (type) {
    case 0: stride = 1; bytes = 4; break;
    case 1:
    case 30: stride = 1; bytes = 2; break;
    case 8: stride = 32; bytes = 34; break;
    case 12: stride = 256; bytes = 144; break;
    default: throw std::runtime_error("unsupported GGML tensor type " + std::to_string(type));
  }
  if (count % stride != 0 || count / stride > std::numeric_limits<size_t>::max() / bytes)
    throw std::runtime_error("invalid GGML tensor size");
  return count / stride * bytes;
}

void decode_q4_k(const uint8_t* block, float* dst) {
  const float scale = load_half(block), minimum = load_half(block + 2);
  const uint8_t* params = block + 4;
  const uint8_t* quants = params + 12;
  for (int group = 0; group < 8; ++group) {
    unsigned s, m;
    if (group < 4) {
      s = params[group] & 63;
      m = params[group + 4] & 63;
    } else {
      const unsigned packed = params[group + 4];
      s = (packed & 15) | ((params[group - 4] >> 6) << 4);
      m = (packed >> 4) | ((params[group] >> 6) << 4);
    }
    const float d = scale * s, offset = minimum * m;
    for (int i = 0; i < 32; ++i) {
      const uint8_t packed = quants[group / 2 * 32 + i];
      dst[group * 32 + i] = d * ((packed >> ((group % 2) * 4)) & 15) - offset;
    }
  }
}

}  // namespace

std::unique_ptr<Gguf> Gguf::open(const std::string& path, std::string* error) {
  std::unique_ptr<Gguf> g(new Gguf());
#if defined(_WIN32)
  const auto filename = std::filesystem::u8path(path);
  HANDLE file = CreateFileW(filename.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) {
    *error = "cannot open " + path;
    return nullptr;
  }
  LARGE_INTEGER size;
  if (!GetFileSizeEx(file, &size) || size.QuadPart < 32 ||
      uint64_t(size.QuadPart) > std::numeric_limits<size_t>::max()) {
    CloseHandle(file);
    *error = "not a GGUF file: " + path;
    return nullptr;
  }
  HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  CloseHandle(file);
  if (map) {
    g->base_ = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
    CloseHandle(map);
  }
  if (!g->base_) {
    *error = "cannot map " + path;
    return nullptr;
  }
  g->size_ = static_cast<size_t>(size.QuadPart);
#else
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    *error = "cannot open " + path;
    return nullptr;
  }
  struct stat st {};
  if (fstat(fd, &st) != 0 || st.st_size < 32) {
    ::close(fd);
    *error = "not a GGUF file: " + path;
    return nullptr;
  }
  void* m = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (m == MAP_FAILED) {
    *error = "cannot map " + path;
    return nullptr;
  }
  g->base_ = static_cast<const uint8_t*>(m);
  g->size_ = size_t(st.st_size);
#endif
  try {
    Cursor c{g->base_, g->size_};
    if (std::memcmp(g->base_, "GGUF", 4) != 0) throw std::runtime_error("not a GGUF file");
    c.o = 4;
    if (c.get<uint32_t>() != 3) throw std::runtime_error("unsupported GGUF version");
    const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    uint64_t alignment = 32;
    std::vector<std::string> names;
    std::map<std::string, std::vector<int64_t>> shapes;
    std::vector<uint64_t> offsets;
    for (uint64_t i = 0; i < n_kv; ++i) {
      const std::string key = c.str();
      const uint32_t type = c.get<uint32_t>();
      auto strings = [&](std::vector<std::string>* out) {
        if (type != 9 || c.get<uint32_t>() != 8) throw std::runtime_error(key + " is not a string array");
        const uint64_t count = c.get<uint64_t>();
        for (uint64_t k = 0; k < count; ++k) out->push_back(c.str());
      };
      if (key == "general.alignment" && type == 4) {
        alignment = c.get<uint32_t>();
      } else if (key == "kokoro.tensor_names") {
        strings(&names);
      } else if (key == "audiocpp.embedded_files.names") {
        strings(&g->file_names_);
      } else if (key == "audiocpp.embedded_files.offsets" || key.rfind("kokoro.tensor_shape.", 0) == 0) {
        if (type != 9) throw std::runtime_error(key + " is not an array");
        const uint32_t et = c.get<uint32_t>();
        if (et != 10 && et != 11) throw std::runtime_error(key + " is not a 64-bit integer array");
        const uint64_t count = c.get<uint64_t>();
        c.need(size_t(count) * 8);
        std::vector<uint64_t> v(count);
        std::memcpy(v.data(), c.p + c.o, size_t(count) * 8);
        c.o += size_t(count) * 8;
        if (key[0] == 'a') {
          offsets = std::move(v);
        } else {
          shapes[key.substr(std::strlen("kokoro.tensor_shape."))] = std::vector<int64_t>(v.begin(), v.end());
        }
      } else if (key == "audiocpp.embedded_files.data") {
        if (type != 9 || c.get<uint32_t>() != 0) throw std::runtime_error(key + " is not a byte array");
        g->files_bytes_ = c.get<uint64_t>();
        c.need(size_t(g->files_bytes_));
        g->files_data_ = c.o;
        c.o += size_t(g->files_bytes_);
      } else {
        c.skip_value(type);
      }
    }
    if (names.empty()) throw std::runtime_error("not a Kokoro GGUF (no kokoro.tensor_names)");
    if (offsets.size() != g->file_names_.size() + 1 || (!offsets.empty() && offsets.back() > g->files_bytes_))
      throw std::runtime_error("bad embedded file table");
    g->file_offsets_ = std::move(offsets);
    std::unordered_map<std::string, Info> by_gguf;
    for (uint64_t i = 0; i < n_tensors; ++i) {
      const std::string name = c.str();
      const uint32_t nd = c.get<uint32_t>();
      if (nd > 4) throw std::runtime_error("bad tensor rank for " + name);
      Info info;
      std::vector<int64_t> ne(nd);
      for (auto& d : ne) d = int64_t(c.get<uint64_t>());
      info.type = c.get<uint32_t>();
      info.offset = c.get<uint64_t>();
      info.shape.assign(ne.rbegin(), ne.rend());  // GGUF stores ne0 (innermost) first
      by_gguf[name] = std::move(info);
    }
    const uint64_t data = (c.o + alignment - 1) / alignment * alignment;
    for (size_t i = 0; i < names.size(); ++i) {
      auto it = by_gguf.find("kokoro." + std::to_string(i));
      if (it == by_gguf.end()) throw std::runtime_error("missing tensor kokoro." + std::to_string(i));
      Info info = it->second;
      if (auto s = shapes.find(names[i]); s != shapes.end()) info.shape = s->second;
      size_t count = 1;
      for (int64_t d : info.shape) {
        if (d <= 0 || uint64_t(d) > std::numeric_limits<size_t>::max() / count)
          throw std::runtime_error("invalid tensor shape for " + names[i]);
        count *= size_t(d);
      }
      info.offset += data;
      const size_t bytes = tensor_bytes(info.type, count);
      if (info.offset > g->size_ || bytes > g->size_ - info.offset) throw std::runtime_error(names[i] + " lies outside the file");
      g->tensors_.emplace_back(names[i], std::move(info));
    }
    std::sort(g->tensors_.begin(), g->tensors_.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  } catch (const std::exception& e) {
    *error = path + ": " + e.what();
    return nullptr;
  }
  return g;
}

Gguf::~Gguf() {
#if defined(_WIN32)
  if (base_) UnmapViewOfFile(base_);
#else
  if (base_) munmap(const_cast<uint8_t*>(base_), size_);
#endif
}

bool Gguf::file(std::string_view name, std::string_view* out) const {
  for (size_t i = 0; i < file_names_.size(); ++i) {
    if (file_names_[i] != name) continue;
    *out = std::string_view(reinterpret_cast<const char*>(base_ + files_data_ + file_offsets_[i]),
                            size_t(file_offsets_[i + 1] - file_offsets_[i]));
    return true;
  }
  return false;
}

bool Gguf::has(const std::string& name) const {
  auto it = std::lower_bound(tensors_.begin(), tensors_.end(), name, [](const auto& a, const std::string& b) { return a.first < b; });
  return it != tensors_.end() && it->first == name;
}

bool Gguf::tensor(const std::string& name, std::vector<int64_t>* shape, std::vector<float>* data) const {
  auto it = std::lower_bound(tensors_.begin(), tensors_.end(), name, [](const auto& a, const std::string& b) { return a.first < b; });
  if (it == tensors_.end() || it->first != name) return false;
  const Info& info = it->second;
  size_t count = 1;
  for (int64_t d : info.shape) count *= size_t(d);
  *shape = info.shape;
  data->resize(count);
  const uint8_t* src = base_ + info.offset;
  if (info.type == 0) {
    std::memcpy(data->data(), src, count * 4);
  } else if (info.type == 8) {
    auto* dst = data->data();
    for (size_t i = 0; i < count; i += 32, src += 34) {
      const float d = load_half(src);
      for (size_t j = 0; j < 32; ++j) dst[i + j] = d * static_cast<int8_t>(src[2 + j]);
    }
  } else if (info.type == 12) {
    for (size_t i = 0; i < count; i += 256, src += 144) decode_q4_k(src, data->data() + i);
  } else {
    for (size_t i = 0; i < count; ++i) {
      uint16_t h;
      std::memcpy(&h, src + 2 * i, 2);
      if (info.type == 30) {
        const uint32_t bits = uint32_t(h) << 16;
        std::memcpy(&(*data)[i], &bits, 4);
      } else {
        (*data)[i] = half_to_float(h);
      }
    }
  }
  return true;
}

void Gguf::release_pages() const {
#if defined(MADV_DONTNEED)
  madvise(const_cast<uint8_t*>(base_), size_, MADV_DONTNEED);
#endif
}

// ---- derived tensors ------------------------------------------------------------------------------------------

namespace {

struct T {
  std::vector<int64_t> shape;
  std::vector<float> v;
  int64_t rows() const { return shape.empty() ? 1 : shape[0]; }
};

T get(const Gguf& g, const std::string& name) {
  T t;
  if (!g.tensor(name, &t.shape, &t.v)) throw std::runtime_error("Kokoro GGUF is missing tensor " + name);
  return t;
}

// torch._weight_norm(v, g, dim=0): w = v * (g / ||v||), norm over every dim but 0. The norm is accumulated in double
// and rounded once (torch accumulates in float; the folded weights can differ from the torch fold by one ulp).
T weight(const Gguf& g, const std::string& prefix) {
  if (!g.has(prefix + ".weight_g")) return get(g, prefix + ".weight");
  T v = get(g, prefix + ".weight_v");
  const T gg = get(g, prefix + ".weight_g");
  const int64_t rows = v.rows();
  if (int64_t(gg.v.size()) != rows) throw std::runtime_error("weight_norm g/v mismatch for " + prefix);
  const size_t per = v.v.size() / size_t(rows);
  for (int64_t r = 0; r < rows; ++r) {
    float* row = v.v.data() + size_t(r) * per;
    double s = 0;
    for (size_t k = 0; k < per; ++k) s += double(row[k]) * double(row[k]);
    const float norm = float(std::sqrt(s));
    const float scale = gg.v[size_t(r)] / norm;
    for (size_t k = 0; k < per; ++k) row[k] = row[k] * scale;
  }
  return v;
}

T cat0(std::vector<T> parts) {
  T out = parts.at(0);
  for (size_t i = 1; i < parts.size(); ++i) {
    out.shape[0] += parts[i].shape[0];
    out.v.insert(out.v.end(), parts[i].v.begin(), parts[i].v.end());
  }
  return out;
}

T flat(T t) {
  t.shape = {int64_t(t.v.size())};
  return t;
}

T row0(T t) {
  const size_t cols = t.v.size() / size_t(t.rows());
  t.v.resize(cols);
  t.shape = {int64_t(cols)};
  return t;
}

// torch.stft basis (periodic Hann, float64 then rounded), as kokoro_convert.py writes it.
T stft(bool imag) {
  constexpr int nfft = 20, bins = nfft / 2 + 1;
  constexpr double pi = 3.14159265358979323846;
  T t;
  t.shape = {bins, nfft};
  for (int k = 0; k < bins; ++k)
    for (int n = 0; n < nfft; ++n) {
      const double win = 0.5 * (1.0 - std::cos(2.0 * pi * double(n) / nfft));
      const double ang = 2.0 * pi * double(k * n) / nfft;
      t.v.push_back(float(imag ? -std::sin(ang) * win : std::cos(ang) * win));
    }
  return t;
}

using Recipe = std::function<T(const Gguf&)>;

// Mirrors kokoro_convert.py extract(): W1X1 name -> how to build it from publisher tensors.
const std::unordered_map<std::string, Recipe>& cpu_recipes() {
  static const std::unordered_map<std::string, Recipe> table = [] {
    std::unordered_map<std::string, Recipe> r;
    auto copy = [&](const std::string& name, const std::string& src) { r[name] = [src](const Gguf& g) { return get(g, src); }; };
    // conv(): weight (folded when weight_norm'd) + bias when present. Presence is resolved at build time below.
    std::vector<std::pair<std::string, std::string>> convs;
    auto conv = [&](const std::string& node, const std::string& p) { convs.push_back({node, p}); };
    auto adain = [&](const std::string& node, const std::string& p) {
      copy(node + ".fc.weight", p + ".fc.weight");
      copy(node + ".fc.bias", p + ".fc.bias");
    };
    auto lstm = [&](const std::string& node, const std::string& p) {
      for (const char* k : {"weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0", "weight_ih_l0_reverse",
                            "weight_hh_l0_reverse", "bias_ih_l0_reverse", "bias_hh_l0_reverse"})
        copy(node + "." + k, p + "." + k);
    };
    // resblk1d: pool exists only for upsampling blocks, conv1x1 only when dim_in != dim_out (checked at build time).
    std::vector<std::pair<std::string, std::string>> blocks;
    auto resblk1d = [&](const std::string& pfx, const std::string& p) {
      adain(pfx + "_n1", p + ".norm1");
      blocks.push_back({pfx, p});
      conv(pfx + "_c1", p + ".conv1");
      adain(pfx + "_n2", p + ".norm2");
      conv(pfx + "_c2", p + ".conv2");
    };
    auto resblk_gen = [&](const std::string& pfx, const std::string& p) {
      for (int di = 0; di < 3; ++di) {
        const std::string ip = pfx + "_d" + std::to_string(di), d = std::to_string(di);
        adain(ip + "_n1", p + ".adain1." + d);
        r[ip + "_sk1.alpha"] = [p, d](const Gguf& g) { return flat(get(g, p + ".alpha1." + d)); };
        conv(ip + "_c1", p + ".convs1." + d);
        adain(ip + "_n2", p + ".adain2." + d);
        r[ip + "_sk2.alpha"] = [p, d](const Gguf& g) { return flat(get(g, p + ".alpha2." + d)); };
        conv(ip + "_c2", p + ".convs2." + d);
      }
    };
    copy("bert_embed.word_weight", "bert.embeddings.word_embeddings.weight");
    copy("bert_embed.pos_weight", "bert.embeddings.position_embeddings.weight");
    copy("bert_embed.layernorm.weight", "bert.embeddings.LayerNorm.weight");
    copy("bert_embed.layernorm.bias", "bert.embeddings.LayerNorm.bias");
    r["bert_embed.type_weight"] = [](const Gguf& g) { return row0(get(g, "bert.embeddings.token_type_embeddings.weight")); };
    copy("bert_enc_proj.weight", "bert.encoder.embedding_hidden_mapping_in.weight");
    copy("bert_enc_proj.bias", "bert.encoder.embedding_hidden_mapping_in.bias");
    const std::string al = "bert.encoder.albert_layer_groups.0.albert_layers.0";
    for (const char* kind : {"weight", "bias"}) {
      const std::string k = kind;
      r[std::string("bert_attn.") + (k == "weight" ? "w_qkv" : "b_qkv")] = [al, k](const Gguf& g) {
        return cat0({get(g, al + ".attention.query." + k), get(g, al + ".attention.key." + k), get(g, al + ".attention.value." + k)});
      };
    }
    copy("bert_attn.w_proj", al + ".attention.dense.weight");
    copy("bert_attn.b_proj", al + ".attention.dense.bias");
    copy("bert_ff1.weight", al + ".ffn.weight");
    copy("bert_ff1.bias", al + ".ffn.bias");
    copy("bert_ff2.weight", al + ".ffn_output.weight");
    copy("bert_ff2.bias", al + ".ffn_output.bias");
    copy("bert_attn_ln.gamma", al + ".attention.LayerNorm.weight");
    copy("bert_attn_ln.beta", al + ".attention.LayerNorm.bias");
    copy("bert_full_ln.gamma", al + ".full_layer_layer_norm.weight");
    copy("bert_full_ln.beta", al + ".full_layer_layer_norm.bias");
    copy("bert_enc.weight", "bert_encoder.weight");
    copy("bert_enc.bias", "bert_encoder.bias");
    copy("te_embed.weight", "text_encoder.embedding.weight");
    for (int ci = 0; ci < 3; ++ci) {
      const std::string c = std::to_string(ci);
      conv("te_conv_" + c, "text_encoder.cnn." + c + ".0");
      copy("te_ln_" + c + ".gamma", "text_encoder.cnn." + c + ".1.gamma");
      copy("te_ln_" + c + ".beta", "text_encoder.cnn." + c + ".1.beta");
    }
    lstm("te_lstm", "text_encoder.lstm");
    for (int li = 0; li < 3; ++li) {
      const std::string l = std::to_string(li);
      lstm("de_lstm_" + l, "predictor.text_encoder.lstms." + std::to_string(2 * li));
      copy("de_adaln_" + l + ".fc.weight", "predictor.text_encoder.lstms." + std::to_string(2 * li + 1) + ".fc.weight");
      copy("de_adaln_" + l + ".fc.bias", "predictor.text_encoder.lstms." + std::to_string(2 * li + 1) + ".fc.bias");
    }
    lstm("pred_lstm", "predictor.lstm");
    copy("dur_proj.weight", "predictor.duration_proj.linear_layer.weight");
    copy("dur_proj.bias", "predictor.duration_proj.linear_layer.bias");
    lstm("shared_lstm", "predictor.shared");
    for (int bi = 0; bi < 3; ++bi) resblk1d("f0b" + std::to_string(bi), "predictor.F0." + std::to_string(bi));
    conv("f0_proj", "predictor.F0_proj");
    for (int bi = 0; bi < 3; ++bi) resblk1d("nb" + std::to_string(bi), "predictor.N." + std::to_string(bi));
    conv("n_proj", "predictor.N_proj");
    conv("dec_f0_conv", "decoder.F0_conv");
    conv("dec_n_conv", "decoder.N_conv");
    conv("asr_res", "decoder.asr_res.0");
    resblk1d("enc", "decoder.encode");
    for (int di = 0; di < 4; ++di) resblk1d("dec" + std::to_string(di), "decoder.decode." + std::to_string(di));
    copy("gen_l_lin.weight", "decoder.generator.m_source.l_linear.weight");
    copy("gen_l_lin.bias", "decoder.generator.m_source.l_linear.bias");
    for (int i = 0; i < 2; ++i) {
      const std::string s = std::to_string(i);
      conv("gen_nc" + s, "decoder.generator.noise_convs." + s);
      resblk_gen("gen_nr" + s, "decoder.generator.noise_res." + s);
      conv("gen_up" + s, "decoder.generator.ups." + s);
      for (int j = 0; j < 3; ++j)
        resblk_gen("gen_rb" + s + "_" + std::to_string(j), "decoder.generator.resblocks." + std::to_string(i * 3 + j));
    }
    conv("gen_post", "decoder.generator.conv_post");
    r["gen_stft.w_real"] = [](const Gguf&) { return stft(false); };
    r["gen_stft.w_imag"] = [](const Gguf&) { return stft(true); };
    for (const auto& kv : convs) {  // named copies: lambdas may not capture structured bindings (C++17, clang)
      const std::string& node = kv.first;
      const std::string p = kv.second;
      r[node + ".weight"] = [p](const Gguf& g) { return weight(g, p); };
      r[node + ".bias"] = [p](const Gguf& g) { return get(g, p + ".bias"); };  // absent bias -> not found below
    }
    for (const auto& kv : blocks) {  // optional pool / conv1x1
      const std::string& pfx = kv.first;
      const std::string p = kv.second;
      r[pfx + "_pool.weight"] = [p](const Gguf& g) { return weight(g, p + ".pool"); };
      r[pfx + "_pool.bias"] = [p](const Gguf& g) { return get(g, p + ".pool.bias"); };
      r[pfx + "_sc.weight"] = [p](const Gguf& g) { return weight(g, p + ".conv1x1"); };
      r[pfx + "_sc.bias"] = [p](const Gguf& g) { return get(g, p + ".conv1x1.bias"); };
    }
    return r;
  }();
  return table;
}

}  // namespace

bool cpu_tensor(const Gguf& g, const std::string& w1x1_name, std::vector<int32_t>* shape, std::vector<uint8_t>* bytes) {
  const auto& table = cpu_recipes();
  auto it = table.find(w1x1_name);
  if (it == table.end()) return false;
  T t;
  try {
    t = it->second(g);
  } catch (const std::runtime_error&) {
    // Optional pieces (a conv without bias, a block without pool or conv1x1) are absent from the checkpoint, as
    // kokoro_convert.py leaves them out of the W1X1 file.
    const bool optional = w1x1_name.size() > 5 && (w1x1_name.compare(w1x1_name.size() - 5, 5, ".bias") == 0 ||
                                                   w1x1_name.find("_pool.") != std::string::npos ||
                                                   w1x1_name.find("_sc.") != std::string::npos);
    if (optional) return false;
    throw;
  }
  static std::atomic<unsigned> reads{0};
  if (++reads % 32 == 0) g.release_pages();  // keep the mapped pages a load touches out of peak RSS
  shape->assign(t.shape.begin(), t.shape.end());
  bytes->resize(t.v.size() * 4);
  std::memcpy(bytes->data(), t.v.data(), bytes->size());
  return true;
}

size_t gpu_export(const Gguf& g, std::string* idx, const std::function<void(size_t, const float*, size_t)>& sink) {
  size_t off = 0, n = 0;
  auto put = [&](const std::string& name, const T& t) {
    off = (off + 255) / 256 * 256;
    *idx += name + " " + std::to_string(t.shape.size());
    for (int64_t d : t.shape) *idx += " " + std::to_string(d);
    *idx += " " + std::to_string(off) + "\n";
    if (sink) sink(off, t.v.data(), t.v.size());
    off += t.v.size() * 4;
    if (++n % 64 == 0) g.release_pages();
  };
  auto tr = [](const T& t) {  // 2-D transpose
    T o;
    const int64_t r = t.shape[0], c = t.shape[1];
    o.shape = {c, r};
    o.v.resize(t.v.size());
    for (int64_t i = 0; i < r; ++i)
      for (int64_t j = 0; j < c; ++j) o.v[size_t(j * r + i)] = t.v[size_t(i * c + j)];
    return o;
  };
  auto tap0 = [](T t) {  // weight[:, :, 0] of a (A, B, 1) tensor
    t.shape = {t.shape[0], t.shape[1]};
    return t;
  };
  auto lin = [&](const std::string& name, const std::string& p, bool bias = true) {
    put(name + ".w", get(g, p + ".weight"));
    if (bias) put(name + ".b", get(g, p + ".bias"));
  };
  auto conv = [&](const std::string& name, const std::string& p) {  // (Cout, Cin, K) -> (K, Cout, Cin)
    const T w = weight(g, p);
    const int64_t co = w.shape[0], ci = w.shape[1], k = w.shape[2];
    T o;
    o.shape = {k, co, ci};
    o.v.resize(w.v.size());
    for (int64_t a = 0; a < co; ++a)
      for (int64_t b = 0; b < ci; ++b)
        for (int64_t c = 0; c < k; ++c) o.v[size_t((c * co + a) * ci + b)] = w.v[size_t((a * ci + b) * k + c)];
    put(name + ".w", o);
    if (g.has(p + ".bias")) put(name + ".b", get(g, p + ".bias"));
  };
  auto convT = [&](const std::string& name, const std::string& p) {  // (Cin, Cout, K) -> (K*Cout, Cin)
    const T w = weight(g, p);
    const int64_t ci = w.shape[0], co = w.shape[1], k = w.shape[2];
    T o;
    o.shape = {k * co, ci};
    o.v.resize(w.v.size());
    for (int64_t a = 0; a < ci; ++a)
      for (int64_t b = 0; b < co; ++b)
        for (int64_t c = 0; c < k; ++c) o.v[size_t((c * co + b) * ci + a)] = w.v[size_t((a * co + b) * k + c)];
    put(name + ".w", o);
    put(name + ".b", get(g, p + ".bias"));
  };
  auto lstm = [&](const std::string& name, const std::string& p) {
    put(name + ".wih", cat0({get(g, p + ".weight_ih_l0"), get(g, p + ".weight_ih_l0_reverse")}));
    T bf = get(g, p + ".bias_ih_l0"), br = get(g, p + ".bias_ih_l0_reverse");
    const T hf = get(g, p + ".bias_hh_l0"), hr = get(g, p + ".bias_hh_l0_reverse");
    for (size_t i = 0; i < bf.v.size(); ++i) bf.v[i] += hf.v[i];
    for (size_t i = 0; i < br.v.size(); ++i) br.v[i] += hr.v[i];
    put(name + ".b", cat0({bf, br}));
    put(name + ".whhT_f", tr(get(g, p + ".weight_hh_l0")));
    put(name + ".whhT_b", tr(get(g, p + ".weight_hh_l0_reverse")));
  };
  // AdaIN1d: fc + InstanceNorm1d(affine). The checkpoint has no norm affine tensors, so KModel keeps their
  // initial values (weight 1, bias 0); export_weights.py writes those.
  auto adain = [&](const std::string& name, const std::string& p) {
    lin(name + ".fc", p + ".fc");
    const int64_t c = get(g, p + ".fc.bias").shape[0] / 2;
    T w, b;
    w.shape = b.shape = {c};
    w.v.assign(size_t(c), 1.f);
    b.v.assign(size_t(c), 0.f);
    if (g.has(p + ".norm.weight")) {
      w = get(g, p + ".norm.weight");
      b = get(g, p + ".norm.bias");
    }
    put(name + ".inw", w);
    put(name + ".inb", b);
  };
  auto resblk1d = [&](const std::string& name, const std::string& p) {
    adain(name + ".n1", p + ".norm1");
    adain(name + ".n2", p + ".norm2");
    conv(name + ".c1", p + ".conv1");
    conv(name + ".c2", p + ".conv2");
    if (g.has(p + ".conv1x1.weight_v") || g.has(p + ".conv1x1.weight")) put(name + ".sc.w", tap0(weight(g, p + ".conv1x1")));
    if (g.has(p + ".pool.weight_v") || g.has(p + ".pool.weight")) {
      T w = weight(g, p + ".pool");  // (C, 1, 3) -> (C, 3)
      w.shape = {w.shape[0], w.shape[2]};
      put(name + ".pool.w", w);
      put(name + ".pool.b", get(g, p + ".pool.bias"));
    }
  };
  auto adainres1 = [&](const std::string& name, const std::string& p) {
    for (int j = 0; j < 3; ++j) {
      const std::string n = name + "." + std::to_string(j), s = std::to_string(j);
      adain(n + ".n1", p + ".adain1." + s);
      adain(n + ".n2", p + ".adain2." + s);
      conv(n + ".c1", p + ".convs1." + s);
      conv(n + ".c2", p + ".convs2." + s);
      put(n + ".a1", flat(get(g, p + ".alpha1." + s)));
      put(n + ".a2", flat(get(g, p + ".alpha2." + s)));
    }
  };
  put("bert.wemb", get(g, "bert.embeddings.word_embeddings.weight"));
  put("bert.pemb", get(g, "bert.embeddings.position_embeddings.weight"));
  put("bert.temb", row0(get(g, "bert.embeddings.token_type_embeddings.weight")));
  put("bert.eln.g", get(g, "bert.embeddings.LayerNorm.weight"));
  put("bert.eln.b", get(g, "bert.embeddings.LayerNorm.bias"));
  lin("bert.map", "bert.encoder.embedding_hidden_mapping_in");
  const std::string L = "bert.encoder.albert_layer_groups.0.albert_layers.0";
  put("bert.qkv.w", cat0({get(g, L + ".attention.query.weight"), get(g, L + ".attention.key.weight"), get(g, L + ".attention.value.weight")}));
  put("bert.qkv.b", cat0({get(g, L + ".attention.query.bias"), get(g, L + ".attention.key.bias"), get(g, L + ".attention.value.bias")}));
  lin("bert.o", L + ".attention.dense");
  put("bert.aln.g", get(g, L + ".attention.LayerNorm.weight"));
  put("bert.aln.b", get(g, L + ".attention.LayerNorm.bias"));
  lin("bert.ffn", L + ".ffn");
  lin("bert.ffo", L + ".ffn_output");
  put("bert.fln.g", get(g, L + ".full_layer_layer_norm.weight"));
  put("bert.fln.b", get(g, L + ".full_layer_layer_norm.bias"));
  lin("benc", "bert_encoder");
  for (int i = 0; i < 3; ++i) {
    lstm("pred.te.lstm" + std::to_string(i), "predictor.text_encoder.lstms." + std::to_string(2 * i));
    lin("pred.te.aln" + std::to_string(i) + ".fc", "predictor.text_encoder.lstms." + std::to_string(2 * i + 1) + ".fc");
  }
  lstm("pred.lstm", "predictor.lstm");
  lin("pred.dur", "predictor.duration_proj.linear_layer");
  lstm("pred.shared", "predictor.shared");
  for (int i = 0; i < 3; ++i) {
    resblk1d("pred.F0." + std::to_string(i), "predictor.F0." + std::to_string(i));
    resblk1d("pred.N." + std::to_string(i), "predictor.N." + std::to_string(i));
  }
  put("pred.F0proj.w", tap0(weight(g, "predictor.F0_proj")));
  put("pred.F0proj.b", get(g, "predictor.F0_proj.bias"));
  put("pred.Nproj.w", tap0(weight(g, "predictor.N_proj")));
  put("pred.Nproj.b", get(g, "predictor.N_proj.bias"));
  put("te.emb", get(g, "text_encoder.embedding.weight"));
  for (int i = 0; i < 3; ++i) {
    const std::string s = std::to_string(i);
    conv("te.cnn" + s, "text_encoder.cnn." + s + ".0");
    put("te.cnn" + s + ".ln.g", get(g, "text_encoder.cnn." + s + ".1.gamma"));
    put("te.cnn" + s + ".ln.b", get(g, "text_encoder.cnn." + s + ".1.beta"));
  }
  lstm("te.lstm", "text_encoder.lstm");
  put("dec.F0conv.w", flat(weight(g, "decoder.F0_conv")));
  put("dec.F0conv.b", get(g, "decoder.F0_conv.bias"));
  put("dec.Nconv.w", flat(weight(g, "decoder.N_conv")));
  put("dec.Nconv.b", get(g, "decoder.N_conv.bias"));
  put("dec.asr.w", tap0(weight(g, "decoder.asr_res.0")));
  put("dec.asr.b", get(g, "decoder.asr_res.0.bias"));
  resblk1d("dec.enc", "decoder.encode");
  for (int i = 0; i < 4; ++i) resblk1d("dec.dec" + std::to_string(i), "decoder.decode." + std::to_string(i));
  const std::string G = "decoder.generator";
  put("gen.src.w", flat(get(g, G + ".m_source.l_linear.weight")));
  put("gen.src.b", get(g, G + ".m_source.l_linear.bias"));
  {
    const T w = weight(g, G + ".noise_convs.0");  // (Cout, Cin, K) -> (Cout, K*Cin), col = k*Cin + ci
    const int64_t co = w.shape[0], ci = w.shape[1], k = w.shape[2];
    if (k != 12) throw std::runtime_error("unexpected noise_convs.0 kernel size");
    T o;
    o.shape = {co, k * ci};
    o.v.resize(w.v.size());
    for (int64_t a = 0; a < co; ++a)
      for (int64_t b = 0; b < ci; ++b)
        for (int64_t c = 0; c < k; ++c) o.v[size_t(a * k * ci + c * ci + b)] = w.v[size_t((a * ci + b) * k + c)];
    put("gen.nc0.w", o);
  }
  put("gen.nc0.b", get(g, G + ".noise_convs.0.bias"));
  put("gen.nc1.w", tap0(weight(g, G + ".noise_convs.1")));
  put("gen.nc1.b", get(g, G + ".noise_convs.1.bias"));
  adainres1("gen.nres0", G + ".noise_res.0");
  adainres1("gen.nres1", G + ".noise_res.1");
  convT("gen.ups0", G + ".ups.0");
  convT("gen.ups1", G + ".ups.1");
  for (int i = 0; i < 6; ++i) adainres1("gen.rb" + std::to_string(i), G + ".resblocks." + std::to_string(i));
  conv("gen.post", G + ".conv_post");
  g.release_pages();
  return off;
}

}  // namespace mm_kokoro
