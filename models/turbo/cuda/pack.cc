#include "pack.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <nlohmann/json.hpp>
#include <string_view>

#include "common.h"
#include "../gguf_read.h"

namespace turbo {

Pack::Pack(const std::string& path) : path_(path) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  TB_CHECK(fd >= 0, "cannot open pack " + path);
  struct stat sb {};
  if (fstat(fd, &sb) != 0 || sb.st_size < 8) {
    ::close(fd);
    throw Error("bad pack file " + path);
  }
  map_len_ = (size_t)sb.st_size;
  map_ = mmap(nullptr, map_len_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  TB_CHECK(map_ != MAP_FAILED, "mmap failed: " + path);
  const uint8_t* base = static_cast<const uint8_t*>(map_);
  if (turbo_gguf::is_gguf(base, map_len_)) {
    load_gguf();
    return;
  }
  uint64_t hlen = 0;
  std::memcpy(&hlen, base, 8);
  TB_CHECK(hlen > 0 && 8 + hlen <= map_len_, "bad safetensors header length");
  auto j = nlohmann::json::parse(std::string(reinterpret_cast<const char*>(base + 8), hlen));
  const uint8_t* data = base + 8 + hlen;
  const size_t data_len = map_len_ - 8 - hlen;
  for (auto it = j.begin(); it != j.end(); ++it) {
    if (it.key() == "__metadata__") {
      if (it.value().contains("meta")) meta_ = it.value()["meta"].get<std::string>();
      continue;
    }
    HostTensor t;
    t.dtype = it.value()["dtype"].get<std::string>();
    for (auto& s : it.value()["shape"]) t.shape.push_back(s.get<int64_t>());
    const auto& off = it.value()["data_offsets"];
    const size_t a = off[0].get<size_t>(), b = off[1].get<size_t>();
    TB_CHECK(a <= b && b <= data_len, "tensor out of range: " + it.key());
    t.data = data + a;
    t.bytes = b - a;
    t_[it.key()] = t;
  }
}

Pack::~Pack() {
  for (auto& kv : dev_) cudaFree(kv.second);
  if (map_ && map_ != MAP_FAILED) munmap(map_, map_len_);
}

const HostTensor& Pack::get(const std::string& name) const {
  auto it = t_.find(name);
  TB_CHECK(it != t_.end(), "pack has no tensor " + name);
  if (!it->second.data) {
    std::lock_guard<std::recursive_mutex> lk(lazy_mu_);
    auto lz = lazy_.find(name);
    if (!it->second.data && lz != lazy_.end()) {
      auto& bytes = owned_[name] = lz->second();
      TB_CHECK(bytes.size() == it->second.bytes, "GGUF tensor size mismatch: " + name);
      it->second.data = bytes.data();
    }
  }
  return it->second;
}

const HostTensor& Pack::f32(const std::string& name, std::vector<int64_t> shape) const {
  const HostTensor& t = get(name);
  TB_CHECK(t.dtype == "F32", name + " is " + t.dtype + ", expected F32");
  if (!shape.empty()) {
    bool ok = shape.size() == t.shape.size();
    for (size_t i = 0; ok && i < shape.size(); ++i) ok = shape[i] < 0 || shape[i] == t.shape[i];
    if (!ok) {
      std::string s;
      for (auto v : t.shape) s += std::to_string(v) + ",";
      throw Error(name + " has shape [" + s + "] (unexpected)");
    }
  }
  return t;
}

const float* Pack::dev(const std::string& name) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = dev_.find(name);
  if (it != dev_.end()) return it->second;
  const HostTensor& t = f32(name);
  float* d = nullptr;
  TB_CUDA(cudaMalloc(&d, t.bytes ? t.bytes : 4));
  TB_CUDA(cudaMemcpy(d, t.data, t.bytes, cudaMemcpyHostToDevice));
  dev_[name] = d;
  dev_bytes_ += t.bytes;
  drop_owned(name);
  return d;
}

const uint8_t* Pack::dev_raw(const std::string& name) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = dev_.find(name);
  if (it != dev_.end()) return reinterpret_cast<const uint8_t*>(it->second);
  const HostTensor& t = get(name);
  float* d = nullptr;
  TB_CUDA(cudaMalloc(&d, t.bytes ? t.bytes : 4));
  TB_CUDA(cudaMemcpy(d, t.data, t.bytes, cudaMemcpyHostToDevice));
  dev_[name] = d;
  dev_bytes_ += t.bytes;
  return reinterpret_cast<const uint8_t*>(d);
}

void Pack::drop_owned(const std::string& name) const {
  std::lock_guard<std::recursive_mutex> lk(lazy_mu_);
  auto it = owned_.find(name);
  if (it == owned_.end()) return;
  t_[name].data = nullptr;  // re-materialised from the GGUF if touched again
  owned_.erase(it);
}

void Pack::release_host() const {
  {
    std::lock_guard<std::recursive_mutex> lk(lazy_mu_);
    for (auto& kv : owned_) t_[kv.first].data = nullptr;
    owned_.clear();
  }
  if (map_ && map_ != MAP_FAILED) madvise(map_, map_len_, MADV_DONTNEED);
}

std::vector<std::string> Pack::names(const std::string& prefix) const {
  std::vector<std::string> out;
  for (auto& kv : t_)
    if (kv.first.compare(0, prefix.size(), prefix) == 0) out.push_back(kv.first);
  return out;
}


// ---------------------------------------------------------------------------------------------------------------------
// GGUF (the GGML route's Chatterbox Turbo pack). Pack names are the export_pack.py names; the mapping from the audio.cpp
// logical names was checked tensor by tensor against the FP32 pack (all 1682 present, Q8_0 tensors within quantisation
// error, the rest bit-exact). GPT-2 Conv1D weights are stored [out, in] in the GGUF.
namespace {
std::vector<uint8_t> as_bytes(const std::vector<float>& v) {
  std::vector<uint8_t> b(v.size() * 4);
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}
}  // namespace

void Pack::load_gguf() {
  using turbo_gguf::dequant;
  using GTensor = turbo_gguf::Tensor;
  turbo_gguf::File g;
  try {
    g = turbo_gguf::parse(static_cast<const uint8_t*>(map_), map_len_);
  } catch (const std::exception& e) {
    throw Error(std::string("GGUF: ") + e.what());
  }
  auto G = [&](const std::string& n) -> const GTensor& {
    TB_CHECK(g.has(n), "GGUF has no tensor " + n);
    return g.tensors.at(n);
  };
  auto add_lazy = [&](const std::string& name, std::vector<int64_t> shape, std::function<std::vector<float>()> make) {
    HostTensor h;
    h.dtype = "F32";
    h.shape = std::move(shape);
    h.bytes = (size_t)h.numel() * 4;
    t_[name] = h;
    lazy_[name] = [make] { return as_bytes(make()); };
  };
  auto add = [&](const std::string& name, const std::string& src) {  // same layout, dequantised if needed
    const GTensor s = G(src);
    if (s.type == 0 || s.type == 26) {  // F32 / I32: zero-copy from the mapping
      HostTensor h;
      h.dtype = s.type == 0 ? "F32" : "I32";
      h.shape = s.shape;
      h.data = s.data;
      h.bytes = (size_t)s.numel() * 4;
      t_[name] = h;
    } else {
      add_lazy(name, s.shape, [s] { return dequant(s); });
    }
  };
  auto add_t = [&](const std::string& name, const std::string& src) {  // [out, in] -> [in, out]
    const GTensor s = G(src);
    TB_CHECK(s.shape.size() == 2, src + " is not a matrix");
    const int64_t O = s.shape[0], I = s.shape[1];
    add_lazy(name, {I, O}, [s, O, I] {
      const auto w = dequant(s);
      std::vector<float> t((size_t)(O * I));
      for (int64_t o = 0; o < O; ++o)
        for (int64_t i = 0; i < I; ++i) t[(size_t)(i * O + o)] = w[(size_t)(o * I + i)];
      return t;
    });
  };
  // ---- T3 ----
  add("t3.wpe", "t3/wpe.weight");
  add("t3.text_emb", "t3/text_emb.weight");
  if (G("t3/text_emb.weight").type == 8) {  // raw Q8_0 rows for k_embed (EngineConfig::t3_q8)
    const GTensor& s = G("t3/text_emb.weight");
    HostTensor h;
    h.dtype = "Q8_0";
    h.shape = s.shape;
    h.data = s.data;
    h.bytes = (size_t)s.numel() / 32 * 34;
    t_["t3.text_emb.q8"] = h;
  }
  add("t3.speech_emb", "t3/speech_emb.weight");
  add("t3.ln_f.w", "t3/output_norm.weight");
  add("t3.ln_f.b", "t3/output_norm.bias");
  add("t3.head.w", "t3/speech_head.weight");
  add("t3.head.b", "t3/speech_head.bias");
  for (int l = 0; g.has("t3/blk." + std::to_string(l) + ".attn_qkv.weight"); ++l) {
    const std::string p = "t3.h." + std::to_string(l) + ".", b = "t3/blk." + std::to_string(l) + ".";
    add(p + "ln_1.w", b + "attn_norm.weight");
    add(p + "ln_1.b", b + "attn_norm.bias");
    add_t(p + "attn.w", b + "attn_qkv.weight");
    add(p + "attn.b", b + "attn_qkv.bias");
    add_t(p + "proj.w", b + "attn_output.weight");
    add(p + "proj.b", b + "attn_output.bias");
    add(p + "ln_2.w", b + "ffn_norm.weight");
    add(p + "ln_2.b", b + "ffn_norm.bias");
    add_t(p + "fc.w", b + "ffn_fc.weight");
    add(p + "fc.b", b + "ffn_fc.bias");
    add_t(p + "fcp.w", b + "ffn_proj.weight");
    add(p + "fcp.b", b + "ffn_proj.bias");
    // raw Q8_0 blocks ([out][in]) for k_gemm_q8 (EngineConfig::t3_q8)
    for (const auto& [n, src] : {std::pair<const char*, const char*>{"attn", "attn_qkv"}, {"proj", "attn_output"},
                                 {"fc", "ffn_fc"}, {"fcp", "ffn_proj"}}) {
      const GTensor& s = G(b + src + ".weight");
      if (s.type != 8) continue;
      HostTensor h;
      h.dtype = "Q8_0";
      h.shape = s.shape;
      h.data = s.data;
      h.bytes = (size_t)s.numel() / 32 * 34;
      t_[p + n + ".q8"] = h;
    }
  }
  {
    int64_t P = 0, D = 0;
    turbo_gguf::t3_prefix(g, &P, &D);  // shape check now; values rebuilt on use
    add_lazy("t3.prefix", {P, D}, [g] { int64_t a, b; return turbo_gguf::t3_prefix(g, &a, &b); });
  }
  // ---- S3Gen (flow + HiFT vocoder; weight norm already folded in the GGUF) ----
  for (const auto& kv : g.tensors) {
    if (kv.first.rfind("s3gen/flow.", 0) == 0) add("s3.flow." + kv.first.substr(11), kv.first);
    else if (kv.first.rfind("s3gen/v.", 0) == 0) add("s3.mel2wav." + kv.first.substr(8), kv.first);
  }
  add("voice.prompt_token", "conds/gen.prompt_token");
  add("voice.prompt_feat", "conds/gen.prompt_feat");
  add_lazy("voice.spk_cond", {G("s3gen/flow.spk_embed_affine_layer.weight").shape[0]}, [g] { return turbo_gguf::spk_cond(g); });
  add_lazy("s3.trim_fade", {960}, [] { return turbo_gguf::trim_fade(); });
  // ---- Perth (appended by models/ggml_tts/tools/turbo_gguf_perth.py: w [Co][K][Ci] -> torch [Co][Ci][K]) ----
  nlohmann::json meta = nlohmann::json::object();
  if (!g.perth_meta.empty()) {
    const auto pm = nlohmann::json::parse(g.perth_meta);
    int hidden = 0;
    for (int i = 0; g.has("perth.c" + std::to_string(i) + "_w"); ++i) {
      const std::string src = "perth.c" + std::to_string(i), dst = "perth.encoder.layers." + std::to_string(i) + ".conv.";
      const GTensor w = G(src + "_w");
      TB_CHECK(w.shape.size() == 3, src + "_w is not a conv");
      const int64_t Co = w.shape[0], K = w.shape[1], Ci = w.shape[2];
      if (i == 0) hidden = (int)Co;
      add_lazy(dst + "weight", {Co, Ci, K}, [w, Co, K, Ci] {
        const auto a = dequant(w);
        std::vector<float> t(a.size());
        for (int64_t o = 0; o < Co; ++o)
          for (int64_t k = 0; k < K; ++k)
            for (int64_t ci = 0; ci < Ci; ++ci) t[(size_t)((o * Ci + ci) * K + k)] = a[(size_t)((o * K + k) * Ci + ci)];
        return t;
      });
      add(dst + "bias", src + "_b");
    }
    meta["perth"] = {{"sample_rate", pm.value("sample_rate", 32000)}, {"n_fft", pm.value("n_fft", 2048)},
                     {"hop_size", pm.value("hop", 320)}, {"window_size", pm.value("win", 2048)},
                     {"window_fn", pm.value("window", std::string("hann"))},
                     {"stft_magnitude_min", pm.value("mag_min", 1e-9)}, {"hidden_size", hidden},
                     {"subband", pm.value("subband", 128)}};
  }
  meta["format"] = "multimodal-turbo-gguf";
  meta_ = meta.dump();
  // ---- tokenizer.json from the embedded vocab / merges / added tokens ----
  nlohmann::json tok;
  tok["normalizer"] = nullptr;
  tok["pre_tokenizer"] = {{"type", "ByteLevel"}, {"add_prefix_space", false}};
  tok["model"] = {{"type", "BPE"}, {"vocab", nlohmann::json::parse(g.file("_vocab.json"))}};
  auto merges = nlohmann::json::array();
  {
    const std::string& m = g.file("_merges.txt");
    size_t s = 0;
    while (s < m.size()) {
      size_t e = m.find('\n', s);
      if (e == std::string::npos) e = m.size();
      std::string line = m.substr(s, e - s);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (!line.empty() && line.rfind("#version", 0) != 0) merges.push_back(line);
      s = e + 1;
    }
  }
  tok["model"]["merges"] = std::move(merges);
  auto added = nlohmann::json::array();
  if (tok["model"]["vocab"].contains("<|endoftext|>"))
    added.push_back({{"id", tok["model"]["vocab"]["<|endoftext|>"]}, {"content", "<|endoftext|>"}});
  for (const auto& a : nlohmann::json::parse(g.file("_special_tokens.json")))
    added.push_back({{"id", a.at("id")}, {"content", a.at("token")}});
  tok["added_tokens"] = std::move(added);
  tokenizer_json_ = tok.dump();
}

}  // namespace turbo
