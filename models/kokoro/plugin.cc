// The kokoro plugin (Kokoro-82M, hexgrad/Kokoro-82M @ f3ff357): registry entry, pack loading, KModel/KPipeline
// glue shared by the backends. The backend comes from the lanes.json entry for (kokoro, lane, mode).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>

#include "../../core/src/registry/json_lite.h"
#include "backend.h"
#include "gguf_pack.h"
#include "vc/gguf_fallback.h"
#include "vc/registry.h"

namespace mm_kokoro {

namespace {

// --- SHA-256 (FIPS 180-4), for the pack manifest check ---
struct Sha256 {
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  uint8_t buf[64];
  size_t blen = 0;
  uint64_t total = 0;
  static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void block(const uint8_t* p) {
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
        0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
        0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
        0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = uint32_t(p[4 * i]) << 24 | uint32_t(p[4 * i + 1]) << 16 | uint32_t(p[4 * i + 2]) << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  void update(const uint8_t* p, size_t n) {
    total += n;
    while (n > 0) {
      size_t t = std::min(n, 64 - blen);
      std::memcpy(buf + blen, p, t);
      blen += t; p += t; n -= t;
      if (blen == 64) { block(buf); blen = 0; }
    }
  }
  std::string hex() {
    uint64_t bits = total * 8;
    uint8_t pad = 0x80;
    update(&pad, 1);
    uint8_t z = 0;
    while (blen != 56) update(&z, 1);
    uint8_t L[8];
    for (int i = 0; i < 8; ++i) L[i] = uint8_t(bits >> (56 - 8 * i));
    update(L, 8);
    char o[65];
    for (int i = 0; i < 8; ++i) std::snprintf(o + 8 * i, 9, "%08x", h[i]);
    return std::string(o, 64);
  }
};

bool sha256_file(const std::string& path, std::string* out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  Sha256 s;
  std::vector<uint8_t> b(1 << 20);
  size_t n;
  while ((n = std::fread(b.data(), 1, b.size(), f)) > 0) s.update(b.data(), n);
  std::fclose(f);
  *out = s.hex();
  return true;
}

bool read_text(const std::string& path, std::string* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

std::u32string utf8_to_u32(const std::string& s) {
  std::u32string o;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = (unsigned char)s[i];
    char32_t cp;
    int n;
    if (c < 0x80) { cp = c; n = 1; }
    else if ((c >> 5) == 6) { cp = c & 0x1f; n = 2; }
    else if ((c >> 4) == 14) { cp = c & 0x0f; n = 3; }
    else if ((c >> 3) == 30) { cp = c & 0x07; n = 4; }
    else { ++i; continue; }  // invalid lead byte: skipped (the helper emits valid UTF-8)
    if (i + size_t(n) > s.size()) break;
    for (int k = 1; k < n; ++k) cp = (cp << 6) | ((unsigned char)s[i + size_t(k)] & 0x3f);
    o.push_back(cp);
    i += size_t(n);
  }
  return o;
}

}  // namespace

namespace {

bool ends_with(const std::string& s, const char* suffix) {
  const size_t n = std::strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

// The GGUF pack: config.json and voices/<id>.bin are embedded files; integrity is the "<pack>.sha256" sidecar.
vc::Status load_gguf_pack(const std::string& path, bool verify, Pack* p, std::string* config) {
  if (verify) {
    std::string want, got;
    if (!read_text(path + ".sha256", &want) || want.size() < 64)
      return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro GGUF has no " + path + ".sha256 (set verify_sha256 false for dev packs)", "pack");
    if (!sha256_file(path, &got) || got != want.substr(0, 64))
      return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro GGUF: SHA-256 mismatch for " + path, "pack");
  }
  std::string err;
  std::unique_ptr<Gguf> g = Gguf::open(path, &err);
  if (!g) return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro pack: " + err, "pack");
  std::string_view f;
  if (!g->file("config.json", &f)) return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro GGUF has no embedded config.json", "pack");
  config->assign(f);
  if (g->file("multimodal/revision", &f)) p->revision.assign(f);
  for (const auto& name : g->file_names()) {
    if (name.rfind("voices/", 0) != 0 || !ends_with(name, ".bin")) continue;
    if (!g->file(name, &f) || f.size() != size_t(kStyleRows) * kStyleDim * 4)
      return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro voice " + name + " is not 510 x 256 float32", "pack");
    std::vector<float> v(size_t(kStyleRows) * kStyleDim);
    std::memcpy(v.data(), f.data(), f.size());
    p->voice_names.push_back(name.substr(7, name.size() - 11));
    p->voices.push_back(std::move(v));
  }
  return vc::Status::Ok();
}

}  // namespace

vc::Status load_pack(const std::string& dir, bool verify, const std::string& default_voice, Pack* out) {
  Pack p;
  if (ends_with(dir, ".gguf")) {
    p.dir = dir;
    std::string text, perr;
    vc::Status s = load_gguf_pack(dir, verify, &p, &text);
    if (!s.ok()) return s;
    vc::json::Value cfg;
    if (!vc::json::parse(text, &cfg, &perr)) return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro config.json: " + perr, "pack");
    const vc::json::Value* vocab = cfg.get("vocab");
    if (!vocab || !vocab->is_object()) return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro config.json has no vocab", "pack");
    for (const auto& m : vocab->obj) {
      std::u32string k = utf8_to_u32(m.first);
      if (k.size() == 1) p.vocab.push_back({k, int(m.second.num)});
    }
    std::sort(p.vocab.begin(), p.vocab.end());
    // voices sorted by name, as the directory pack lists them
    std::vector<size_t> order(p.voices.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return p.voice_names[a] < p.voice_names[b]; });
    Pack sorted = p;
    for (size_t i = 0; i < order.size(); ++i) {
      sorted.voice_names[i] = p.voice_names[order[i]];
      sorted.voices[i] = std::move(p.voices[order[i]]);
    }
    p = std::move(sorted);
    if (p.voices.empty()) return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro GGUF has no voices/*.bin", "pack");
    auto it = std::find(p.voice_names.begin(), p.voice_names.end(), default_voice);
    if (it == p.voice_names.end()) return vc::Status::Error(MM_ERR_INVALID_VOICE, "default voice " + default_voice + " not in pack", "options_json");
    p.default_voice = int(it - p.voice_names.begin()) + 1;
    p.voices.reserve(p.voices.size() + kMaxBlends);
    p.voice_names.reserve(p.voice_names.size() + kMaxBlends);
    *out = std::move(p);
    return vc::Status::Ok();
  }
  p.dir = dir;
  std::string text, perr;
  vc::json::Value man;
  if (read_text(dir + "/manifest.json", &text)) {
    if (!vc::json::parse(text, &man, &perr)) return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro manifest.json: " + perr, "pack");
    p.revision = man.string_or("revision", "");
    if (verify) {
      const vc::json::Value* files = man.get("files");
      if (!files || !files->is_object()) return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro manifest.json has no files", "pack");
      for (const auto& m : files->obj) {
        std::string got;
        if (!sha256_file(dir + "/" + m.first, &got)) return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro pack: missing " + m.first, "pack");
        if (got != m.second.str) return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro pack: SHA-256 mismatch for " + m.first, "pack");
      }
    }
  } else if (verify) {
    return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro pack has no manifest.json (set verify_sha256 false for dev packs)", "pack");
  }
  vc::json::Value cfg;
  if (!read_text(dir + "/config.json", &text) || !vc::json::parse(text, &cfg, &perr))
    return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro pack: cannot read config.json " + perr, "pack");
  const vc::json::Value* vocab = cfg.get("vocab");
  if (!vocab || !vocab->is_object()) return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro config.json has no vocab", "pack");
  for (const auto& m : vocab->obj) {
    std::u32string k = utf8_to_u32(m.first);
    if (k.size() == 1) p.vocab.push_back({k, int(m.second.num)});
  }
  std::sort(p.vocab.begin(), p.vocab.end());
  // voices
  std::vector<std::string> names;
  const auto voices_dir = std::filesystem::u8path(dir) / "voices";
  std::error_code ec;
  const std::filesystem::directory_iterator end;
  for (std::filesystem::directory_iterator it(voices_dir, ec); !ec && it != end; it.increment(ec)) {
    const auto& file = it->path();
    if (file.extension() == ".f32") {
      const auto name = file.stem().u8string();
      names.emplace_back(name.begin(), name.end());
    }
  }
  std::sort(names.begin(), names.end());
  for (const auto& n : names) {
    std::ifstream f(voices_dir / std::filesystem::u8path(n + ".f32"), std::ios::binary);
    std::vector<float> v(size_t(kStyleRows) * kStyleDim);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * 4));
    if (!f || f.peek() != EOF) return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro voice " + n + " is not 510 x 256 float32", "pack");
    p.voice_names.push_back(n);
    p.voices.push_back(std::move(v));
  }
  if (p.voices.empty()) return vc::Status::Error(MM_ERR_INTEGRITY, "kokoro pack has no voices/*.f32", "pack");
  auto it = std::find(p.voice_names.begin(), p.voice_names.end(), default_voice);
  if (it == p.voice_names.end()) return vc::Status::Error(MM_ERR_INVALID_VOICE, "default voice " + default_voice + " not in pack", "options_json");
  p.default_voice = int(it - p.voice_names.begin()) + 1;
  p.voices.reserve(p.voices.size() + kMaxBlends);
  p.voice_names.reserve(p.voice_names.size() + kMaxBlends);
  *out = std::move(p);
  return vc::Status::Ok();
}

vc::Status resolve_voice(Pack* pack, const std::string& expr, uint64_t* id) {
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  for (size_t i = 0; i < pack->voice_names.size(); ++i)
    if (pack->voice_names[i] == expr) {
      *id = i + 1;
      return vc::Status::Ok();
    }
  if (expr.find('+') == std::string::npos && expr.find('(') == std::string::npos)
    return vc::Status::Error(MM_ERR_INVALID_VOICE, "unknown voice '" + expr + "'", "voice");
  std::vector<std::pair<size_t, double>> parts;
  double total = 0;
  size_t pos = 0;
  while (pos <= expr.size()) {
    size_t end = expr.find('+', pos);
    if (end == std::string::npos) end = expr.size();
    std::string item = expr.substr(pos, end - pos), name = item;
    double w = 1.0;
    if (const size_t open = item.find('('); open != std::string::npos) {
      if (item.back() != ')') return vc::Status::Error(MM_ERR_INVALID_VOICE, "invalid voice blend '" + expr + "'", "voice");
      name = item.substr(0, open);
      char* tail = nullptr;
      const std::string num = item.substr(open + 1, item.size() - open - 2);
      w = std::strtod(num.c_str(), &tail);
      if (num.empty() || *tail || !std::isfinite(w) || w < 0)
        return vc::Status::Error(MM_ERR_INVALID_VOICE, "voice weights must be finite and nonnegative: '" + expr + "'", "voice");
    }
    name.erase(0, name.find_first_not_of(' '));
    name.erase(name.find_last_not_of(' ') + 1);
    auto it = std::find(pack->voice_names.begin(), pack->voice_names.end(), name);
    if (name.empty() || it == pack->voice_names.end())
      return vc::Status::Error(MM_ERR_INVALID_VOICE, "unknown voice '" + name + "' in blend", "voice");
    parts.push_back({size_t(it - pack->voice_names.begin()), w});
    total += w;
    pos = end + 1;
  }
  if (!(total > 0) || !std::isfinite(total))
    return vc::Status::Error(MM_ERR_INVALID_VOICE, "voice weights must have a positive sum: '" + expr + "'", "voice");
  if (pack->voices.size() >= pack->voices.capacity())
    return vc::Status::Error(MM_ERR_INVALID_VOICE, "too many distinct voice blends on this model", "voice");
  std::vector<double> acc(size_t(kStyleRows) * kStyleDim, 0.0);
  for (const auto& [index, w] : parts) {
    const std::vector<float>& v = pack->voices[index];
    for (size_t k = 0; k < acc.size(); ++k) acc[k] += (w / total) * double(v[k]);
  }
  // shortcut: readers index the vector without the lock; safe because capacity is reserved (no reallocation).
  pack->voices.emplace_back(acc.begin(), acc.end());
  pack->voice_names.push_back(expr);
  *id = pack->voices.size();
  return vc::Status::Ok();
}

void phonemes_to_ids(const Pack& pack, const std::string& phonemes_utf8, std::vector<int>* ids, int* style_row) {
  const std::u32string ps = utf8_to_u32(phonemes_utf8);
  ids->clear();
  ids->push_back(0);
  for (char32_t c : ps) {
    auto it = std::lower_bound(pack.vocab.begin(), pack.vocab.end(), std::make_pair(std::u32string(1, c), -1));
    if (it != pack.vocab.end() && it->first.size() == 1 && it->first[0] == c) ids->push_back(it->second);
  }
  ids->push_back(0);
  *style_row = std::min<int>(std::max<int>(int(ps.size()) - 1, 0), kStyleRows - 1);
}

void to_pcm16(const float* x, size_t n, std::vector<uint8_t>* out) {
  out->resize(n * 2);
  uint8_t* o = out->data();
  for (size_t i = 0; i < n; ++i) {
    double v = std::nearbyint(double(x[i]) * 32768.0);  // rint: round half to even, as numpy
    v = v < -32768.0 ? -32768.0 : (v > 32767.0 ? 32767.0 : v);
    const int16_t s = int16_t(v);
    o[2 * i] = uint8_t(uint16_t(s) & 0xff);
    o[2 * i + 1] = uint8_t(uint16_t(s) >> 8);
  }
}

std::vector<uint8_t> wav_header(uint32_t data_bytes) {
  std::vector<uint8_t> h(44);
  auto put32 = [&](size_t o, uint32_t v) { for (int i = 0; i < 4; ++i) h[o + size_t(i)] = uint8_t(v >> (8 * i)); };
  auto put16 = [&](size_t o, uint16_t v) { h[o] = uint8_t(v); h[o + 1] = uint8_t(v >> 8); };
  std::memcpy(h.data(), "RIFF", 4);
  put32(4, data_bytes == 0xFFFFFFFFu ? 0xFFFFFFFFu : 36 + data_bytes);
  std::memcpy(h.data() + 8, "WAVEfmt ", 8);
  put32(16, 16);
  put16(20, 1);
  put16(22, 1);
  put32(24, uint32_t(kSampleRate));
  put32(28, uint32_t(kSampleRate) * 2);
  put16(32, 2);
  put16(34, 16);
  std::memcpy(h.data() + 36, "data", 4);
  put32(40, data_bytes);
  return h;
}

namespace {

class KokoroPlugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "kokoro"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override {
    return MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_SEEDED_DETERMINISM | MM_CAP_BATCH_INVARIANT;
  }
  vc::Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    // The hand-tuned routes read F32, F16 and BF16 tensors; Q8_0, Q4_K and the like go through the GGML graph route.
    vc::Status fallback;
    if (vc::load_graph_fallback(ctx, {0, 1, 30}, "kokoro", "kokoro-ggml", &fallback, out)) return fallback;
    std::string backend = ctx.lane_entry ? ctx.lane_entry->backend : std::string();
    if (backend.empty()) {  // no lanes.json entry: pick by device kind
      if (ctx.device_kind == MM_DEVICE_CUDA) backend = "vck-cuda";
      else if (ctx.device_kind == MM_DEVICE_HIP) backend = "vck-hip";
#if defined(__aarch64__)
      else backend = "vcn-arm64";
#else
      else backend = "cpu-avx2";
#endif
    }
    if (backend == "vck-cuda") {
#ifdef MM_KOKORO_HAS_CUDA
      return make_cuda_instance(ctx, out);
#endif
    } else if (backend == "vck-hip") {
#ifdef MM_KOKORO_HAS_HIP
      return make_hip_instance(ctx, out);
#endif
    } else if (backend == "cpu-avx2" || backend == "cpu-neon") {
#ifdef MM_KOKORO_HAS_CPU
      return make_cpu_instance(ctx, out);
#endif
    } else if (backend == "vcn-arm64") {
#ifdef MM_KOKORO_HAS_ARM
      return make_arm_instance(ctx, out);
#endif
    }
    return vc::Status::Error(MM_ERR_NO_BACKEND, "kokoro: no backend '" + backend + "' in this build", "lane");
  }
};

}  // namespace
}  // namespace mm_kokoro

MM_DECLARE_PLUGINS(kokoro) {
  static mm_kokoro::KokoroPlugin plugin;
  registry.add(&plugin);
}
