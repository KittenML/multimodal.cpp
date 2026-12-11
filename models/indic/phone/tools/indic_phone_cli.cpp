// indic_phone_cli: one fresh process = one arm x one configuration over a fixture file.
// Prints JSON lines: one per request (cold, warmup, timed) and one summary line.
// Arms: bar = stock ONNX Runtime on the unmodified vendor graphs (C++ port of the vendor loop; the competitor);
//       vcn = the native engine called directly (prototype path, kept as the parity reference for the plugin).
// The production Multimodal.cpp arm goes through multimodal.h: tools/indic_vc_cli.cpp (same JSON lines).
//   indic_phone_cli --arm bar|vcn --assets DIR --fixtures F.bin [--warm 2] [--timed 12] [--threads 8]
//                   [--nospin] [--ep cpu|xnnpack|nnapi] [--ep-threads N] [--decoder ctc|rnnt] [--rnnt-cache 1|0] [--lang hi] [--cores 6,7] [--ort-affinity "7;8"] [--profile PREFIX] [--label L] [--loop-s S]
// RTF = sum(request wall ms) / sum(audio ms) over the timed requests (requests run back to back, c1).
// Memory: VmHWM from /proc/self/status (the lane's only memory metric).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "bar_ort.h"
#include "native_encoder.h"

namespace {
double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
struct Clip { std::string id; std::vector<int16_t> pcm; };
std::vector<Clip> read_fixtures(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
  char magic[4]; uint32_t n;
  f.read(magic, 4); f.read((char*)&n, 4);
  if (std::memcmp(magic, "IPHF", 4)) { std::fprintf(stderr, "bad fixture file\n"); std::exit(2); }
  std::vector<Clip> out(n);
  for (auto& c : out) {
    uint32_t l, s;
    f.read((char*)&l, 4); c.id.resize(l); f.read(&c.id[0], l);
    f.read((char*)&s, 4); c.pcm.resize(s); f.read((char*)c.pcm.data(), (std::streamsize)s * 2);
  }
  return out;
}
std::string status_field(const char* key) {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind(key, 0) == 0) {
      size_t p = line.find_first_of("0123456789");
      return p == std::string::npos ? "" : line.substr(p, line.find(' ', p) - p);
    }
  return "";
}
std::string freqs() {
  std::string s;
  for (int c = 0; c < 16; ++c) {
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/scaling_cur_freq");
    if (!f) break;
    long v = 0; f >> v;
    s += (c ? "," : "") + std::to_string(v / 1000);
  }
  return s;
}
std::string jesc(const std::string& s) {
  std::string o;
  for (unsigned char ch : s) {
    if (ch == '"' || ch == '\\') { o.push_back('\\'); o.push_back((char)ch); }
    else if (ch < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", ch); o += b; }
    else o.push_back((char)ch);
  }
  return o;
}
}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) continue;
    k = k.substr(2);
    if (k == "nospin" || k == "ctcfast-off") a[k] = "1";
    else if (i + 1 < argc) a[k] = argv[++i];
  }
  auto get = [&](const char* k, const char* d) { return a.count(k) ? a[k] : std::string(d); };
  const std::string arm = get("arm", "bar"), assets = get("assets", "."), label = get("label", arm.c_str());
  const int threads = std::atoi(get("threads", "8").c_str());
  const int warm = std::atoi(get("warm", "2").c_str()), timed = std::atoi(get("timed", "12").c_str());
  const double loop_s = std::atof(get("loop-s", "0").c_str());
  const bool spin = !a.count("nospin");
  auto clips = read_fixtures(get("fixtures", "fixtures.bin"));
  if ((int)clips.size() < 1 + warm + (timed > 0 ? 1 : 0)) { std::fprintf(stderr, "not enough clips\n"); return 2; }

  std::function<std::string(const int16_t*, size_t, double*)> run;
  std::function<void()> fin = [] {};
  std::function<std::string()> req_hash = [] { return std::string(); };
  const double tl0 = now_ms();
  std::unique_ptr<indic_phone::BarOrt> bar;
  if (arm == "bar") {
    indic_phone::BarConfig c;
    c.assets = assets; c.threads = threads; c.spinning = spin;
    c.affinity = get("ort-affinity", ""); c.profile = get("profile", "");
    c.ep = get("ep", "cpu"); c.ep_threads = std::atoi(get("ep-threads", "0").c_str());
    c.rnnt = get("decoder", "ctc") == "rnnt"; c.rnnt_cache = std::atoi(get("rnnt-cache", "1").c_str());
    c.lang = get("lang", "hi");
    bar = std::make_unique<indic_phone::BarOrt>(c);
    run = [&](const int16_t* p, size_t n, double* st) { return bar->transcribe(p, n, st); };
    fin = [&] { bar->end_profiling(); };
  } else if (arm == "vcn") {
    static std::unique_ptr<indic_phone::NativeAsr> nat;
    indic_phone::NativeConfig c;
    c.assets = assets; c.threads = threads; c.cores = get("cores", ""); c.spin_us = std::atoi(get("spin-us", "300").c_str());
    nat = std::make_unique<indic_phone::NativeAsr>(c);
    run = [&](const int16_t* p, size_t n, double* st) { return nat->transcribe(p, n, st); };
    req_hash = [&] { char b[32]; std::snprintf(b, sizeof b, "%016llx", (unsigned long long)nat->last_hash); return std::string(b); };
    fin = [&] { if (std::getenv("VCN_PROFILE")) std::printf("{\"kind\":\"profile\",\"label\":\"%s\",\"ms\":%s}\n", label.c_str(), nat->profile_json().c_str()); };
  } else {
    std::fprintf(stderr, "unknown arm %s\n", arm.c_str());
    return 2;
  }
  const double load_ms = now_ms() - tl0;
  std::printf("{\"kind\":\"load\",\"label\":\"%s\",\"arm\":\"%s\",\"threads\":%d,\"spin\":%d,\"load_ms\":%.1f,\"vmhwm_kb\":%s,\"vmrss_kb\":%s}\n",
              label.c_str(), arm.c_str(), threads, spin ? 1 : 0, load_ms, status_field("VmHWM").c_str(), status_field("VmRSS").c_str());
  std::fflush(stdout);
  double sum_ms = 0, sum_audio = 0, sum_enc = 0;
  int n_timed = 0;
  std::string f0, f1;
  auto one = [&](const Clip& c, const char* phase, int idx) {
    double st[16] = {0};
    const double t0 = now_ms();
    std::string text = run(c.pcm.data(), c.pcm.size(), st);
    const double ms = now_ms() - t0;
    const double audio_ms = c.pcm.size() / 16.0;
    std::printf("{\"kind\":\"req\",\"label\":\"%s\",\"phase\":\"%s\",\"i\":%d,\"id\":\"%s\",\"audio_ms\":%.1f,\"ms\":%.2f,\"fe\":%.2f,\"enc\":%.2f,\"dec\":%.2f,\"T\":%.0f,\"h\":\"%s\",\"text\":\"%s\"}\n",
                label.c_str(), phase, idx, c.id.c_str(), audio_ms, ms, st[0], st[1], st[2], st[4], req_hash().c_str(), jesc(text).c_str());
    std::fflush(stdout);
    if (!std::strcmp(phase, "timed")) { sum_ms += ms; sum_audio += audio_ms; sum_enc += st[1]; ++n_timed; }
  };
  try {
    one(clips[0], "cold", 0);
    for (int i = 0; i < warm; ++i) one(clips[1 + i], "warm", 1 + i);
    f0 = freqs();
    const double tb = now_ms();
    int pass = 0;
    do {
      for (int i = 0; i < timed && 1 + warm + i < (int)clips.size(); ++i) one(clips[1 + warm + i], "timed", 1 + warm + i);
      ++pass;
    } while (loop_s > 0 && now_ms() - tb < loop_s * 1000.0);
    f1 = freqs();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  fin();
  std::printf("{\"kind\":\"summary\",\"label\":\"%s\",\"arm\":\"%s\",\"threads\":%d,\"spin\":%d,\"n_timed\":%d,\"sum_ms\":%.1f,\"sum_audio_ms\":%.1f,\"rtf\":%.5f,\"enc_rtf\":%.5f,\"load_ms\":%.1f,\"vmhwm_kb\":%s,\"freq_start\":\"%s\",\"freq_end\":\"%s\"}\n",
              label.c_str(), arm.c_str(), threads, spin ? 1 : 0, n_timed, sum_ms, sum_audio, sum_ms / sum_audio, sum_enc / sum_audio,
              load_ms, status_field("VmHWM").c_str(), f0.c_str(), f1.c_str());
  return 0;
}
