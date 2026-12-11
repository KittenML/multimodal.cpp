// vieneu-bench: drives the vieneu-v3-turbo plugin ONLY through the public C ABI (multimodal.h) on a phone or an aarch64
// host, the way an app or the AAR does (lab tool, not in the serving path).
//
// Per process: mm_engine_create (CPU) -> mm_model_load("vieneu-v3-turbo", pack, options) -> warmups -> timed requests
// (mm_tts_submit, STREAM, f32, METRICS) -> one JSON line per request in the initial phone CLI format (so the same
// analysis scripts apply): ttfa_ms = first AUDIO event received by this client after submit, chunk_ms = receipt time of
// every AUDIO event, underruns from a prebuffer-0 playback simulation, plus the plugin's METRICS (prefill, codec,
// codes hash). Fixtures: meta.json from tools/prep_assets.py (vendor frontend: chunk text + phonemes).
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../../../../core/src/registry/json_lite.h"
#include "multimodal.h"

namespace {

int64_t now_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
long status_kb(const char* key) {
  FILE* f = fopen("/proc/self/status", "r");
  if (!f) return -1;
  char line[256];
  long v = -1;
  size_t kl = strlen(key);
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, key, kl)) { v = atol(line + kl); break; }
  fclose(f);
  return v;
}
void die(const char* what, const mm_error* e = nullptr) {
  fprintf(stderr, "vieneu-bench: %s%s%s\n", what, e ? ": " : "", e ? e->message : "");
  exit(3);
}
void write_wav(const std::string& path, const std::vector<float>& x, int sr) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) return;
  uint32_t n = (uint32_t)x.size(), bytes = n * 2;
  auto w32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
  auto w16 = [&](uint16_t v) { fwrite(&v, 2, 1, f); };
  fwrite("RIFF", 1, 4, f); w32(36 + bytes); fwrite("WAVEfmt ", 1, 8, f); w32(16); w16(1); w16(1); w32(sr);
  w32(sr * 2); w16(2); w16(16); fwrite("data", 1, 4, f); w32(bytes);
  std::vector<int16_t> s(n);
  for (uint32_t i = 0; i < n; ++i) {
    float v = std::min(32767.0f, std::max(-32768.0f, x[i] * 32767.0f));
    s[i] = (int16_t)v;
  }
  fwrite(s.data(), 2, n, f);
  fclose(f);
}

struct FreqSampler {  // every core's scaling_cur_freq while timed requests run (attribution)
  int ncpu = 0;
  std::vector<double> sum;
  std::vector<long> maxcfg;
  long n = 0;
  std::atomic<bool> on{false}, stop{false};
  std::thread th;
  static long rd(const char* fmt, int c) {
    char p[128];
    snprintf(p, sizeof p, fmt, c);
    FILE* f = fopen(p, "r");
    if (!f) return -1;
    long v = -1;
    if (fscanf(f, "%ld", &v) != 1) v = -1;
    fclose(f);
    return v;
  }
  void start() {
    while (ncpu < 64 && rd("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", ncpu) >= 0) ncpu++;
    sum.assign(ncpu, 0);
    for (int c = 0; c < ncpu; ++c) maxcfg.push_back(rd("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_max_freq", c));
    th = std::thread([this] {
      while (!stop) {
        if (on) {
          for (int c = 0; c < ncpu; ++c) sum[c] += rd("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", c);
          n++;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    });
  }
  void finish() { stop = true; if (th.joinable()) th.join(); }
};

struct Fixture {
  std::string id, chunk, phonemes;
};

struct Result {
  double ttfa_ms = -1, total_ms = 0, audio_s = 0;
  std::vector<std::pair<double, size_t>> tl;  // receipt ms, cumulative samples
  std::vector<float> audio;
  std::string metrics = "{}";
  int status = 0;
};

void underruns(const Result& r, int sr, int& n_under, double& stall_ms) {
  n_under = 0;
  stall_ms = 0;
  if (r.tl.empty()) return;
  size_t i0 = 0;
  while (i0 < r.tl.size() && r.tl[i0].second == 0) ++i0;  // a zero-sample event starts nothing
  if (i0 >= r.tl.size()) return;
  double play_end = r.tl[i0].first + r.tl[i0].second * 1000.0 / sr;
  for (size_t i = i0 + 1; i < r.tl.size(); ++i) {
    double add = (double)(r.tl[i].second - r.tl[i - 1].second) * 1000.0 / sr;
    if (add <= 0) continue;
    if (r.tl[i].first > play_end) { n_under++; stall_ms += r.tl[i].first - play_end; play_end = r.tl[i].first + add; }
    else play_end += add;
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string pack = ".", fixtures = ".", lanes, label = "run", out, options = "{}", arm = "vcp";
  int n = 10, warmup = 1, wav = 0, text_mode = 0;
  uint64_t seed_salt = 0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() -> std::string { if (i + 1 >= argc) die("missing value"); return argv[++i]; };
    if (a == "--pack") pack = nx();
    else if (a == "--fixtures") fixtures = nx();
    else if (a == "--lanes") lanes = nx();
    else if (a == "--label") label = nx();
    else if (a == "--out") out = nx();
    else if (a == "--options") options = nx();
    else if (a == "--n") n = atoi(nx().c_str());
    else if (a == "--warmup") warmup = atoi(nx().c_str());
    else if (a == "--wav") wav = atoi(nx().c_str());
    else if (a == "--seed-salt") seed_salt = strtoull(nx().c_str(), nullptr, 10);
    else if (a == "--arm") arm = nx();
    else if (a == "--text-mode") text_mode = atoi(nx().c_str());  // 1: raw fixture text through the native frontend
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  // fixtures (vendor frontend output on the build host)
  std::vector<Fixture> fx;
  {
    std::ifstream f(fixtures + "/meta.json");
    std::stringstream ss;
    ss << f.rdbuf();
    vc::json::Value v;
    std::string err;
    if (!vc::json::parse(ss.str(), &v, &err) || !v.is_array()) die("meta.json");
    for (auto& e : v.arr)
      fx.push_back({e.string_or("fid", ""), text_mode ? e.string_or("text", "") : e.string_or("chunk", ""),
                    text_mode ? std::string() : e.string_or("phonemes", "")});
  }
  if (fx.empty()) die("no fixtures");

  const int64_t t_load = now_ns();
  mm_engine_config cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.abi_version = MM_ABI_VERSION;
  cfg.device_kind = MM_DEVICE_CPU;
  cfg.lanes_json = lanes.empty() ? nullptr : lanes.c_str();
  mm_engine* eng = nullptr;
  mm_error err{};
  if (mm_engine_create(&cfg, &eng, &err) != MM_OK) die("mm_engine_create", &err);
  mm_model_desc md{};
  md.struct_size = sizeof md;
  md.name = "vieneu-v3-turbo";
  md.pack = pack.c_str();
  md.options_json = options.c_str();
  mm_model_id model = 0;
  if (mm_model_load(eng, &md, &model, &err) != MM_OK) die("mm_model_load", &err);
  mm_model_info mi{};
  mi.struct_size = sizeof mi;
  mm_model_info_get(eng, model, &mi);
  const int sr = mi.sample_rate;
  const double load_ms = (now_ns() - t_load) / 1e6;
  printf("{\"kind\":\"load\",\"arm\":\"%s\",\"label\":\"%s\",\"load_ms\":%.1f,\"sample_rate\":%d,\"options\":%s,"
         "\"build\":%s,\"VmHWM_kB\":%ld,\"VmRSS_kB\":%ld}\n",
         arm.c_str(), label.c_str(), load_ms, sr, options.c_str(), mm_build_info(), status_kb("VmHWM:"), status_kb("VmRSS:"));
  fflush(stdout);

  auto run1 = [&](const Fixture& f) {
    Result r;
    std::string cj = f.phonemes.empty() ? std::string() : "{\"phonemes\":" + vc::json::quote(f.phonemes) + "}";
    mm_tts_params p{};
    p.struct_size = sizeof p;
    p.flags = MM_REQ_METRICS | (seed_salt ? MM_REQ_SEED : 0u);
    p.seed = seed_salt;
    p.model = model;
    p.text = f.chunk.c_str();
    p.text_len = f.chunk.size();
    p.voice = MM_INVALID_ID;
    p.format = MM_FORMAT_F32;
    p.output = MM_OUTPUT_STREAM;
    p.control_json = cj.empty() ? nullptr : cj.c_str();
    mm_request_id rid = 0;
    const int64_t t0 = now_ns();
    if (mm_tts_submit(eng, &p, &rid, &err) != MM_OK) die("mm_tts_submit", &err);
    bool fin = false;
    mm_event ev[16];
    while (!fin) {
      int32_t got = 0;
      if (mm_poll(eng, ev, 16, 1000, &got) != MM_OK) die("mm_poll");
      const int64_t t = now_ns();
      for (int k = 0; k < got; ++k) {
        const mm_event& e = ev[k];
        if (e.id != rid) continue;
        if (e.kind == MM_EVENT_AUDIO) {
          const float* x = (const float*)e.data;
          r.audio.insert(r.audio.end(), x, x + e.samples);
          r.tl.push_back({(t - t0) / 1e6, r.audio.size()});
          if (r.ttfa_ms < 0 && e.samples > 0) r.ttfa_ms = (t - t0) / 1e6;
        } else if (e.kind == MM_EVENT_METRICS && e.fields_json) {
          r.metrics = e.fields_json;
        } else if (e.kind == MM_EVENT_DONE) {
          r.status = e.status;
          r.total_ms = (t - t0) / 1e6;
          fin = true;
        }
      }
      mm_events_release(eng, ev, got);
    }
    mm_release(eng, rid);
    r.audio_s = (double)r.audio.size() / sr;
    if (r.status != MM_OK) die("request failed");
    return r;
  };
  auto emit = [&](const Fixture& f, const Result& r, bool timed) {
    int nu;
    double stall;
    underruns(r, sr, nu, stall);
    vc::json::Value m;
    std::string e2;
    vc::json::parse(r.metrics, &m, &e2);
    printf("{\"kind\":\"request\",\"arm\":\"%s\",\"label\":\"%s\",\"fixture\":\"%s\",\"timed\":%d,\"T\":%d,"
           "\"prefill_ms\":%.3f,\"ttfa_ms\":%.3f,\"total_ms\":%.3f,\"audio_s\":%.5f,\"rtf\":%.5f,\"frames\":%d,"
           "\"chunks\":%zu,\"codes_fnv\":\"%s\",\"underruns\":%d,\"stall_ms\":%.2f,\"chunk_ms\":[",
           arm.c_str(), label.c_str(), f.id.c_str(), timed ? 1 : 0, (int)m.number_or("T", 0), m.number_or("prefill_ms", -1),
           r.ttfa_ms, r.total_ms, r.audio_s, r.audio_s > 0 ? r.total_ms / 1000.0 / r.audio_s : -1.0,
           (int)m.number_or("frames", 0), r.tl.size(), m.string_or("codes_fnv", "").c_str(), nu, stall);
    for (size_t i = 0; i < r.tl.size(); ++i) printf("%s%.1f", i ? "," : "", r.tl[i].first);
    printf("],\"prof\":%s}\n", r.metrics.c_str());
    fflush(stdout);
  };
  for (int w = 0; w < warmup; ++w) {  // warmups from the END of the list, timed fixtures from the start
    const Fixture& f = fx[fx.size() - 1 - (w % fx.size())];
    emit(f, run1(f), false);
  }
  n = std::min<int>(n, (int)fx.size());
  double sum_total = 0, sum_audio = 0;
  FreqSampler fs;
  fs.start();
  fs.on = true;
  for (int i = 0; i < n; ++i) {
    Result r = run1(fx[i]);
    emit(fx[i], r, true);
    sum_total += r.total_ms / 1000.0;
    sum_audio += r.audio_s;
    if (wav && !out.empty()) {
      write_wav(out + "/" + label + "_" + fx[i].id + ".wav", r.audio, sr);
      if (wav > 1)
        if (FILE* pf = fopen((out + "/" + label + "_" + fx[i].id + ".f32").c_str(), "wb")) {
          fwrite(r.audio.data(), 4, r.audio.size(), pf);
          fclose(pf);
        }
    }
  }
  fs.on = false;
  fs.finish();
  std::string mhz = "[", mx = "[";
  for (int c = 0; c < fs.ncpu; ++c) {
    char b[32];
    snprintf(b, sizeof b, "%s%.0f", c ? "," : "", fs.n ? fs.sum[c] / fs.n / 1000.0 : -1.0);
    mhz += b;
    snprintf(b, sizeof b, "%s%ld", c ? "," : "", fs.maxcfg[c] / 1000);
    mx += b;
  }
  mhz += "]";
  mx += "]";
  std::vector<char> stats(1 << 16, 0);
  size_t slen = 0;
  if (mm_stats_json(eng, stats.data(), stats.size() - 1, &slen) != MM_OK || slen == 0) strcpy(stats.data(), "null");
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  printf("{\"kind\":\"summary\",\"arm\":\"%s\",\"label\":\"%s\",\"n\":%d,\"sum_total_s\":%.4f,\"sum_audio_s\":%.4f,"
         "\"rtf_pooled\":%.5f,\"VmHWM_kB\":%ld,\"maxrss_kB\":%ld,\"utime_s\":%.3f,\"stime_s\":%.3f,"
         "\"mhz_mean\":%s,\"mhz_maxcfg\":%s,\"freq_samples\":%ld,\"stats\":%s}\n",
         arm.c_str(), label.c_str(), n, sum_total, sum_audio, sum_audio > 0 ? sum_total / sum_audio : -1.0,
         status_kb("VmHWM:"), ru.ru_maxrss, ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6,
         ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6, mhz.c_str(), mx.c_str(), fs.n, stats.data());
  fflush(stdout);
  mm_model_unload(eng, model);
  mm_engine_destroy(eng);
  return 0;
}
