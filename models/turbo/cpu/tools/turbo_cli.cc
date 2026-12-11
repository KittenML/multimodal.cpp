// turbo_cli: stage parity against reference goldens (tools/golden.py) and end-to-end synthesis with the C++
// Chatterbox Turbo CPU engine (no Python). Build: the plugin's CMake target turbo_cpu_cli.
//
//   turbo_cli tok   --pack P --golden G            tokenizer + punc_norm vs G/tokens.jsonl
//   turbo_cli flow  --pack P --case G/c0           encoder mu + 2-step meanflow mel vs goldens (same z)
//   turbo_cli hift  --pack P --case G/c0           F0, deterministic source, decode (golden source) vs goldens
//   turbo_cli perth --pack P --case G/c0           Perth vs the reference watermark output
//   turbo_cli synth --pack P --text T --seed S --out x.wav [--no-wm] [--reps N] [--t3-gguf G]
//   turbo_cli batch --pack P --jsonl F --n N --seed S --conc C --outdir D   (concurrent submits; byte checks)
// Common: --t3-cpus 0,1 --render-cpus 0,1,2,3 --slots 16
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../src/engine.h"
#include "multimodal.h"

using namespace vc::turbo_cpu;

namespace {

std::map<std::string, std::string> args;
std::string arg(const std::string& k, const std::string& d = "") {
  auto it = args.find(k);
  return it == args.end() ? d : it->second;
}
std::vector<int> ints(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ','))
    if (!x.empty()) v.push_back(std::stoi(x));
  return v;
}
template <class T>
std::vector<T> read_bin(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  f.seekg(0, std::ios::end);
  const size_t n = static_cast<size_t>(f.tellg()) / sizeof(T);
  f.seekg(0);
  std::vector<T> v(n);
  f.read(reinterpret_cast<char*>(v.data()), n * sizeof(T));
  return v;
}
void write_bin(const std::string& p, const std::vector<float>& v) {
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
}
void write_wav(const std::string& p, const std::vector<float>& w, int rate) {
  std::ofstream f(p, std::ios::binary);
  const uint32_t n = static_cast<uint32_t>(w.size()), bytes = n * 2;
  auto u32 = [&](uint32_t x) { f.write(reinterpret_cast<const char*>(&x), 4); };
  auto u16 = [&](uint16_t x) { f.write(reinterpret_cast<const char*>(&x), 2); };
  f.write("RIFF", 4); u32(36 + bytes); f.write("WAVEfmt ", 8); u32(16); u16(1); u16(1); u32(rate); u32(rate * 2);
  u16(2); u16(16); f.write("data", 4); u32(bytes);
  for (float x : w) {
    double v = std::nearbyint(static_cast<double>(x) * 32768.0);
    v = std::min(32767.0, std::max(-32768.0, v));
    const int16_t s = static_cast<int16_t>(v);
    f.write(reinterpret_cast<const char*>(&s), 2);
  }
}
struct Cmp { double rel_l2, max_abs, snr_db; size_t n; };
Cmp compare(const float* a, const float* ref, size_t n) {
  double num = 0, den = 0, mx = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(a[i]) - ref[i];
    num += d * d;
    den += static_cast<double>(ref[i]) * ref[i];
    mx = std::max(mx, std::fabs(d));
  }
  return {std::sqrt(num / std::max(den, 1e-30)), mx, 10.0 * std::log10(std::max(den, 1e-30) / std::max(num, 1e-30)), n};
}
void print_cmp(const char* name, const Cmp& c) {
  std::printf("{\"check\":\"%s\",\"n\":%zu,\"rel_l2\":%.3e,\"max_abs\":%.3e,\"snr_db\":%.2f}\n", name, c.n, c.rel_l2,
              c.max_abs, c.snr_db);
}

EngineOptions opts() {
  EngineOptions o;
  o.pack = arg("pack");
  o.t3_cpus = ints(arg("t3-cpus", "0,1"));
  o.render_cpus = ints(arg("render-cpus", "0,1,2,3"));
  o.slots = std::stoi(arg("slots", "16"));
  o.t3_gguf = arg("t3-gguf");
  o.render_cpus_busy = ints(arg("render-cpus-busy", ""));
  return o;
}

// minimal JSON string field extraction for tokens.jsonl lines written by golden.py (ensure_ascii=False)
bool json_str(const std::string& line, const std::string& key, std::string* out) {
  Json j;
  if (!Json::parse(line.data(), line.size(), &j, nullptr)) return false;
  const Json* v = j.get(key);
  if (!v || v->kind != Json::Str) return false;
  *out = v->s;
  return true;
}

int cmd_tok() {
  Engine e;
  e.load(opts());
  std::ifstream f(arg("golden") + "/tokens.jsonl");
  std::string line;
  int n = 0, bad_norm = 0, bad_ids = 0;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    Json j;
    if (!Json::parse(line.data(), line.size(), &j, nullptr)) continue;
    const std::string text = j.get("text")->s, norm = j.get("norm")->s;
    std::vector<int32_t> ref;
    for (auto& x : j.get("ids")->a) ref.push_back(static_cast<int32_t>(x.n));
    std::string mynorm;
    std::vector<int32_t> ids;
    e.tokenizer().punc_norm(text, &mynorm);
    e.tokenizer().encode(norm, &ids);
    ++n;
    if (mynorm != norm) {
      if (bad_norm < 5) std::printf("NORM MISMATCH: [%s] -> mine [%s] ref [%s]\n", text.c_str(), mynorm.c_str(), norm.c_str());
      ++bad_norm;
    }
    if (ids != ref) {
      if (bad_ids < 5) {
        std::printf("IDS MISMATCH: [%s]\n mine:", norm.c_str());
        for (int x : ids) std::printf(" %d", x);
        std::printf("\n ref: ");
        for (int x : ref) std::printf(" %d", x);
        std::printf("\n");
      }
      ++bad_ids;
    }
  }
  std::printf("{\"check\":\"tokenizer\",\"n\":%d,\"norm_mismatch\":%d,\"ids_mismatch\":%d}\n", n, bad_norm, bad_ids);
  e.shutdown();
  return bad_norm || bad_ids ? 1 : 0;
}

int cmd_flow() {
  Engine e;
  e.load(opts());
  const std::string c = arg("case");
  auto tok = read_bin<int32_t>(c + "/flow_tokens.i32");
  auto z = read_bin<float>(c + "/z.f32");
  auto mu_ref = read_bin<float>(c + "/mu.f32");
  auto mel_ref = read_bin<float>(c + "/mel.f32");
  std::vector<float> mel, mu;
  const double t0 = now_s();
  const int T2 = e.flow().infer(e.render_team(), tok.data(), static_cast<int>(tok.size()), z.data(), nullptr, &mel, &mu);
  const double t1 = now_s();
  std::printf("{\"flow_ms\":%.1f,\"T2\":%d,\"mel\":%zu,\"mel_ref\":%zu,\"mu\":%zu,\"mu_ref\":%zu}\n", (t1 - t0) * 1e3, T2,
              mel.size(), mel_ref.size(), mu.size(), mu_ref.size());
  if (mu.size() == mu_ref.size()) print_cmp("flow.mu", compare(mu.data(), mu_ref.data(), mu.size()));
  if (mel.size() == mel_ref.size()) print_cmp("flow.mel", compare(mel.data(), mel_ref.data(), mel.size()));
  if (!arg("dump").empty()) write_bin(arg("dump") + "/mel_cpp.f32", mel);
  e.shutdown();
  return 0;
}

int cmd_hift() {
  Engine e;
  e.load(opts());
  const std::string c = arg("case");
  auto mel = read_bin<float>(c + "/mel.f32");
  auto f0_ref = read_bin<float>(c + "/f0.f32");
  auto src_ref = read_bin<float>(c + "/src.f32");
  auto src0_ref = read_bin<float>(c + "/src0.f32");
  auto raw_ref = read_bin<float>(c + "/wav_raw.f32");
  auto fade_ref = read_bin<float>(c + "/wav_fade.f32");
  const int T = static_cast<int>(mel.size() / 80);
  std::vector<float> wav, f0, src, raw;
  // deterministic source path: compares the F0 predictor and SineGen (phase 0, no noise)
  e.hift().infer(e.render_team(), mel.data(), T, nullptr, &wav, nullptr, true, &f0, &src, nullptr);
  if (f0.size() == f0_ref.size()) print_cmp("hift.f0", compare(f0.data(), f0_ref.data(), f0.size()));
  if (src.size() == src0_ref.size()) print_cmp("hift.src0", compare(src.data(), src0_ref.data(), src.size()));
  // decode with the reference's own source
  const double t0 = now_s();
  e.hift().infer(e.render_team(), mel.data(), T, nullptr, &wav, src_ref.data(), false, nullptr, nullptr, &raw);
  const double t1 = now_s();
  std::printf("{\"hift_ms\":%.1f,\"wav\":%zu,\"ref\":%zu}\n", (t1 - t0) * 1e3, raw.size(), raw_ref.size());
  if (raw.size() == raw_ref.size()) print_cmp("hift.wav_raw", compare(raw.data(), raw_ref.data(), raw.size()));
  if (wav.size() == fade_ref.size()) print_cmp("hift.wav_fade", compare(wav.data(), fade_ref.data(), wav.size()));
  e.shutdown();
  return 0;
}

int cmd_perth() {
  Engine e;
  e.load(opts());
  const std::string c = arg("case");
  auto fade = read_bin<float>(c + "/wav_fade.f32");
  auto wm_ref = read_bin<float>(c + "/wm.f32");
  std::vector<float> wm;
  const double t0 = now_s();
  e.perth().apply(e.render_team(), fade, &wm);
  const double t1 = now_s();
  std::printf("{\"perth_ms\":%.1f,\"len\":%zu,\"ref_len\":%zu}\n", (t1 - t0) * 1e3, wm.size(), wm_ref.size());
  const size_t n = std::min(wm.size(), wm_ref.size());
  print_cmp("perth.wm", compare(wm.data(), wm_ref.data(), n));
  // watermark residual alone (wm - input) vs the reference residual
  std::vector<float> r1(n), r2(n);
  for (size_t i = 0; i < n && i < fade.size(); ++i) { r1[i] = wm[i] - fade[i]; r2[i] = wm_ref[i] - fade[i]; }
  print_cmp("perth.residual", compare(r1.data(), r2.data(), std::min(n, fade.size())));
  if (!arg("dump").empty()) write_bin(arg("dump") + "/wm_cpp.f32", wm);
  e.shutdown();
  return 0;
}

struct Waiter {
  std::mutex m;
  std::condition_variable cv;
  int left = 0;
};

int cmd_synth() {
  Engine e;
  const double tl0 = now_s();
  e.load(opts());
  const double tl1 = now_s();
  std::printf("{\"load_s\":%.2f}\n", tl1 - tl0);
  const int reps = std::stoi(arg("reps", "1"));
  const uint64_t seed = std::stoull(arg("seed", "42"));
  for (int rp = 0; rp < reps; ++rp) {
    auto j = std::make_shared<Job>();
    std::string err;
    if (!e.prepare(arg("text"), &j->text_tokens, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    j->seed = seed + rp;
    j->watermark = args.count("no-wm") == 0;
    std::vector<float> wav;
    Waiter w;
    w.left = 1;
    int32_t st = 0;
    j->on_audio = [&](std::vector<float>&& x) { wav = std::move(x); };
    j->on_done = [&](int32_t s, const std::string& m) {
      st = s;
      if (s) std::fprintf(stderr, "done %d %s\n", s, m.c_str());
      std::lock_guard<std::mutex> g(w.m);
      w.left = 0;
      w.cv.notify_all();
    };
    const double t0 = now_s();
    e.submit(j);
    {
      std::unique_lock<std::mutex> g(w.m);
      w.cv.wait(g, [&] { return w.left == 0; });
    }
    const double t1 = now_s();
    std::printf("{\"rep\":%d,\"status\":%d,\"total_s\":%.3f,\"t3_s\":%.3f,\"render_s\":%.3f,\"text_tokens\":%zu,"
                "\"speech_tokens\":%zu,\"audio_s\":%.3f}\n",
                rp, st, t1 - t0, j->t_t3_end - j->t_t3_start, j->t_render_end - j->t_render_start, j->text_tokens.size(),
                j->speech.size(), wav.size() / 24000.0);
    if (!arg("out").empty() && rp == 0) write_wav(arg("out"), wav, 24000);
  }
  e.shutdown();
  return 0;
}

// Concurrent submits of N texts (one per line of a jsonl with "text"), writes f32 outputs: batch-invariance and
// throughput smoke. --seed-base S: request i uses seed S + i.
int cmd_batch() {
  Engine e;
  e.load(opts());
  std::ifstream f(arg("jsonl"));
  std::vector<std::string> texts;
  std::string line;
  const int n = std::stoi(arg("n", "8"));
  while (std::getline(f, line) && static_cast<int>(texts.size()) < n) {
    std::string t;
    if (json_str(line, "text", &t)) texts.push_back(t);
  }
  const int conc = std::stoi(arg("conc", "4"));
  const uint64_t sb = std::stoull(arg("seed-base", "1000"));
  const std::string outdir = arg("outdir", ".");
  std::mutex m;
  std::condition_variable cv;
  int inflight = 0, done = 0;
  const double t0 = now_s();
  std::vector<double> lat(texts.size());
  for (size_t i = 0; i < texts.size(); ++i) {
    {
      std::unique_lock<std::mutex> g(m);
      cv.wait(g, [&] { return inflight < conc; });
      ++inflight;
    }
    auto j = std::make_shared<Job>();
    std::string err;
    if (!e.prepare(texts[i], &j->text_tokens, &err)) { std::fprintf(stderr, "prepare %zu: %s\n", i, err.c_str()); return 2; }
    j->seed = sb + i;
    j->watermark = args.count("no-wm") == 0;
    const double ts = now_s();
    j->on_audio = [&, i](std::vector<float>&& x) { write_bin(outdir + "/out" + std::to_string(i) + ".f32", x); };
    j->on_done = [&, i, ts](int32_t s, const std::string&) {
      std::lock_guard<std::mutex> g(m);
      lat[i] = now_s() - ts;
      if (s) std::fprintf(stderr, "req %zu status %d\n", i, s);
      --inflight;
      ++done;
      cv.notify_all();
    };
    e.submit(j);
  }
  {
    std::unique_lock<std::mutex> g(m);
    cv.wait(g, [&] { return done == static_cast<int>(texts.size()); });
  }
  const double t1 = now_s();
  double sl = 0;
  for (double x : lat) sl += x;
  std::printf("{\"n\":%zu,\"conc\":%d,\"wall_s\":%.2f,\"req_per_s\":%.4f,\"mean_latency_s\":%.2f,\"stats\":%s}\n",
              texts.size(), conc, t1 - t0, texts.size() / (t1 - t0), sl / texts.size(), e.stats_json().c_str());
  e.shutdown();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: turbo_cli tok|flow|hift|perth|synth|batch [--key value]...\n"); return 2; }
  const std::string cmd = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) continue;
    k = k.substr(2);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) args[k] = argv[++i];
    else args[k] = "1";
  }
  try {
    if (cmd == "tok") return cmd_tok();
    if (cmd == "flow") return cmd_flow();
    if (cmd == "hift") return cmd_hift();
    if (cmd == "perth") return cmd_perth();
    if (cmd == "synth") return cmd_synth();
    if (cmd == "batch") return cmd_batch();
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
  std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
  return 2;
}
