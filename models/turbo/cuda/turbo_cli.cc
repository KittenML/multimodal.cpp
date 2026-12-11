// turbo-cli: lab and parity tool for the Turbo CUDA engine (not part of the plugin library).
//   turbo-cli tokenize  --pack DIR --in texts.jsonl --out ids.jsonl          punc_norm + BPE ids per {"text": ...}
//   turbo-cli synth     --pack DIR --text "..." [--seed N] [--no-wm] --out out.wav
//   turbo-cli render-parity --pack DIR --golden DIR                          S3Gen with injected noise vs reference dumps
//   turbo-cli bench     --pack DIR --in texts.jsonl --conc C --n N [--seed S] [--out-dir D]   in-process closed loop
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "engine.h"
#include "pack.h"
#include "s3gen.h"
#include "tokenizer.h"

using nlohmann::json;

namespace {

std::map<std::string, std::string> parse(int argc, char** argv, int from) {
  std::map<std::string, std::string> a;
  for (int i = from; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) continue;
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a[k.substr(2)] = argv[++i];
    else a[k.substr(2)] = "1";
  }
  return a;
}
std::vector<json> read_jsonl(const std::string& p) {
  std::ifstream f(p);
  std::vector<json> v;
  std::string line;
  while (std::getline(f, line))
    if (!line.empty()) v.push_back(json::parse(line));
  return v;
}
template <class T>
std::vector<T> read_bin(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  f.seekg(0, std::ios::end);
  const size_t n = (size_t)f.tellg() / sizeof(T);
  f.seekg(0);
  std::vector<T> v(n);
  f.read(reinterpret_cast<char*>(v.data()), n * sizeof(T));
  return v;
}
template <class T>
void write_bin(const std::string& p, const std::vector<T>& v) {
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}
void write_wav(const std::string& p, const std::vector<int16_t>& pcm) {
  std::ofstream f(p, std::ios::binary);
  auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
  auto u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
  f.write("RIFF", 4); u32(36 + pcm.size() * 2); f.write("WAVE", 4); f.write("fmt ", 4); u32(16); u16(1); u16(1);
  u32(24000); u32(48000); u16(2); u16(16); f.write("data", 4); u32(pcm.size() * 2);
  f.write(reinterpret_cast<const char*>(pcm.data()), pcm.size() * 2);
}
json cmp(const std::vector<float>& a, const std::vector<float>& b) {
  json j;
  j["n_ours"] = a.size();
  j["n_ref"] = b.size();
  const size_t n = std::min(a.size(), b.size());
  double maxd = 0, se = 0, sr = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = (double)a[i] - b[i];
    maxd = std::max(maxd, std::fabs(d));
    se += d * d;
    sr += (double)b[i] * b[i];
  }
  j["max_abs_diff"] = maxd;
  j["snr_db"] = se > 0 ? 10.0 * std::log10(sr / se) : 999.0;
  return j;
}
turbo::EngineConfig cfg_from(std::map<std::string, std::string>& a) {
  turbo::EngineConfig c;
  c.pack_dir = a["pack"];
  if (a.count("max-slots")) c.max_slots = std::stoi(a["max-slots"]);
  if (a.count("render-batch")) c.render_batch = std::stoi(a["render-batch"]);
  if (a.count("render-min")) c.render_min = std::stoi(a["render-min"]);
  if (a.count("render-wait-ms")) c.render_wait_ms = std::stoi(a["render-wait-ms"]);
  if (a.count("kv-gib")) c.kv_gib = std::stod(a["kv-gib"]);
  if (a.count("no-wm")) c.watermark = false;
  if (a.count("no-graphs")) c.graphs = false;
  if (a.count("t3-cublas")) c.t3_cublas = std::stoi(a["t3-cublas"]);
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: turbo-cli tokenize|synth|render-parity|bench ...\n");
    return 2;
  }
  const std::string mode = argv[1];
  auto a = parse(argc, argv, 2);
  try {
    if (mode == "tokenize") {
      turbo::Gpt2Tokenizer tok(a["pack"] + "/tokenizer/tokenizer.json");
      std::ofstream out(a["out"]);
      for (auto& row : read_jsonl(a["in"])) {
        const std::string t = row["text"].get<std::string>();
        json o{{"text", t}, {"norm", turbo::punc_norm(t)}, {"ids", tok.encode(turbo::punc_norm(t))}};
        out << o.dump() << "\n";
      }
      return 0;
    }
    if (mode == "render-parity") {
      turbo::Pack pack(a["pack"] + "/turbo-x-f32.safetensors");
      turbo::S3Gen s3(pack);
      const std::string g = a["golden"];
      json meta = json::parse(std::ifstream(g + "/meta.json"));
      json rep;
      for (auto& c : meta["cases"]) {
        const std::string n = c["name"].get<std::string>();
        turbo::RenderJob job;
        auto toks = read_bin<int32_t>(g + "/" + n + ".tokens.bin");
        job.tokens.assign(toks.begin(), toks.end());
        job.inject_z = read_bin<float>(g + "/" + n + ".z.bin");
        job.inject_no_source_noise = true;
        job.want_debug = true;
        std::vector<turbo::RenderJob*> jobs{&job};
        turbo::RenderStats st;
        s3.render(jobs, &st);
        json r;
        r["mu"] = cmp(job.dbg_mu, read_bin<float>(g + "/" + n + ".mu.bin"));
        r["mel"] = cmp(job.dbg_mel, read_bin<float>(g + "/" + n + ".mel.bin"));
        r["f0"] = cmp(job.dbg_f0, read_bin<float>(g + "/" + n + ".f0.bin"));
        r["wav"] = cmp(job.wav, read_bin<float>(g + "/" + n + ".wav.bin"));
        r["ms"] = {st.encoder_ms, st.estimator_ms, st.hift_ms};
        rep[n] = r;
        write_bin(g + "/" + n + ".ours.wav.bin", job.wav);
        write_bin(g + "/" + n + ".ours.mel.bin", job.dbg_mel);
        std::printf("%s %s\n", n.c_str(), r.dump().c_str());
      }
      if (a.count("batch")) {  // same cases rendered together: rows must match the one-at-a-time renders closely
        std::vector<turbo::RenderJob> jobs(meta["cases"].size());
        std::vector<turbo::RenderJob*> jp;
        size_t i = 0;
        for (auto& c : meta["cases"]) {
          const std::string n = c["name"].get<std::string>();
          auto toks = read_bin<int32_t>(g + "/" + n + ".tokens.bin");
          jobs[i].tokens.assign(toks.begin(), toks.end());
          jobs[i].inject_z = read_bin<float>(g + "/" + n + ".z.bin");
          jobs[i].inject_no_source_noise = true;
          jp.push_back(&jobs[i]);
          ++i;
        }
        turbo::RenderStats st;
        s3.render(jp, &st);
        i = 0;
        for (auto& c : meta["cases"]) {
          const std::string n = c["name"].get<std::string>();
          rep[n]["batched_vs_single_wav"] = cmp(jobs[i].wav, read_bin<float>(g + "/" + n + ".ours.wav.bin"));
          ++i;
        }
        rep["batch_ms"] = {st.encoder_ms, st.estimator_ms, st.hift_ms, st.rows};
      }
      std::ofstream(a.count("report") ? a["report"] : g + "/parity.json") << rep.dump(1);
      return 0;
    }
    if (mode == "synth") {
      turbo::Engine eng(cfg_from(a));
      turbo::Sampling s;
      s.seed = a.count("seed") ? std::stoull(a["seed"]) : 0;
      std::mutex mu;
      std::condition_variable cv;
      bool done = false;
      turbo::Result res;
      std::string err;
      const auto t0 = std::chrono::steady_clock::now();
      int rc = eng.submit(1, a["text"], s,
                          [&](uint64_t, turbo::Result&& r) {
                            std::lock_guard<std::mutex> lk(mu);
                            res = std::move(r);
                            done = true;
                            cv.notify_all();
                          },
                          &err);
      if (rc) {
        std::fprintf(stderr, "submit: %d %s\n", rc, err.c_str());
        return 1;
      }
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return done; });
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (res.status) {
        std::fprintf(stderr, "failed: %d %s\n", res.status, res.error.c_str());
        return 1;
      }
      write_wav(a["out"], res.pcm);
      std::printf("%s\n", json{{"ms", ms}, {"samples", res.pcm.size()}, {"text_tokens", res.n_text_tokens},
                               {"speech_tokens", res.n_speech_tokens}, {"t3_done_ms", res.t_decode_done_ms},
                               {"render_done_ms", res.t_render_done_ms}, {"stats", json::parse(eng.stats_json())}}
                              .dump()
                              .c_str());
      return 0;
    }
    if (mode == "t3-prof") {  // T3 step attribution at several row counts (engine idle: no requests)
      turbo::Engine eng(cfg_from(a));
      json out;
      for (int n : {1, 4, 8, 16, 32}) {
        auto ms = eng.t3_profile(n, 20);
        if (ms.empty()) continue;
        double tot = 0;
        for (float v : ms) tot += v;
        out[std::to_string(n)] = {{"total_ms", tot}, {"embed", ms[0]}, {"ln", ms[1]}, {"qkv", ms[2]}, {"attn", ms[3]},
                                  {"proj", ms[4]}, {"fc", ms[5]}, {"fcp", ms[6]}, {"head_sample", ms[7]}};
      }
      std::printf("%s\n", out.dump().c_str());
      return 0;
    }
    if (mode == "bench") {
      turbo::Engine eng(cfg_from(a));
      auto rows = read_jsonl(a["in"]);
      const int conc = a.count("conc") ? std::stoi(a["conc"]) : 1;
      const int n = a.count("n") ? std::stoi(a["n"]) : (int)rows.size();
      const uint64_t seed = a.count("seed") ? std::stoull(a["seed"]) : 0;
      const std::string outdir = a.count("out-dir") ? a["out-dir"] : "";
      std::mutex mu;
      std::condition_variable cv;
      int next = 0, finished = 0, inflight = 0, failed = 0;
      std::vector<double> lat(n, 0);
      std::vector<std::chrono::steady_clock::time_point> start(n);
      const auto t0 = std::chrono::steady_clock::now();
      std::function<void()> launch;
      launch = [&]() {
        // caller holds mu
        while (inflight < conc && next < n) {
          const int i = next++;
          ++inflight;
          turbo::Sampling s;
          s.seed = seed + (uint64_t)i;
          std::string err;
          start[i] = std::chrono::steady_clock::now();
          const std::string text = rows[i % rows.size()]["text"].get<std::string>();
          int rc = eng.submit((uint64_t)i + 1, text, s,
                              [&, i](uint64_t, turbo::Result&& r) {
                                std::lock_guard<std::mutex> lk(mu);
                                lat[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                                   start[i])
                                             .count();
                                if (r.status) ++failed;
                                else if (!outdir.empty()) write_wav(outdir + "/" + std::to_string(i) + ".wav", r.pcm);
                                ++finished;
                                --inflight;
                                launch();
                                cv.notify_all();
                              },
                              &err);
          if (rc) {
            std::fprintf(stderr, "submit %d: %s\n", i, err.c_str());
            ++failed;
            ++finished;
            --inflight;
          }
        }
      };
      {
        std::unique_lock<std::mutex> lk(mu);
        launch();
        cv.wait(lk, [&] { return finished >= n; });
      }
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::vector<double> l = lat;
      std::sort(l.begin(), l.end());
      std::printf("%s\n", json{{"conc", conc}, {"n", n}, {"wall_s", s}, {"req_per_s", n / s}, {"failed", failed},
                               {"p50_ms", l[l.size() / 2]}, {"p95_ms", l[(size_t)(l.size() * 0.95)]},
                               {"stats", json::parse(eng.stats_json())}}
                              .dump()
                              .c_str());
      return 0;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
  return 2;
}
