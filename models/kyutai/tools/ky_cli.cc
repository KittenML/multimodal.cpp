// ky_cli: development driver for the Kyutai C++ engine (rented hosts only; never in the serving path).
//   ky_cli entries --pack P --fixtures F.jsonl            token entries per fixture line (JSONL) for parity
//   ky_cli parity  --pack P --dump D --rows 1,16,64       teacher-forced logits vs the moshi reference dump
//   ky_cli mimi    --pack P --dump D --rows 1,16          Mimi streaming decode vs the reference PCM
//   ky_cli micro   --pack P [--iters 20]                  graph timings per program and bucket (engine-timed screen)
//   ky_cli synth   --pack P --text "..." --out a.wav [--seed N]
//   ky_cli bench   --pack P --fixtures F.jsonl --conc 1,4,16,64 --n 64 [--warmup 4] [--out-dir D]
//                  closed loop inside the process (engine-timed screen; claims use the external harness)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "../cuda/engine.h"
#include "../cuda/json_min.h"

using namespace kyutai;
using Clock = std::chrono::steady_clock;

static std::map<std::string, std::string> parse_args(int argc, char** argv, int from) {
  std::map<std::string, std::string> a;
  for (int i = from; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) == 0) {
      std::string v = (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) ? argv[++i] : "1";
      a[k.substr(2)] = v;
    }
  }
  return a;
}
static std::vector<int> ints(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ',')) v.push_back(std::stoi(t));
  return v;
}
static std::vector<std::string> fixture_texts(const std::string& path) {
  std::ifstream f(path);
  std::vector<std::string> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    out.push_back(mj::parse(line)["text"].str());
  }
  return out;
}
static void write_wav(const std::string& path, const std::vector<int16_t>& pcm, int rate) {
  FILE* f = fopen(path.c_str(), "wb");
  const uint32_t data = (uint32_t)pcm.size() * 2, riff = 36 + data, fmt = 16, br = rate * 2;
  const uint16_t pcmf = 1, ch = 1, ba = 2, bits = 16;
  fwrite("RIFF", 1, 4, f);
  fwrite(&riff, 4, 1, f);
  fwrite("WAVEfmt ", 1, 8, f);
  fwrite(&fmt, 4, 1, f);
  fwrite(&pcmf, 2, 1, f);
  fwrite(&ch, 2, 1, f);
  fwrite(&rate, 4, 1, f);
  fwrite(&br, 4, 1, f);
  fwrite(&ba, 2, 1, f);
  fwrite(&bits, 2, 1, f);
  fwrite("data", 1, 4, f);
  fwrite(&data, 4, 1, f);
  fwrite(pcm.data(), 2, pcm.size(), f);
  fclose(f);
}

struct Collect : RequestSink {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<int16_t> pcm;
  bool done = false;
  int status = 0;
  std::string msg, stats;
  Clock::time_point t0, t_first;
  bool got_first = false;
  bool keep = true;
  std::function<void(Collect*)> on_finish;
  bool on_audio(const int16_t* p, int n, int64_t) override {
    std::lock_guard<std::mutex> lk(mu);
    if (!got_first) {
      got_first = true;
      t_first = Clock::now();
    }
    if (keep) pcm.insert(pcm.end(), p, p + n);
    else pcm.resize(pcm.size() + n);
    return true;
  }
  void on_done(int st, const std::string& m, int64_t, const std::string& s) override {
    {
      std::lock_guard<std::mutex> lk(mu);
      status = st;
      msg = m;
      stats = s;
      done = true;
    }
    cv.notify_all();
    if (on_finish) on_finish(this);
  }
  void wait() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return done; });
  }
};

static double pct(std::vector<double> v, double q) {
  if (v.empty()) return -1;
  std::sort(v.begin(), v.end());
  const double pos = q * (v.size() - 1);
  const size_t i = (size_t)pos;
  const double f = pos - i;
  return i + 1 < v.size() ? v[i] * (1 - f) + v[i + 1] * f : v[i];
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: ky_cli {entries|parity|mimi|micro|synth|bench} --pack DIR ...\n");
    return 2;
  }
  const std::string mode = argv[1];
  auto a = parse_args(argc, argv, 2);
  if (!a.count("pack")) {
    fprintf(stderr, "--pack DIR is required\n");
    return 2;
  }
  EngineOptions o;
  o.pack_dir = a["pack"];
  o.graphs = !(mode == "parity" || mode == "mimi" || mode == "entries") && !a.count("no-graphs");
  o.keep_logits = mode == "parity";
  if (a.count("max-rows")) o.max_rows = std::stoi(a["max-rows"]);
  if (a.count("buckets")) o.buckets = ints(a["buckets"]);
  if (a.count("lead-policy")) o.lead_policy = std::stoi(a["lead-policy"]) != 0;
  if (a.count("overlap")) o.overlap_mimi = std::stoi(a["overlap"]) != 0;
  if (a.count("gemv")) o.gemv = std::stoi(a["gemv"]) != 0;
  if (a.count("kv-pages")) o.kv_pages = std::stoi(a["kv-pages"]);
  if (a.count("cross-splitk")) o.cross_splitk = std::stoi(a["cross-splitk"]) != 0;
  if (a.count("lead-max-k")) o.lead_max_k = std::stoi(a["lead-max-k"]);
  if (a.count("lead-rtf-cap")) o.lead_rtf_cap = std::stod(a["lead-rtf-cap"]);
  if (a.count("lead-rowmap")) o.lead_rowmap = std::stoi(a["lead-rowmap"]) != 0;
  if (a.count("lead-latency")) o.lead_latency = std::stoi(a["lead-latency"]) != 0;
  if (a.count("lead-latency-max-rows")) o.lead_latency_max_rows = std::stoi(a["lead-latency-max-rows"]);
  const auto t_load = Clock::now();
  std::string err;
  auto eng = Engine::create(o, &err);
  if (!eng) {
    fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }
  const double load_s = std::chrono::duration<double>(Clock::now() - t_load).count();
  fprintf(stderr, "loaded in %.1f s, device bytes %.2f GB, stats %s\n", load_s, eng->info().device_bytes / 1e9,
          eng->stats_json().c_str());

  if (mode == "entries") {
    for (auto& t : fixture_texts(a["fixtures"])) printf("%s\n", eng->entries_json(t).c_str());
    return 0;
  }
  if (mode == "parity") {
    for (int r : ints(a.count("rows") ? a["rows"] : "1")) {
      std::string res = eng->parity(a["dump"], r, &err);
      if (res.empty()) {
        fprintf(stderr, "parity failed: %s\n", err.c_str());
        return 1;
      }
      printf("%s\n", res.c_str());
      fflush(stdout);
    }
    return 0;
  }
  if (mode == "mimi") {
    for (int r : ints(a.count("rows") ? a["rows"] : "1")) {
      std::string res = eng->mimi_parity(a["dump"], r, &err);
      if (res.empty()) {
        fprintf(stderr, "mimi parity failed: %s\n", err.c_str());
        return 1;
      }
      printf("%s\n", res.c_str());
      fflush(stdout);
    }
    return 0;
  }
  if (mode == "micro") {
    printf("%s\n", eng->microbench(a.count("iters") ? std::stoi(a["iters"]) : 20).c_str());
    return 0;
  }
  eng->start();
  if (mode == "synth") {
    auto c = std::make_shared<Collect>();
    SubmitParams p;
    p.text = a["text"];
    if (a.count("seed")) {
      p.seed = std::stoull(a["seed"]);
      p.has_seed = true;
    }
    c->t0 = Clock::now();
    int code = 0;
    if (!eng->submit(p, c, &err, &code)) {
      fprintf(stderr, "submit failed (%d): %s\n", code, err.c_str());
      return 1;
    }
    c->wait();
    const double ttfa = std::chrono::duration<double>(c->t_first - c->t0).count();
    const double tot = std::chrono::duration<double>(Clock::now() - c->t0).count();
    write_wav(a.count("out") ? a["out"] : "out.wav", c->pcm, eng->info().sample_rate);
    printf("{\"status\":%d,\"msg\":%s,\"samples\":%zu,\"ttfa_ms\":%.1f,\"total_s\":%.3f,\"stats\":%s}\n", c->status,
           mj::quote(c->msg).c_str(), c->pcm.size(), ttfa * 1e3, tot, c->stats.c_str());
    eng->stop();
    return c->status == 0 ? 0 : 1;
  }
  if (mode == "bench") {
    auto texts = fixture_texts(a["fixtures"]);
    const int n = a.count("n") ? std::stoi(a["n"]) : 64;
    const int warm = a.count("warmup") ? std::stoi(a["warmup"]) : 4;
    const std::string out_dir = a.count("out-dir") ? a["out-dir"] : "";
    printf("[");
    bool firstc = true;
    for (int conc : ints(a.count("conc") ? a["conc"] : "1,4,16,64")) {
      // warm-up (excluded)
      for (int i = 0; i < warm; ++i) {
        auto c = std::make_shared<Collect>();
        SubmitParams p;
        p.text = texts[i % texts.size()];
        int code;
        eng->submit(p, c, &err, &code);
        c->wait();
      }
      std::mutex mu;
      std::condition_variable cv;
      int next = 0, finished = 0;
      std::vector<std::shared_ptr<Collect>> all(n);
      std::vector<double> ttfa(n, -1), lat(n, -1), dur(n, 0);
      std::vector<int> status(n, -1);
      const auto t0 = Clock::now();
      std::function<void()> launch;
      std::function<void(int)> submit_one = [&](int i) {
        auto c = std::make_shared<Collect>();
        c->keep = !out_dir.empty();
        all[i] = c;
        c->t0 = Clock::now();
        c->on_finish = [&, i](Collect* cc) {
          const auto t = Clock::now();
          lat[i] = std::chrono::duration<double>(t - cc->t0).count();
          ttfa[i] = cc->got_first ? std::chrono::duration<double>(cc->t_first - cc->t0).count() : -1;
          dur[i] = cc->pcm.size() / (double)eng->info().sample_rate;
          status[i] = cc->status;
          if (cc->status != 0) fprintf(stderr, "request %d failed: %d %s %s\n", i, cc->status, cc->msg.c_str(), cc->stats.c_str());
          int nx = -1;
          {
            std::lock_guard<std::mutex> lk(mu);
            ++finished;
            if (next < n) nx = next++;
          }
          cv.notify_all();
          if (nx >= 0) submit_one(nx);
        };
        SubmitParams p;
        p.text = texts[i % texts.size()];
        p.seed = (uint64_t)i;
        p.has_seed = true;
        int code;
        if (!eng->submit(p, c, &err, &code)) {
          fprintf(stderr, "submit failed: %s\n", err.c_str());
          std::lock_guard<std::mutex> lk(mu);
          ++finished;
          cv.notify_all();
        }
      };
      {
        std::vector<int> first;
        {
          std::lock_guard<std::mutex> lk(mu);
          while (next < std::min(conc, n)) first.push_back(next++);
        }
        for (int i : first) submit_one(i);
      }
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return finished >= n; });
      }
      const double wall = std::chrono::duration<double>(Clock::now() - t0).count();
      int ok = 0;
      double audio = 0;
      std::vector<double> rtf;
      for (int i = 0; i < n; ++i) {
        ok += status[i] == 0;
        audio += dur[i];
        if (dur[i] > 0) rtf.push_back((lat[i] - ttfa[i]) / dur[i]);
      }
      if (!out_dir.empty())
        for (int i = 0; i < n; ++i)
          write_wav(out_dir + "/c" + std::to_string(conc) + "-" + std::to_string(i) + ".wav", all[i]->pcm,
                    eng->info().sample_rate);
      printf("%s{\"conc\":%d,\"n\":%d,\"ok\":%d,\"wall_s\":%.3f,\"req_s\":%.4f,\"ttfa_p50_ms\":%.1f,"
             "\"ttfa_p95_ms\":%.1f,\"lat_p50_s\":%.3f,\"audio_s\":%.1f,\"rtf_p95\":%.3f}",
             firstc ? "" : ",\n", conc, n, ok, wall, ok / wall, pct(ttfa, 0.5) * 1e3, pct(ttfa, 0.95) * 1e3,
             pct(lat, 0.5), audio, pct(rtf, 0.95));
      fflush(stdout);
      firstc = false;
    }
    printf("]\n{\"stats\":%s}\n", eng->stats_json().c_str());
    eng->stop();
    return 0;
  }
  fprintf(stderr, "unknown mode %s\n", mode.c_str());
  return 2;
}
