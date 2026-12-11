// kyutai_cli: drive the Kyutai CPU engine directly (no server) for parity checks and S0/S1 screens.
//   kyutai_cli --pack DIR --assets DIR --fixtures F.jsonl [--out DIR] [--concurrency C] [--max-batch B]
//              [--lm-threads N --lm-cpus 1,2,3,4 --mimi-threads M --mimi-cpus 5] [--seed S] [--limit K]
// Fixtures: JSON lines with "id", "text" and optional "seed". Closed loop: keeps C requests in flight.
// Writes <out>/<id>.pcm (int16 LE, 24 kHz) and prints one JSON line per request plus a summary line.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "../src/engine.h"

using json = nlohmann::json;
using namespace mm_kyutai;

int main(int argc, char** argv) {
  EngineConfig cfg;
  std::string fixtures, out;
  int64_t conc = 1, limit = -1;
  int64_t seed = -1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--pack") cfg.pack_dir = nx();
    else if (a == "--assets") cfg.assets_dir = nx();
    else if (a == "--fixtures") fixtures = nx();
    else if (a == "--out") out = nx();
    else if (a == "--concurrency") conc = std::stoll(nx());
    else if (a == "--max-batch") cfg.max_batch = std::stoll(nx());
    else if (a == "--lm-threads") cfg.lm_threads = std::stoi(nx());
    else if (a == "--lm-cpus") cfg.lm_cpus = nx();
    else if (a == "--mimi-threads") cfg.mimi_threads = std::stoi(nx());
    else if (a == "--mimi-cpus") cfg.mimi_cpus = nx();
    else if (a == "--seed") seed = std::stoll(nx());
    else if (a == "--limit") limit = std::stoll(nx());
    else if (a == "--quant") cfg.quant = nx();
    else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  std::vector<json> fx;
  {
    std::ifstream f(fixtures);
    std::string line;
    while (std::getline(f, line))
      if (!line.empty()) fx.push_back(json::parse(line));
  }
  if (limit >= 0 && static_cast<int64_t>(fx.size()) > limit) fx.resize(limit);
  const auto tl0 = std::chrono::steady_clock::now();
  Engine eng(cfg);
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
  std::fprintf(stderr, "engine loaded in %.2f s\n", load_s);
  std::mutex mu;
  std::condition_variable cv;
  int64_t inflight = 0, done = 0, errors = 0;
  double audio_total = 0;
  const auto t0 = std::chrono::steady_clock::now();
  auto secs = [&](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(t - t0).count(); };
  struct Track {
    std::vector<int16_t> pcm;
    double t_sub = 0, t_first = -1;
  };
  std::vector<Track> tr(fx.size());
  size_t next = 0;
  std::unique_lock<std::mutex> lk(mu);
  while (done < static_cast<int64_t>(fx.size())) {
    while (inflight < conc && next < fx.size()) {
      const size_t k = next++;
      auto req = std::make_shared<Request>();
      req->id = k + 1;
      req->text = fx[k]["text"].get<std::string>();
      req->seed = seed >= 0 ? static_cast<uint64_t>(seed) : fx[k].value("seed", 0ULL);
      tr[k].t_sub = secs(std::chrono::steady_clock::now());
      req->on_audio = [&, k](const int16_t* p, size_t n) {
        if (tr[k].t_first < 0) tr[k].t_first = secs(std::chrono::steady_clock::now());
        tr[k].pcm.insert(tr[k].pcm.end(), p, p + n);
      };
      req->on_done = [&, k](int code, const std::string& msg) {
        const double t = secs(std::chrono::steady_clock::now());
        const double audio = tr[k].pcm.size() / 24000.0;
        if (!out.empty()) {
          std::ofstream o(out + "/" + fx[k]["id"].get<std::string>() + ".pcm", std::ios::binary);
          o.write(reinterpret_cast<const char*>(tr[k].pcm.data()), tr[k].pcm.size() * 2);
        }
        json j = {{"id", fx[k]["id"]}, {"code", code}, {"msg", msg}, {"audio_s", audio}, {"submit_s", tr[k].t_sub},
                  {"first_s", tr[k].t_first - tr[k].t_sub}, {"wall_s", t - tr[k].t_sub},
                  {"rtf", audio > 0 ? (t - tr[k].t_sub) / audio : 0.0}};
        std::printf("%s\n", j.dump().c_str());
        std::fflush(stdout);
        std::lock_guard<std::mutex> g(mu);
        --inflight;
        ++done;
        if (code != 0) ++errors;
        audio_total += audio;
        tr[k].pcm.clear();
        tr[k].pcm.shrink_to_fit();
        cv.notify_all();
      };
      std::string err;
      ++inflight;
      lk.unlock();
      const bool ok = eng.submit(req, &err);
      lk.lock();
      if (!ok) {
        std::fprintf(stderr, "submit failed: %s\n", err.c_str());
        --inflight;
        ++done;
        ++errors;
      }
    }
    cv.wait(lk);
  }
  const double wall = secs(std::chrono::steady_clock::now());
  const auto& st = eng.stats();
  json s = {{"summary", true}, {"requests", fx.size()}, {"errors", errors}, {"wall_s", wall},
            {"req_per_s", fx.size() / wall}, {"audio_s", audio_total}, {"load_s", load_s},
            {"steps", st.steps.load()}, {"rows_steps", st.rows_steps.load()},
            {"lm_ms_per_step", st.steps ? st.lm_ns.load() / 1e6 / st.steps.load() : 0.0},
            {"mimi_ms_per_call", st.mimi_calls ? st.mimi_ns.load() / 1e6 / st.mimi_calls.load() : 0.0},
            {"mimi_calls", st.mimi_calls.load()},
            {"embed_ms", st.steps ? st.embed_ns.load() / 1e6 / st.steps.load() : 0.0},
            {"backbone_ms", st.steps ? st.backbone_ns.load() / 1e6 / st.steps.load() : 0.0},
            {"text_ms", st.steps ? st.text_ns.load() / 1e6 / st.steps.load() : 0.0},
            {"dep_ms_per_full_step", st.dep_steps ? st.dep_ns.load() / 1e6 / st.dep_steps.load() : 0.0}, {"frames", st.frames.load()},
            {"concurrency", conc}, {"max_batch", cfg.max_batch}};
  std::printf("%s\n", s.dump().c_str());
  lk.unlock();
  eng.shutdown();
  return errors ? 1 : 0;
}
