// kyh_cli: drive the native Kyutai HIP engine directly (no server): smoke synthesis to WAV, and an engine-only closed
// loop for S0 screens (never a claim: the registered numbers come from multimodal-server + benchmark tooling).
//   kyh_cli --pack DIR --text "Hello there." --out /tmp/x.wav [--seed 1]
//   kyh_cli --pack DIR --fixtures f.jsonl --n 64 --conc 16 [--offset 0] [--wav-dir D] [--rows 64] [--seed-base 0]
// Prints one JSON line with throughput (req/s), first-PCM and completion percentiles, audio seconds and engine stats.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include "kjson.h"
#include "kyutai_engine.h"

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void write_wav(const std::string& path, const std::vector<int16_t>& pcm) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return;
  const uint32_t n = (uint32_t)pcm.size() * 2, rate = 24000, br = 48000;
  const uint16_t one = 1, two = 2, bits = 16;
  const uint32_t sz = 36 + n, fmt = 16;
  std::fwrite("RIFF", 1, 4, f); std::fwrite(&sz, 4, 1, f); std::fwrite("WAVEfmt ", 1, 8, f);
  std::fwrite(&fmt, 4, 1, f); std::fwrite(&one, 2, 1, f); std::fwrite(&one, 2, 1, f);
  std::fwrite(&rate, 4, 1, f); std::fwrite(&br, 4, 1, f); std::fwrite(&two, 2, 1, f); std::fwrite(&bits, 2, 1, f);
  std::fwrite("data", 1, 4, f); std::fwrite(&n, 4, 1, f); std::fwrite(pcm.data(), 2, pcm.size(), f);
  std::fclose(f);
}

struct Req {
  std::string id, text;
  uint64_t seed = 0;
  double t_sub = 0, t_first = 0, t_done = 0;
  std::vector<int16_t> pcm;
  bool done = false, ok = false;
  std::string err;
};

std::mutex mu;
std::condition_variable cv;
int completed = 0;

void on_event(void* user, int kind, const void* data, size_t n) {
  Req* r = static_cast<Req*>(user);
  if (kind == KYH_AUDIO) {
    if (r->t_first == 0) r->t_first = now();
    const int16_t* p = static_cast<const int16_t*>(data);
    r->pcm.insert(r->pcm.end(), p, p + n);
    return;
  }
  std::lock_guard<std::mutex> lk(mu);
  r->t_done = now();
  r->done = true;
  r->ok = kind == KYH_DONE;
  if (kind == KYH_ERROR) r->err.assign(static_cast<const char*>(data), n);
  completed++;
  cv.notify_all();
}

double pct(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const double i = q * (v.size() - 1);
  const size_t lo = (size_t)i;
  const size_t hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (i - lo);
}
}  // namespace

int main(int argc, char** argv) {
  std::string pack, text, out, fixtures, wav_dir, voice;
  int n = 1, conc = 1, offset = 0, rows = 64, graphs = 1;
  uint64_t seed = 1, seed_base = 0;
  bool seed_per_fixture = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--pack") pack = next();
    else if (a == "--text") text = next();
    else if (a == "--out") out = next();
    else if (a == "--fixtures") fixtures = next();
    else if (a == "--wav-dir") wav_dir = next();
    else if (a == "--voice") voice = next();
    else if (a == "--n") n = std::atoi(next().c_str());
    else if (a == "--conc") conc = std::atoi(next().c_str());
    else if (a == "--offset") offset = std::atoi(next().c_str());
    else if (a == "--rows") rows = std::atoi(next().c_str());
    else if (a == "--no-graphs") graphs = 0;
    else if (a == "--seed") seed = std::strtoull(next().c_str(), nullptr, 10);
    else if (a == "--seed-base") { seed_base = std::strtoull(next().c_str(), nullptr, 10); seed_per_fixture = true; }
    else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  std::vector<Req> reqs;
  if (!fixtures.empty()) {
    std::ifstream f(fixtures);
    std::string line;
    int idx = 0;
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      if (idx++ < offset) continue;
      if ((int)reqs.size() >= n) break;
      const kjson::Value j = kjson::parse(line);
      Req r;
      r.id = j.at("id").as_str();
      r.text = j.at("text").as_str();
      r.seed = seed_per_fixture ? seed_base + (uint64_t)reqs.size() : seed;
      if (const kjson::Value* s = j.find("seed")) r.seed = (uint64_t)s->as_int();
      reqs.push_back(std::move(r));
    }
  } else {
    Req r;
    r.id = "text";
    r.text = text;
    r.seed = seed;
    reqs.push_back(std::move(r));
  }
  kyh_options opt{};
  opt.max_rows = rows;
  opt.use_graphs = graphs;
  char err[1024] = {0};
  const double t_load = now();
  kyh_engine* e = kyh_create(pack.c_str(), voice.empty() ? nullptr : "*", &opt, err, sizeof err);
  if (!e) {
    std::fprintf(stderr, "create failed: %s\n", err);
    return 1;
  }
  const double load_s = now() - t_load;
  const double t0 = now();
  size_t next_i = 0;
  int submitted = 0;
  {
    std::unique_lock<std::mutex> lk(mu);
    while (completed < (int)reqs.size()) {
      while (next_i < reqs.size() && submitted - completed < conc) {
        Req& r = reqs[next_i++];
        r.t_sub = now();
        lk.unlock();
        const uint64_t id = kyh_submit_voice(e, r.text.data(), r.text.size(), voice.empty() ? nullptr : voice.c_str(),
                                             1, r.seed, on_event, &r, err, sizeof err);
        lk.lock();
        submitted++;
        if (!id) {
          r.done = true;
          r.err = err;
          completed++;
        }
      }
      cv.wait(lk);
    }
  }
  const double wall = now() - t0;
  std::vector<double> first, comp, rtf;
  double audio_s = 0;
  int ok = 0;
  for (size_t i = 0; i < reqs.size(); i++) {
    const Req& r = reqs[i];
    if (!r.ok) {
      std::fprintf(stderr, "request %s failed: %s\n", r.id.c_str(), r.err.c_str());
      continue;
    }
    ok++;
    const double dur = r.pcm.size() / 24000.0;
    audio_s += dur;
    first.push_back((r.t_first - r.t_sub) * 1e3);
    comp.push_back(r.t_done - r.t_sub);
    if (dur > 0) rtf.push_back((r.t_done - r.t_first) / dur);
    if (!wav_dir.empty()) write_wav(wav_dir + "/" + r.id + ".wav", r.pcm);
  }
  if (!out.empty() && !reqs.empty()) write_wav(out, reqs[0].pcm);
  char stats[4096];
  kyh_stats(e, stats, sizeof stats);
  std::printf(
      "{\"n\":%zu,\"ok\":%d,\"conc\":%d,\"wall_s\":%.3f,\"req_per_s\":%.4f,\"audio_s\":%.2f,\"load_s\":%.1f,"
      "\"first_pcm_ms\":{\"p50\":%.1f,\"p95\":%.1f},\"completion_s\":{\"p50\":%.3f,\"p95\":%.3f},"
      "\"rtf_after_first\":{\"p50\":%.3f,\"p95\":%.3f},\"engine\":%s}\n",
      reqs.size(), ok, conc, wall, ok / wall, audio_s, load_s, pct(first, 0.5), pct(first, 0.95), pct(comp, 0.5),
      pct(comp, 0.95), pct(rtf, 0.5), pct(rtf, 0.95), stats);
  kyh_destroy(e);
  return ok == (int)reqs.size() ? 0 : 3;
}
