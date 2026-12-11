// mithi_cuda_cli - parity and screen tool for the Mithi CUDA backend. Never in the serving path.
//
//   teacher: decoder parity with the reference's own writer codes (goldens from tools/convert_pack.py):
//     mithi_cuda_cli teacher --pack mithi.vcmp --golden DIR [--n N] [--trace-dir DIR]
//     -> one JSON line per piece: SNR (dB) and max |diff| of our float audio vs the reference's
//   run: full engine (front-end helpers, batched writer, decoders), fixtures JSONL ({"id","text"}):
//     mithi_cuda_cli run --pack P --assets A --helper-script S [--helper-python PY] --fixtures F [--start S] [--n N]
//                        [--conc C] [--out DIR] [--voice charvi] [--lang en] [--decoders 2] [--helpers 2]
//     -> DIR/<id>.pcm (s16le 24 kHz), DIR/codes.jsonl (per piece: dec_ids + P5 codes), summary JSON on stdout
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>

#include <nlohmann/json.hpp>

#include "mc_model.h"
#include "mithi/engine.h"

namespace mithi {
std::unique_ptr<Engine> create_cuda_engine(const EngineConfig& cfg, const std::string& options_json, int device,
                                           std::string* err);
}

using json = nlohmann::json;

static std::map<std::string, std::string> parse_args(int argc, char** argv, int from) {
  std::map<std::string, std::string> a;
  for (int i = from; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) == 0) {
      k = k.substr(2);
      if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a[k] = argv[++i];
      else a[k] = "1";
    }
  }
  return a;
}

template <class T>
static bool read_bin(const std::string& path, std::vector<T>* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  f.seekg(0, std::ios::end);
  const size_t n = (size_t)f.tellg();
  f.seekg(0);
  out->resize(n / sizeof(T));
  f.read(reinterpret_cast<char*>(out->data()), (std::streamsize)n);
  return true;
}

static void write_bin(const std::string& path, const void* p, size_t bytes) {
  std::ofstream f(path, std::ios::binary);
  f.write(static_cast<const char*>(p), (std::streamsize)bytes);
}

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int teacher(std::map<std::string, std::string>& a) {
  using namespace mithi_cuda;
  Model m;
  Options o;
  std::string err;
  if (!m.load(a["pack"], o, &err)) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  Decoder dec(&m);
  const std::string gd = a["golden"];
  std::ifstream f(gd + "/index.json");
  json idx = json::parse(f);
  const int n = a.count("n") ? std::stoi(a["n"]) : (int)idx.size();
  const std::string tdir = a.count("trace-dir") ? a["trace-dir"] : "";
  double worst = 1e9;
  int count = 0;
  for (int i = 0; i < n && i < (int)idx.size(); ++i) {
    const json& e = idx[i];
    const std::string name = e["name"].get<std::string>();
    std::vector<int32_t> ids, c12;
    std::vector<float> ref;
    if (!read_bin(gd + "/" + name + ".dec_ids.i32", &ids) || !read_bin(gd + "/" + name + ".codes.i32", &c12) ||
        !read_bin(gd + "/" + name + ".audio.f32", &ref)) {
      std::fprintf(stderr, "missing golden binaries for %s\n", name.c_str());
      return 1;
    }
    PieceCodes pc;
    pc.dec_ids.assign(ids.begin(), ids.end());
    const int N = (int)ids.size();
    pc.codes.resize(N);
    for (int t = 0; t < N; ++t) {
      pc.codes[t][0] = c12[t * 12 + 0];
      pc.codes[t][1] = 1;   // VOICED is not in the P5 output; decode() never reads it
      for (int j = 1; j < 12; ++j) pc.codes[t][j + 1] = c12[t * 12 + j];
    }
    pc.draws = e["n_draws"].get<int>();
    const auto& vs = m.voices();
    const int voice = (int)(std::find(vs.begin(), vs.end(), e["voice"].get<std::string>()) - vs.begin());
    DecodeOut out;
    std::map<std::string, std::vector<float>> tr;
    const double t0 = now_ms();
    if (!dec.run(pc, voice, e["ps_len"].get<int>(), e["seed"].get<unsigned long long>(), &out, &err,
                 tdir.empty() ? nullptr : &tr)) {
      std::fprintf(stderr, "decode %s: %s\n", name.c_str(), err.c_str());
      return 1;
    }
    const double ms = now_ms() - t0;
    double se = 0, ss = 0, mx = 0;
    const size_t L = std::min(out.audio.size(), ref.size());
    for (size_t k = 0; k < L; ++k) {
      const double d = (double)out.audio[k] - ref[k];
      se += d * d;
      ss += (double)ref[k] * ref[k];
      mx = std::max(mx, std::abs(d));
    }
    const double snr = se > 0 ? 10 * std::log10(ss / se) : 999;
    worst = std::min(worst, snr);
    ++count;
    json j{{"name", name}, {"len", out.audio.size()}, {"ref_len", ref.size()}, {"snr_db", snr}, {"max_abs", mx},
           {"ms", ms}, {"ms_te", out.ms_te}, {"ms_gen", out.ms_gen}};
    std::printf("%s\n", j.dump().c_str());
    std::fflush(stdout);
    if (!tdir.empty()) {
      for (auto& kv : tr) write_bin(tdir + "/" + name + "." + kv.first + ".f32", kv.second.data(), kv.second.size() * 4);
      write_bin(tdir + "/" + name + ".audio.f32", out.audio.data(), out.audio.size() * 4);
    }
  }
  std::printf("%s\n", json{{"summary", "teacher"}, {"pieces", count}, {"worst_snr_db", worst}}.dump().c_str());
  return 0;
}

static int run(std::map<std::string, std::string>& a) {
  mithi::EngineConfig cfg;
  cfg.pack_dir = a["pack"];
  cfg.assets_dir = a["assets"];
  cfg.helper_python = a.count("helper-python") ? a["helper-python"] : "python3";
  cfg.helper_script = a["helper-script"];
  cfg.helpers = a.count("helpers") ? std::stoi(a["helpers"]) : 2;
  cfg.trace = true;
  json opts;
  opts["decoder_threads"] = a.count("decoders") ? std::stoi(a["decoders"]) : 2;
  if (a.count("check-every")) opts["check_every"] = std::stoi(a["check-every"]);
  if (a.count("no-graphs")) opts["graphs"] = false;
  std::string err;
  const double tl = now_ms();
  auto eng = mithi::create_cuda_engine(cfg, opts.dump(), 0, &err);
  if (!eng) {
    std::fprintf(stderr, "engine: %s\n", err.c_str());
    return 1;
  }
  const double load_ms = now_ms() - tl;
  std::vector<json> fx;
  {
    std::ifstream f(a["fixtures"]);
    std::string line;
    while (std::getline(f, line))
      if (!line.empty()) fx.push_back(json::parse(line));
  }
  const int start = a.count("start") ? std::stoi(a["start"]) : 0;
  const int n = std::min<int>(a.count("n") ? std::stoi(a["n"]) : (int)fx.size() - start, (int)fx.size() - start);
  const int conc = a.count("conc") ? std::stoi(a["conc"]) : 1;
  const int reps = a.count("reps") ? std::stoi(a["reps"]) : 1;
  const std::string outdir = a.count("out") ? a["out"] : "";
  std::mutex mu;
  std::condition_variable cv;
  int inflight = 0, next = 0, done_n = 0, fails = 0;
  std::vector<double> lat;
  std::ofstream codes_f;
  if (!outdir.empty()) codes_f.open(outdir + "/codes.jsonl");
  const double t0 = now_ms();
  std::unique_lock<std::mutex> lk(mu);
  const int total = n * reps;
  while (done_n < total) {
    while (next < total && inflight < conc) {
      const json& f = fx[start + (next % n)];
      const std::string id = f.contains("id") ? f["id"].get<std::string>() : std::to_string(start + next % n);
      mithi::Request r;
      r.text = f["text"].get<std::string>();
      r.lang = a.count("lang") ? a["lang"] : "en";
      r.voice = a.count("voice") ? a["voice"] : "charvi";
      if (a.count("seed")) r.seed = std::stoull(a["seed"]);
      if (f.contains("seed") && f["seed"].is_number_integer()) r.seed = f["seed"].get<unsigned long long>();
      const double ts = now_ms();
      const bool first_rep = next < n;
      ++inflight;
      ++next;
      uint64_t rid;
      int http;
      std::string code, msg;
      lk.unlock();
      const bool ok = eng->submit(r, [&, id, ts, first_rep](int st, const std::string& c, const std::string& m,
                                                            mithi::Result&& res) {
        std::lock_guard<std::mutex> g(mu);
        if (st != 200) {
          ++fails;
          std::fprintf(stderr, "request %s failed: %d %s %s\n", id.c_str(), st, c.c_str(), m.c_str());
        } else {
          lat.push_back(now_ms() - ts);
          if (!outdir.empty() && first_rep) {
            write_bin(outdir + "/" + id + ".pcm", res.pcm.data(), res.pcm.size() * 2);
            json j{{"id", id}, {"dec_ids", res.dec_ids}, {"codes", res.codes}, {"timing", json::parse(res.timing_json)}};
            codes_f << j.dump() << "\n";
          }
        }
        --inflight;
        ++done_n;
        cv.notify_all();
      }, &rid, &http, &code, &msg);
      lk.lock();
      if (!ok) {
        std::fprintf(stderr, "submit %s: %d %s %s\n", id.c_str(), http, code.c_str(), msg.c_str());
        --inflight;
        ++done_n;
        ++fails;
      }
    }
    cv.wait(lk, [&] { return (next < total && inflight < conc) || done_n >= total; });
  }
  const double wall = now_ms() - t0;
  lk.unlock();
  std::sort(lat.begin(), lat.end());
  auto pct = [&](double p) { return lat.empty() ? 0.0 : lat[std::min(lat.size() - 1, (size_t)(p * lat.size()))]; };
  json s{{"summary", "run"}, {"n", total}, {"conc", conc}, {"fails", fails}, {"wall_s", wall / 1000},
         {"req_per_s", total / (wall / 1000)}, {"p50_ms", pct(0.5)}, {"p95_ms", pct(0.95)}, {"load_ms", load_ms},
         {"stats", json::parse(eng->stats_json())}};
  std::printf("%s\n", s.dump().c_str());
  eng->shutdown();
  return fails ? 2 : 0;
}

// writer step micro-benchmark: B rows of the first golden piece (phoneme-only path), graph replay timing
static int wbench(std::map<std::string, std::string>& a) {
  using namespace mithi_cuda;
  Model m;
  Options o;
  std::string err;
  if (!m.load(a["pack"], o, &err)) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  std::ifstream f(a["golden"] + "/index.json");
  json idx = json::parse(f);
  PieceIn pin;
  pin.ids = idx[0]["ids"].get<std::vector<int>>();
  if (pin.ids.size() > 60) pin.ids.resize(60);   // 64 rows x 60 tokens fit one prefill batch
  pin.tok_word.assign(pin.ids.size(), -1);
  pin.has_words = false;
  pin.n_ps = idx[0]["ps_len"].get<int>();
  for (int B : {1, 2, 4, 8, 16, 32, 64}) {
    Writer w(&m);
    if (!w.init(&err)) {
      std::fprintf(stderr, "writer: %s\n", err.c_str());
      return 1;
    }
    std::vector<const PieceIn*> ins(B, &pin);
    std::vector<int> slots(B), spk(B, 1), lang(B, 1);
    std::vector<unsigned long long> seeds(B, 0);
    for (int i = 0; i < B; ++i) slots[i] = i;
    w.admit(ins, slots, spk, lang, seeds);
    w.steps(2, B - 1);   // capture + warm
    cudaStreamSynchronize(w.stream());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int n = 40;
    cudaEventRecord(e0, w.stream());
    w.steps(n, B - 1);
    cudaEventRecord(e1, w.stream());
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("%s\n", json{{"B", B}, {"ms_per_step", ms / n}, {"us_per_row_step", 1000.0 * ms / n / B}}.dump().c_str());
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: mithi_cuda_cli teacher|run --pack P ...\n");
    return 1;
  }
  auto a = parse_args(argc, argv, 2);
  const std::string mode = argv[1];
  try {
    if (mode == "teacher") return teacher(a);
    if (mode == "run") return run(a);
    if (mode == "wbench") return wbench(a);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
  return 1;
}
