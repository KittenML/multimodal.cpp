// mithi_cli: offline driver of the mithi-hip native engine (no server), for parity, RNG checks and stage timing.
//   mithi_cli rng   --pack P [--seed S] [--draws N] [--randn-n N --randn-off O] --out out.json
//   mithi_cli synth --pack P --fe "python -I helper.py --assets A" --texts fixtures.jsonl [--n N] [--lang en]
//                   [--voice charvi] [--seed S] [--rows 64] [--tail-batch 16] [--repeat R] --out DIR
//     writes DIR/NNNN.f32 (float PCM, pieces joined with 0.15 s silence, clipped as Mithi.synthesize),
//     DIR/NNNN.json ({pieces: [{dec_ids, codes13, draws, nps}]}) and DIR/summary.json (timings).
//   mithi_cli read  --pack P --fe "..." --text "..." [--lang en] [--voice charvi] --out H.f32   (writer.read output)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "fe_pool.h"
#include "mithi_engine.h"

using json = nlohmann::json;
using namespace mithi_hip;

static std::map<std::string, std::string> args(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 2; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) == 0 && i + 1 < argc) a[k.substr(2)] = argv[++i];
  }
  return a;
}

static std::vector<std::string> split_ws(const std::string& s) {
  std::istringstream ss(s);
  std::vector<std::string> v;
  std::string t;
  while (ss >> t) v.push_back(t);
  return v;
}

static double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static std::unique_ptr<Engine> make_engine(std::map<std::string, std::string>& a) {
  Options o;
  o.pack_dir = a["pack"];
  if (a.count("rows")) o.rows = std::stoi(a["rows"]);
  if (a.count("tail-microbatch")) o.tail_microbatch = std::stoi(a["tail-microbatch"]);
  if (a.count("arena-mb")) o.tail_arena_mb = std::stoi(a["arena-mb"]);
  if (a.count("graphs")) o.graphs = std::stoi(a["graphs"]) != 0;
  if (a.count("graph-steps")) o.graph_steps = std::stoi(a["graph-steps"]);
  if (a.count("writer-kernel")) o.writer_kernel = std::stoi(a["writer-kernel"]);
  if (a.count("conv")) o.conv_mode = std::stoi(a["conv"]);
  if (a.count("prof")) o.prof = std::stoi(a["prof"]);
  std::string err;
  auto e = Engine::create(o, &err);
  if (!e) {
    std::fprintf(stderr, "engine create failed: %s\n", err.c_str());
    std::exit(2);
  }
  return e;
}

static std::unique_ptr<FEPool> make_fe(std::map<std::string, std::string>& a) {
  FEOptions fo;
  fo.argv = split_ws(a["fe"]);
  fo.instances = a.count("fe-instances") ? std::stoi(a["fe-instances"]) : 2;
  std::unique_ptr<FEPool> fe;
  vc::Status s = FEPool::start(fo, &fe);
  if (!s.ok()) {
    std::fprintf(stderr, "front end failed: %s\n", s.message.c_str());
    std::exit(2);
  }
  return fe;
}

static int voice_index(Engine& e, const std::string& v) {
  for (size_t i = 0; i < e.voices().size(); ++i)
    if (e.voices()[i] == v) return int(i);
  std::fprintf(stderr, "unknown voice %s\n", v.c_str());
  std::exit(2);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: mithi_cli rng|synth|read ...\n");
    return 2;
  }
  const std::string mode = argv[1];
  auto a = args(argc, argv);
  if (mode == "rng") {
    auto e = make_engine(a);
    const uint64_t seed = a.count("seed") ? std::stoull(a["seed"]) : 0;
    const int nd = a.count("draws") ? std::stoi(a["draws"]) : 64;
    std::vector<float> ex, un, rn;
    e->probe_exponential(seed, nd, &ex, &un);
    json j;
    j["seed"] = seed;
    j["draws"] = nd;
    j["expo"] = ex;
    j["uniform"] = un;
    if (a.count("randn-n")) {
      const uint64_t n = std::stoull(a["randn-n"]), off = a.count("randn-off") ? std::stoull(a["randn-off"]) : 0;
      e->probe_randn(seed, off, n, &rn);
      j["randn_n"] = n;
      j["randn_off"] = off;
      j["randn"] = rn;
    }
    j["info"] = json::parse(e->info_json());
    std::ofstream(a["out"]) << j.dump();
    return 0;
  }
  if (mode == "read") {
    auto e = make_engine(a);
    auto fe = make_fe(a);
    std::vector<Piece> pcs;
    vc::Status s = fe->pieces(a["text"], a.count("lang") ? a["lang"] : "en", &pcs);
    if (!s.ok() || pcs.empty()) {
      std::fprintf(stderr, "front end: %s\n", s.message.c_str());
      return 2;
    }
    std::vector<float> H;
    e->probe_read(pcs[0], voice_index(*e, a.count("voice") ? a["voice"] : "charvi"), e->lang_index(a.count("lang") ? a["lang"] : "en"), &H);
    std::ofstream(a["out"], std::ios::binary).write((const char*)H.data(), H.size() * 4);
    std::printf("{\"S\": %zu}\n", pcs[0].ids.size());
    return 0;
  }
  if (mode == "wbench") {  // writer step timing: B copies of one piece in the slots, graph replays + eager profile
    auto e = make_engine(a);
    auto fe = make_fe(a);
    std::vector<Piece> pcs;
    vc::Status s = fe->pieces(a["text"], "en", &pcs);
    if (!s.ok() || pcs.empty()) return 2;
    const int B = std::stoi(a["batch"]);
    const int vi = voice_index(*e, "charvi"), li = e->lang_index("en");
    json res;
    auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < B; ++b) {
      std::string err;
      if (!e->writer_admit(b, pcs[0], vi, li, 0, &err)) return 2;
    }
    std::vector<WriterOut> done;
    e->writer_poll(&done);
    res["prefill_ms_total"] = ms_since(t0);
    const int warm = 8, n = 40;
    e->writer_step(warm);
    e->writer_poll(&done);
    t0 = std::chrono::steady_clock::now();
    e->writer_step(n);
    e->writer_poll(&done);
    res["graph_ms_per_step"] = ms_since(t0) / n;
    res["profile"] = json::parse(e->writer_profile(10));
    res["batch"] = B;
    res["S"] = pcs[0].ids.size();
    std::printf("%s\n", res.dump().c_str());
    return 0;
  }
  if (mode == "synth") {
    auto e = make_engine(a);
    auto fe = make_fe(a);
    const std::string lang = a.count("lang") ? a["lang"] : "en";
    const int li = e->lang_index(lang);
    const int vi = voice_index(*e, a.count("voice") ? a["voice"] : "charvi");
    const uint64_t seed = a.count("seed") ? std::stoull(a["seed"]) : 0;
    const int tail_batch = a.count("tail-batch") ? std::stoi(a["tail-batch"]) : 16;
    const int repeat = a.count("repeat") ? std::stoi(a["repeat"]) : 1;
    const int nmax = a.count("n") ? std::stoi(a["n"]) : 1 << 30;
    const int skip = a.count("skip") ? std::stoi(a["skip"]) : 0;
    const int spp = a.count("steps-per-poll") ? std::stoi(a["steps-per-poll"]) : 4;
    std::vector<std::string> texts;
    {
      std::ifstream f(a["texts"]);
      std::string line;
      int k = 0;
      while (std::getline(f, line)) {
        if (line.empty()) continue;
        if (k++ < skip) continue;
        if (int(texts.size()) >= nmax) break;
        texts.push_back(json::parse(line)["text"].get<std::string>());
      }
    }
    const std::string out = a["out"];
    if (std::system(("mkdir -p " + out).c_str()) != 0) return 2;
    json summ = json::array();
    for (int rep = 0; rep < repeat; ++rep) {
      auto t0 = std::chrono::steady_clock::now();
      std::vector<std::vector<Piece>> pieces(texts.size());
      for (size_t i = 0; i < texts.size(); ++i) {
        vc::Status s = fe->pieces(texts[i], lang, &pieces[i]);
        if (!s.ok()) {
          std::fprintf(stderr, "front end %zu: %s\n", i, s.message.c_str());
          return 2;
        }
      }
      const double t_fe = ms_since(t0);
      // all pieces through the writer (as many at once as there are slots), then the tail in batches
      struct Ref { int text, piece; };
      std::vector<Ref> refs;
      for (size_t i = 0; i < texts.size(); ++i)
        for (size_t j = 0; j < pieces[i].size(); ++j) refs.push_back({int(i), int(j)});
      std::map<uint64_t, WriterOut> wout;
      size_t next = 0;
      int live = 0;
      auto t1 = std::chrono::steady_clock::now();
      int steps = 0;
      while (next < refs.size() || live > 0) {
        while (next < refs.size() && e->writer_free() > 0) {
          std::string err;
          const Ref& r = refs[next];
          if (!e->writer_admit(next, pieces[r.text][r.piece], vi, li, seed, &err)) {
            std::fprintf(stderr, "admit %zu: %s\n", next, err.c_str());
            return 2;
          }
          ++next;
          ++live;
        }
        e->writer_step(spp);
        steps += spp;
        std::vector<WriterOut> done;
        e->writer_poll(&done);
        for (auto& d : done) {
          if (d.overflow) std::fprintf(stderr, "piece %llu overflow\n", (unsigned long long)d.tag);
          wout[d.tag] = std::move(d);
          --live;
        }
      }
      const double t_writer = ms_since(t1);
      auto t2 = std::chrono::steady_clock::now();
      std::vector<std::vector<float>> paudio(refs.size());
      for (size_t b0 = 0; b0 < refs.size(); b0 += tail_batch) {
        std::vector<TailIn> in;
        for (size_t k = b0; k < std::min(refs.size(), b0 + tail_batch); ++k) {
          TailIn ti;
          ti.tag = k;
          ti.dec_ids = wout[k].dec_ids;
          ti.codes13 = wout[k].codes13;
          ti.draws = wout[k].draws;
          ti.voice = vi;
          ti.nps = pieces[refs[k].text][refs[k].piece].nps;
          ti.seed = seed;
          in.push_back(std::move(ti));
        }
        std::vector<std::vector<float>> au;
        std::string err;
        e->tail(in, &au, &err);
        if (!err.empty()) {
          std::fprintf(stderr, "tail: %s\n", err.c_str());
          return 2;
        }
        for (size_t k = 0; k < au.size(); ++k) paudio[b0 + k] = std::move(au[k]);
      }
      const double t_tail = ms_since(t2);
      double audio_s = 0;
      if (rep == repeat - 1) {
        size_t k = 0;
        for (size_t i = 0; i < texts.size(); ++i) {
          json pj = json::array();
          std::vector<float> all;
          for (size_t j = 0; j < pieces[i].size(); ++j, ++k) {
            if (j) all.insert(all.end(), 3600, 0.f);
            all.insert(all.end(), paudio[k].begin(), paudio[k].end());
            pj.push_back({{"dec_ids", wout[k].dec_ids}, {"codes13", wout[k].codes13}, {"draws", wout[k].draws}, {"nps", pieces[i][j].nps},
                          {"ids", pieces[i][j].ids}, {"steps", wout[k].steps}});
          }
          for (auto& v : all) v = std::min(1.f, std::max(-1.f, v));
          audio_s += all.size() / 24000.0;
          char fn[64];
          std::snprintf(fn, sizeof fn, "/%04zu", i);
          std::ofstream(out + fn + ".f32", std::ios::binary).write((const char*)all.data(), all.size() * 4);
          std::ofstream(out + fn + ".json") << json{{"text", texts[i]}, {"pieces", pj}}.dump();
        }
      }
      uint64_t used = 0, total = 0, mine = 0;
      e->memory(&used, &total, &mine);
      summ.push_back({{"rep", rep}, {"texts", texts.size()}, {"pieces", refs.size()}, {"fe_ms", t_fe}, {"writer_ms", t_writer},
                      {"writer_steps", steps}, {"tail_ms", t_tail}, {"audio_s", audio_s}, {"tail_profile", e->last_profile()},
                      {"device_used_mb", used >> 20}, {"engine_mb", mine >> 20},
                      {"tail_arena_peak_mb", e->tail_arena_peak() >> 20}});
      std::printf("%s\n", summ.back().dump().c_str());
    }
    std::ofstream(out + "/summary.json") << json{{"runs", summ}, {"info", json::parse(e->info_json())}}.dump(1);
    return 0;
  }
  std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
  return 2;
}
