// mithi_tts_cli: text -> 24 kHz audio through the mithi-phone engine (mithi::Engine; the same object the "mithi"
// plugin serves through multimodal.h), for device runs, parity and quality capture.
//   mithi_tts_cli --pack P [--threads 2] [--cpus 6,7] [--gpl-helper H] [--no-auto] [--trace]
//                 (--text T [--lang en] [--voice charvi] [--seed 0] [--out x.wav]
//                  | --inp fixtures.jsonl [--first N] [--outdir D] [--rounds 1] [--warm 1])
// One JSON line per request on stdout (timings, RTF, VmHWM); fixtures.jsonl rows: {"id","text","lang"[,"voice"]}.
#include <signal.h>

#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include "mithi/engine.h"
#include "nlohmann/json.hpp"

namespace mithi {
std::unique_ptr<Engine> create_phone_engine(const EngineConfig& cfg, const std::string& options_json, std::string* err);
bool phone_synthesize(Engine* e, const Request& r, Result* out, std::vector<float>* f32, std::string* err);
bool phone_writer_codes(Engine* e, const Request& r, std::vector<std::vector<int>>* dec_ids,
                        std::vector<std::vector<std::array<int, 12>>>* codes, std::string* err);
}  // namespace mithi

using nlohmann::json;

static std::string arg(int argc, char** argv, const char* k, const char* d = "") {
  for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i], k)) return argv[i + 1];
  return d;
}
static bool flag(int argc, char** argv, const char* k) {
  for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], k)) return true;
  return false;
}
static double now_s() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
static void write_wav(const std::string& path, const std::vector<int16_t>& pcm) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return;
  uint32_t n = static_cast<uint32_t>(pcm.size() * 2), sr = 24000, br = 48000, c36 = 36 + n, sixteen = 16;
  uint16_t one = 1, bits = 16, ba = 2;
  std::fwrite("RIFF", 1, 4, f); std::fwrite(&c36, 4, 1, f); std::fwrite("WAVEfmt ", 1, 8, f);
  std::fwrite(&sixteen, 4, 1, f); std::fwrite(&one, 2, 1, f); std::fwrite(&one, 2, 1, f); std::fwrite(&sr, 4, 1, f);
  std::fwrite(&br, 4, 1, f); std::fwrite(&ba, 2, 1, f); std::fwrite(&bits, 2, 1, f); std::fwrite("data", 1, 4, f);
  std::fwrite(&n, 4, 1, f); std::fwrite(pcm.data(), 2, pcm.size(), f);
  std::fclose(f);
}

struct Waiter {
  std::mutex m;
  std::condition_variable cv;
  bool done = false;
  int http = 0;
  std::string code, msg;
  mithi::Result r;
};

int main(int argc, char** argv) {
  signal(SIGPIPE, SIG_IGN);
  const std::string pack = arg(argc, argv, "--pack");
  mithi::EngineConfig cfg;
  cfg.pack_dir = pack;
  cfg.trace = flag(argc, argv, "--trace");
  json opt = {{"threads", std::atoi(arg(argc, argv, "--threads", "2").c_str())},
              {"cpus_list", arg(argc, argv, "--cpus")}, {"auto", !flag(argc, argv, "--no-auto")}};
  if (!arg(argc, argv, "--gpl-helper").empty()) opt["gpl_helper"] = arg(argc, argv, "--gpl-helper");
  std::string err;
  const double t0 = now_s();
  auto eng = mithi::create_phone_engine(cfg, opt.dump(), &err);
  if (!eng) {
    std::printf("{\"event\":\"error\",\"what\":%s}\n", json(err).dump().c_str());
    return 1;
  }
  std::printf("{\"event\":\"load\",\"s\":%.3f,\"info\":%s}\n", now_s() - t0, eng->info_json().c_str());
  std::fflush(stdout);
  auto run = [&](const mithi::Request& r, Waiter* w) {
    uint64_t id;
    int http;
    std::string code, msg;
    bool ok = eng->submit(r, [w](int h, const std::string& c, const std::string& m, mithi::Result&& res) {
      std::lock_guard<std::mutex> lk(w->m);
      w->http = h; w->code = c; w->msg = m; w->r = std::move(res); w->done = true;
      w->cv.notify_all();
    }, &id, &http, &code, &msg);
    if (!ok) { w->http = http; w->code = code; w->msg = msg; return; }
    std::unique_lock<std::mutex> lk(w->m);
    w->cv.wait(lk, [&] { return w->done; });
  };
  if (!arg(argc, argv, "--text").empty()) {
    mithi::Request r;
    r.text = arg(argc, argv, "--text");
    r.lang = arg(argc, argv, "--lang", "en");
    r.voice = arg(argc, argv, "--voice", "charvi");
    r.seed = std::strtoull(arg(argc, argv, "--seed", "0").c_str(), nullptr, 10);
    Waiter w;
    const double a = now_s();
    run(r, &w);
    const double dt = now_s() - a;
    if (w.http != 200) { std::printf("{\"event\":\"error\",\"http\":%d,\"code\":\"%s\",\"msg\":%s}\n", w.http, w.code.c_str(), json(w.msg).dump().c_str()); return 1; }
    if (!arg(argc, argv, "--out").empty()) write_wav(arg(argc, argv, "--out"), w.r.pcm);
    std::printf("{\"event\":\"req\",\"s\":%.4f,\"audio_s\":%.4f,\"rtf\":%.5f,\"timing\":%s}\n", dt, w.r.pcm.size() / 24000.0,
                dt / (w.r.pcm.size() / 24000.0), w.r.timing_json.c_str());
    return 0;
  }
  // corpus mode
  std::vector<json> fx;
  {
    std::ifstream f(arg(argc, argv, "--inp"));
    std::string line;
    while (std::getline(f, line)) if (!line.empty()) fx.push_back(json::parse(line));
  }
  const int first = std::atoi(arg(argc, argv, "--first", "0").c_str());
  if (first > 0 && static_cast<size_t>(first) < fx.size()) fx.resize(first);
  const std::string outdir = arg(argc, argv, "--outdir");
  if (flag(argc, argv, "--writer-only")) {  // the quality protocol Mithi tier A: codes only, one JSON line per sentence
    double tw = 0;
    for (auto& f : fx) {
      mithi::Request r;
      r.text = f["text"];
      r.lang = f.value("lang", "en");
      r.voice = f.value("voice", arg(argc, argv, "--voice", "charvi"));
      r.seed = f.value("seed", 0ULL);
      std::vector<std::vector<int>> dec;
      std::vector<std::vector<std::array<int, 12>>> codes;
      const double a = now_s();
      bool ok = mithi::phone_writer_codes(eng.get(), r, &dec, &codes, &err);
      tw += now_s() - a;
      std::printf("%s\n", json({{"event", "writer"}, {"id", f["id"]}, {"ok", ok}, {"dec_ids", dec}, {"codes", codes},
                                 {"err", ok ? "" : err}}).dump().c_str());
    }
    std::printf("%s\n", json({{"event", "summary"}, {"n", fx.size()}, {"writer_total_s", tw}}).dump().c_str());
    eng->shutdown();
    return 0;
  }
  const int rounds = std::atoi(arg(argc, argv, "--rounds", "1").c_str());
  const bool warm = std::atoi(arg(argc, argv, "--warm", "1").c_str()) != 0;
  size_t longest = 0;
  for (size_t i = 0; i < fx.size(); ++i)
    if (fx[i]["text"].get<std::string>().size() > fx[longest]["text"].get<std::string>().size()) longest = i;
  double tot = 0, tot_audio = 0, fe_tot = 0;
  int n = 0, fails = 0;
  for (int pass = warm ? -1 : 0; pass < static_cast<int>(fx.size()) * rounds; ++pass) {
    const json& f = pass < 0 ? fx[longest] : fx[pass % fx.size()];
    mithi::Request r;
    r.text = f["text"];
    r.lang = f.value("lang", "en");
    r.voice = f.value("voice", arg(argc, argv, "--voice", "charvi"));
    r.seed = f.value("seed", 0ULL);
    Waiter w;
    const double a = now_s();
    run(r, &w);
    const double dt = now_s() - a;
    const double as = w.r.pcm.size() / 24000.0;
    json rec = {{"event", pass < 0 ? "warmup" : "req"}, {"id", f["id"]}, {"http", w.http}, {"s", dt}, {"audio_s", as},
                {"rtf", as > 0 ? dt / as : 0}};
    if (w.http == 200) {
      auto tj = json::parse(w.r.timing_json);
      rec["frontend_s"] = tj["frontend_s"];
      rec["vmhwm_kb"] = tj["vmhwm_kb"];
      rec["pieces"] = tj["pieces"];
      if (cfg.trace) rec["codes"] = w.r.codes, rec["dec_ids"] = w.r.dec_ids;
      if (pass >= 0) {
        tot += dt; tot_audio += as; fe_tot += tj["frontend_s"].get<double>(); ++n;
        if (!outdir.empty() && pass < static_cast<int>(fx.size())) write_wav(outdir + "/" + f["id"].get<std::string>() + ".wav", w.r.pcm);
      }
    } else {
      rec["code"] = w.code; rec["msg"] = w.msg;
      ++fails;
    }
    std::printf("%s\n", rec.dump().c_str());
    std::fflush(stdout);
  }
  std::printf("%s\n", json({{"event", "summary"}, {"n", n}, {"fails", fails}, {"total_s", tot}, {"audio_s", tot_audio},
                             {"rtf", tot_audio > 0 ? tot / tot_audio : 0}, {"frontend_s", fe_tot},
                             {"stats", json::parse(eng->stats_json())}}).dump().c_str());
  eng->shutdown();
  return 0;
}
