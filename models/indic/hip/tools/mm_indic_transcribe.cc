// vc-indic-transcribe: drive the "indic-conformer" plugin through the multimodal.h C ABI only.
// Parity checks (transcripts vs the vendor reference) and in-process closed-loop screens (no HTTP).
//
//   vc-indic-transcribe --pack P.vcpk --fixtures DIR [--lanes config/lanes.json] [--lane amd-rx7900xtx]
//       [--options '{"n3max":4096}'] [--concurrency C] [--reps R] [--limit N] [--language hi] [--decoder ctc|rnnt]
//       [--warm 1] --out OUT.json
// DIR/fixtures.jsonl rows need "id" and "audio_path" (relative to DIR); "language" is used when --language is not
// given. Each rep submits every fixture once, keeping C requests in flight (closed loop); rep 0 can be a warm-up
// (--warm 1 excludes it from the summary). Output: per-id text + per-request ms, and a summary per rep.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "multimodal.h"

namespace {

[[noreturn]] void die(const std::string& m) {
  std::fprintf(stderr, "vc-indic-transcribe: %s\n", m.c_str());
  std::exit(1);
}

std::string field(const std::string& line, const std::string& key) {  // flat string field of one JSON line
  const std::string k = "\"" + key + "\"";
  size_t p = line.find(k);
  if (p == std::string::npos) return {};
  p = line.find(':', p + k.size());
  p = line.find('"', p);
  if (p == std::string::npos) return {};
  std::string out;
  for (size_t i = p + 1; i < line.size(); ++i) {
    if (line[i] == '\\' && i + 1 < line.size()) { out.push_back(line[++i]); continue; }
    if (line[i] == '"') break;
    out.push_back(line[i]);
  }
  return out;
}

std::string esc(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(char(c)); }
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
    else o.push_back(char(c));
  }
  return o;
}

std::string read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) die("cannot read " + p);
  std::ostringstream s;
  s << f.rdbuf();
  return s.str();
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Fx {
  std::string id, lang, audio;
};

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> a = {{"--lanes", ""}, {"--lane", "amd-rx7900xtx"}, {"--options", "{}"},
                                          {"--concurrency", "1"}, {"--reps", "1"}, {"--limit", "0"}, {"--language", ""},
                                          {"--decoder", "ctc"}, {"--warm", "0"}, {"--device", "hip"}};
  for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
  for (const char* k : {"--pack", "--fixtures", "--out"})
    if (a[k].empty()) die(std::string("missing ") + k);
  const int C = std::max(1, std::atoi(a["--concurrency"].c_str())), reps = std::max(1, std::atoi(a["--reps"].c_str()));
  const int limit = std::atoi(a["--limit"].c_str()), warm = std::atoi(a["--warm"].c_str());

  std::vector<Fx> fx;
  {
    std::ifstream f(a["--fixtures"] + "/fixtures.jsonl");
    if (!f) die("no fixtures.jsonl in " + a["--fixtures"]);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      Fx x;
      x.id = field(line, "id");
      x.lang = a["--language"].empty() ? field(line, "language") : a["--language"];
      x.audio = read_file(a["--fixtures"] + "/" + field(line, "audio_path"));
      fx.push_back(std::move(x));
      if (limit > 0 && int(fx.size()) >= limit) break;
    }
  }
  if (fx.empty()) die("no fixtures");

  mm_engine_config cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.abi_version = mm_abi_version();
  cfg.device_kind = a["--device"] == "cpu" ? MM_DEVICE_CPU : MM_DEVICE_HIP;
  cfg.lanes_json = a["--lanes"].empty() ? nullptr : a["--lanes"].c_str();
  cfg.lane = a["--lane"].c_str();
  mm_engine* eng = nullptr;
  mm_error err{};
  const double t_create = now_ms();
  if (mm_engine_create(&cfg, &eng, &err) != MM_OK) die(std::string("engine_create: ") + err.message);
  mm_model_desc d{};
  d.struct_size = sizeof(d);
  d.name = "indic-conformer";
  d.pack = a["--pack"].c_str();
  d.options_json = a["--options"].c_str();
  mm_model_id model = 0;
  if (mm_model_load(eng, &d, &model, &err) != MM_OK) die(std::string("model_load: ") + err.message);
  const double ready_ms = now_ms() - t_create;
  mm_model_info info{};
  info.struct_size = sizeof(info);
  mm_model_info_get(eng, model, &info);

  const std::string control = "{\"decoder\":\"" + a["--decoder"] + "\"}";
  std::map<std::string, std::string> text;
  std::map<std::string, std::string> fields;
  std::ostringstream reps_json;
  for (int rep = 0; rep < reps; ++rep) {
    std::map<uint64_t, size_t> inflight;
    std::map<uint64_t, double> t_sub;
    std::vector<double> lat;
    size_t next = 0, done = 0, failed = 0;
    std::map<uint64_t, std::string> txt, fj;
    const double t0 = now_ms();
    auto submit = [&](size_t i) {
      mm_asr_params p{};
      p.struct_size = sizeof(p);
      p.model = model;
      p.audio = fx[i].audio.data();
      p.audio_len = fx[i].audio.size();
      p.input = MM_AUDIO_IN_ENCODED;
      p.audio_format = "wav";
      p.language = fx[i].lang.c_str();
      p.task = MM_ASR_TRANSCRIBE;
      p.control_json = control.c_str();
      mm_request_id id = 0;
      mm_error e{};
      const double ts = now_ms();
      if (mm_asr_submit(eng, &p, &id, &e) != MM_OK) die(std::string("asr_submit: ") + e.message);
      inflight[id] = i;
      t_sub[id] = ts;
    };
    while (next < fx.size() && int(inflight.size()) < C) submit(next++);
    mm_event ev[64];
    while (done < fx.size()) {
      int32_t n = 0;
      if (mm_poll(eng, ev, 64, -1, &n) != MM_OK) die("poll failed");
      std::vector<uint64_t> finished;
      for (int k = 0; k < n; ++k) {
        const mm_event& e = ev[k];
        if (e.kind == MM_EVENT_TRANSCRIPT) {
          txt[e.id] = e.text ? e.text : "";
          fj[e.id] = e.fields_json ? e.fields_json : "";
        } else if (e.kind == MM_EVENT_DONE) {
          if (e.status != MM_OK) { ++failed; std::fprintf(stderr, "request failed: %s\n", e.error ? e.error->message : "?"); }
          finished.push_back(e.id);
        }
      }
      mm_events_release(eng, ev, n);
      const double tn = now_ms();
      for (uint64_t id : finished) {
        const size_t i = inflight[id];
        lat.push_back(tn - t_sub[id]);
        text[fx[i].id] = txt[id];
        fields[fx[i].id] = fj[id];
        inflight.erase(id);
        mm_release(eng, id);
        ++done;
        if (next < fx.size()) submit(next++);
      }
    }
    const double wall = now_ms() - t0;
    std::vector<double> s = lat;
    std::sort(s.begin(), s.end());
    auto pct = [&](double q) { return s.empty() ? 0.0 : s[std::min(s.size() - 1, size_t(q * double(s.size() - 1) + 0.5))]; };
    char b[400];
    std::snprintf(b, sizeof(b), "%s{\"rep\":%d,\"warm\":%s,\"n\":%zu,\"failed\":%zu,\"wall_ms\":%.3f,\"rps\":%.4f,\"p50_ms\":%.3f,\"p95_ms\":%.3f}",
                  rep ? "," : "", rep, rep < warm ? "true" : "false", fx.size(), failed, wall, 1000.0 * double(fx.size()) / wall,
                  pct(0.5), pct(0.95));
    reps_json << b;
    std::fprintf(stderr, "rep %d: %zu requests, C=%d, %.1f req/s, p50 %.2f ms, p95 %.2f ms, failed %zu\n", rep, fx.size(), C,
                 1000.0 * double(fx.size()) / wall, pct(0.5), pct(0.95), failed);
  }
  std::vector<char> stats(1 << 16);
  size_t sl = 0;
  mm_stats_json(eng, stats.data(), stats.size(), &sl);
  std::ofstream o(a["--out"]);
  o << "{\"tool\":\"vc-indic-transcribe\",\"build\":" << mm_build_info() << ",\"backend\":\"" << esc(info.backend)
    << "\",\"lane\":\"" << esc(info.lane) << "\",\"device_bytes\":" << info.device_bytes << ",\"ready_ms\":" << ready_ms
    << ",\"concurrency\":" << C << ",\"options\":\"" << esc(a["--options"]) << "\",\"decoder\":\"" << esc(a["--decoder"])
    << "\",\"reps\":[" << reps_json.str() << "],\"stats\":" << (sl ? std::string(stats.data()) : "{}") << ",\"items\":{";
  bool first = true;
  for (const auto& kv : text) {
    o << (first ? "" : ",") << "\"" << esc(kv.first) << "\":{\"text\":\"" << esc(kv.second) << "\",\"fields\":"
      << (fields[kv.first].empty() ? "{}" : fields[kv.first]) << "}";
    first = false;
  }
  o << "}}\n";
  mm_model_unload(eng, model);
  mm_engine_destroy(eng);
  return 0;
}
