// kokoro_cpu_check: drives the kokoro plugin
// through the public C ABI (multimodal.h), in-process.
//
//   kokoro_cpu_check --pack DIR --lanes config/lanes.json --lane cpu-zen2-6c --options '{...}' --texts FILE
//                    [--n 64] [--seed 0] [--levels 1,16,64] [--out DIR] [--requests 256] [--voice af_heart]
//
// Phase 1 (bytes): every text alone (closed loop c1), twice (repeat determinism), then closed loop at each level in
// --levels with the same texts; every request's PCM SHA-256 is compared with its c1 bytes (the production gate "bytes
// identical at B = 1/16/64 and across fresh processes; c1 output equals c64 output"). Batch sizes actually reached are
// read from the plugin's stats (max_batch_seen).
// Phase 2 (--requests R): closed-loop throughput per level over R requests (texts cycled), engine only (no HTTP).
// Output: one JSON object per line on stdout; PCM files in --out (c1 run) for parity / scoring.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "multimodal.h"

namespace {

[[noreturn]] void die(const std::string& m) {
  std::cerr << "kokoro_cpu_check: " << m << "\n";
  std::exit(1);
}

void check(int32_t rc, const mm_error& e, const char* what) {
  if (rc == MM_OK) return;
  die(std::string(what) + " failed: " + std::to_string(rc) + " " + e.message);
}

// FNV-1a 64 is enough to compare bytes inside one run; the files carry the exact bytes.
[[maybe_unused]] uint64_t fnv(const std::string& s) {
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ULL;
  return h;
}

std::string json_text(const std::string& line) {
  // texts file: one JSON object per line with "text", or plain text lines
  auto p = line.find("\"text\"");
  if (p == std::string::npos) return line;
  p = line.find('"', line.find(':', p) + 1);
  std::string o;
  for (size_t i = p + 1; i < line.size(); ++i) {
    char c = line[i];
    if (c == '\\' && i + 1 < line.size()) {
      char n = line[++i];
      if (n == 'n') o += '\n';
      else if (n == 't') o += '\t';
      else if (n == 'u' && i + 4 < line.size()) {
        unsigned cp = std::stoul(line.substr(i + 1, 4), nullptr, 16);
        i += 4;
        if (cp < 0x80) o += char(cp);
        else if (cp < 0x800) { o += char(0xC0 | (cp >> 6)); o += char(0x80 | (cp & 0x3F)); }
        else { o += char(0xE0 | (cp >> 12)); o += char(0x80 | ((cp >> 6) & 0x3F)); o += char(0x80 | (cp & 0x3F)); }
      } else o += n;
    } else if (c == '"') break;
    else o += c;
  }
  return o;
}

struct Result {
  std::string pcm;
  double first_ms = -1, done_ms = -1;
  int32_t status = -1;
};

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// Closed loop at concurrency c over the request list; returns results in request order.
std::vector<Result> run_closed(mm_engine* e, mm_model_id m, mm_voice_id voice, const std::vector<std::string>& texts,
                               const std::vector<int>& order, int c, uint64_t seed, double* wall_s) {
  std::vector<Result> res(order.size());
  std::map<uint64_t, size_t> live;  // vc id -> request index
  std::map<uint64_t, std::chrono::steady_clock::time_point> t0;
  size_t next = 0, done = 0;
  mm_error err{};
  auto submit = [&](size_t k) {
    mm_tts_params p{};
    p.struct_size = sizeof(p);
    p.model = m;
    const std::string& t = texts[size_t(order[k])];
    p.text = t.c_str();
    p.text_len = t.size();
    p.voice = voice;
    p.speed = 1.0;
    p.format = MM_FORMAT_PCM;
    p.output = MM_OUTPUT_STREAM;
    p.seed = seed;
    p.flags = MM_REQ_SEED;
    uint64_t id = 0;
    check(mm_tts_submit(e, &p, &id, &err), err, "mm_tts_submit");
    live[id] = k;
    t0[id] = std::chrono::steady_clock::now();
  };
  const auto start = std::chrono::steady_clock::now();
  while (next < order.size() && int(live.size()) < c) submit(next++);
  while (done < order.size()) {
    mm_event ev[64];
    int32_t n = 0;
    if (mm_poll(e, ev, 64, 100, &n) != MM_OK) die("mm_poll");
    for (int32_t i = 0; i < n; ++i) {
      auto it = live.find(ev[i].id);
      if (it == live.end()) continue;
      Result& r = res[it->second];
      if (ev[i].kind == MM_EVENT_AUDIO) {
        if (r.first_ms < 0) r.first_ms = ms_since(t0[ev[i].id]);
        r.pcm.append(reinterpret_cast<const char*>(ev[i].data), ev[i].data_len);
      } else if (ev[i].kind == MM_EVENT_DONE) {
        r.status = ev[i].status;
        r.done_ms = ms_since(t0[ev[i].id]);
        if (ev[i].status != MM_OK) std::cerr << "request failed: " << ev[i].status << " " << (ev[i].error ? ev[i].error->message : "") << "\n";
        const uint64_t id = ev[i].id;
        live.erase(it);
        t0.erase(id);
        ++done;
        (void)mm_release(e, id);
        if (next < order.size()) submit(next++);
      }
    }
    mm_events_release(e, ev, n);
  }
  *wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return res;
}

std::string stats(mm_engine* e, mm_model_id) {
  std::vector<char> b(1 << 18);
  size_t len = 0;
  if (mm_stats_json(e, b.data(), b.size(), &len) != MM_OK) return "{}";
  return std::string(b.data());
}

double pct(std::vector<double> v, double q) {
  if (v.empty()) return -1;
  std::sort(v.begin(), v.end());
  return v[size_t(std::min<double>(double(v.size()) - 1, q * double(v.size() - 1) + 0.5))];
}

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
  auto get = [&](const char* k, const char* d) { auto it = a.find(k); return it == a.end() ? std::string(d) : it->second; };
  const std::string pack = get("--pack", ""), texts_path = get("--texts", "");
  if (pack.empty() || texts_path.empty()) die("--pack and --texts are required");
  std::vector<std::string> texts;
  {
    std::ifstream f(texts_path);
    std::string line;
    while (std::getline(f, line))
      if (!line.empty()) texts.push_back(json_text(line));
  }
  const int n = std::min<int>(std::atoi(get("--n", "64").c_str()), int(texts.size()));
  if (n <= 0) die("no texts");
  const uint64_t seed = std::strtoull(get("--seed", "0").c_str(), nullptr, 10);

  mm_engine_config cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.abi_version = MM_ABI_VERSION;
  cfg.device_kind = MM_DEVICE_CPU;
  const std::string lanes = get("--lanes", ""), lane = get("--lane", "cpu-zen2-6c");
  cfg.lanes_json = lanes.empty() ? nullptr : lanes.c_str();
  cfg.lane = lane.c_str();
  mm_engine* e = nullptr;
  mm_error err{};
  check(mm_engine_create(&cfg, &e, &err), err, "mm_engine_create");
  mm_model_desc d{};
  d.struct_size = sizeof(d);
  d.name = "kokoro";
  d.pack = pack.c_str();
  const std::string opts = get("--options", "{}");
  d.options_json = opts.c_str();
  mm_model_id m = 0;
  auto tl = std::chrono::steady_clock::now();
  check(mm_model_load(e, &d, &m, &err), err, "mm_model_load");
  std::printf("{\"event\":\"loaded\",\"load_s\":%.3f}\n", ms_since(tl) / 1000.0);
  mm_voice_id voice = MM_INVALID_ID;
  check(mm_voice_lookup(e, m, get("--voice", "af_heart").c_str(), &voice, &err), err, "mm_voice_lookup");

  std::vector<int> order(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) order[size_t(i)] = i;
  double wall = 0;
  // Phase 1: bytes
  auto base = run_closed(e, m, voice, texts, order, 1, seed, &wall);
  auto again = run_closed(e, m, voice, texts, order, 1, seed, &wall);
  int rep_eq = 0, ok = 0;
  for (int i = 0; i < n; ++i) {
    ok += base[size_t(i)].status == MM_OK;
    rep_eq += base[size_t(i)].pcm == again[size_t(i)].pcm;
  }
  std::printf("{\"event\":\"repeat_c1\",\"n\":%d,\"ok\":%d,\"bytes_equal\":%d}\n", n, ok, rep_eq);
  const std::string outdir = get("--out", "");
  if (!outdir.empty())
    for (int i = 0; i < n; ++i) {
      std::ofstream f(outdir + "/" + std::to_string(i) + ".pcm", std::ios::binary);
      f.write(base[size_t(i)].pcm.data(), std::streamsize(base[size_t(i)].pcm.size()));
    }
  std::stringstream lv(get("--levels", "1,4,16,64"));
  std::string tok;
  std::vector<int> levels;
  while (std::getline(lv, tok, ',')) levels.push_back(std::atoi(tok.c_str()));
  for (int c : levels) {
    if (c <= 1) continue;
    // reversed order so each text meets different neighbours than in any other run
    std::vector<int> ord(order.rbegin(), order.rend());
    auto r = run_closed(e, m, voice, texts, ord, c, seed, &wall);
    int eq = 0;
    for (size_t k = 0; k < ord.size(); ++k) eq += r[k].pcm == base[size_t(ord[k])].pcm && r[k].status == MM_OK;
    std::printf("{\"event\":\"invariance\",\"level\":%d,\"n\":%d,\"bytes_equal_to_c1\":%d,\"stats\":%s}\n", c, n, eq,
                stats(e, m).c_str());
    std::fflush(stdout);
  }
  // Phase 2: throughput
  const int R = std::atoi(get("--requests", "0").c_str());
  if (R > 0) {
    std::vector<int> ord(static_cast<size_t>(R));
    for (int i = 0; i < R; ++i) ord[size_t(i)] = i % int(texts.size());
    for (int c : levels) {
      auto r = run_closed(e, m, voice, texts, ord, c, seed, &wall);
      std::vector<double> lat, first;
      double audio_s = 0;
      for (auto& x : r) {
        lat.push_back(x.done_ms);
        first.push_back(x.first_ms);
        audio_s += double(x.pcm.size()) / 2 / 24000.0;
      }
      std::printf("{\"event\":\"closed_loop\",\"level\":%d,\"requests\":%d,\"wall_s\":%.3f,\"req_per_s\":%.3f,\"audio_s_per_s\":%.2f,"
                  "\"p50_ms\":%.1f,\"p95_ms\":%.1f,\"first_p50_ms\":%.1f,\"stats\":%s}\n",
                  c, R, wall, R / wall, audio_s / wall, pct(lat, 0.5), pct(lat, 0.95), pct(first, 0.5), stats(e, m).c_str());
      std::fflush(stdout);
    }
  }
  // Phase 3 (--cancel-ms M, kokoro-cpu): cancel latency. The longest of the first n texts is submitted alone, cancelled
  // after M ms, and the time from mm_cancel to its terminal DONE event is reported (production gate: <= 100 ms).
  const int cancel_ms = std::atoi(get("--cancel-ms", "0").c_str());
  if (cancel_ms > 0) {
    size_t longest = 0;
    for (int i = 1; i < n; ++i)
      if (texts[size_t(i)].size() > texts[longest].size()) longest = size_t(i);
    std::vector<double> lat;
    int cancelled = 0;
    for (int rep = 0; rep < 5; ++rep) {
      mm_tts_params p{};
      p.struct_size = sizeof(p);
      p.model = m;
      p.text = texts[longest].c_str();
      p.text_len = texts[longest].size();
      p.voice = voice;
      p.speed = 1.0;
      p.format = MM_FORMAT_PCM;
      p.output = MM_OUTPUT_STREAM;
      p.flags = MM_REQ_SEED;
      uint64_t id = 0;
      check(mm_tts_submit(e, &p, &id, &err), err, "mm_tts_submit");
      std::this_thread::sleep_for(std::chrono::milliseconds(cancel_ms + 37 * rep));
      const auto tc = std::chrono::steady_clock::now();
      (void)mm_cancel(e, id, MM_CANCEL_REQUEST);
      for (bool done = false; !done;) {
        mm_event ev[16];
        int32_t k = 0;
        if (mm_poll(e, ev, 16, 100, &k) != MM_OK) die("mm_poll");
        for (int32_t i = 0; i < k; ++i)
          if (ev[i].id == id && ev[i].kind == MM_EVENT_DONE) {
            done = true;
            lat.push_back(ms_since(tc));
            cancelled += ev[i].status == MM_ERR_CANCELLED;
          }
        mm_events_release(e, ev, k);
      }
      (void)mm_release(e, id);
    }
    std::printf("{\"event\":\"cancel\",\"after_ms\":%d,\"n\":%zu,\"status_cancelled\":%d,\"cancel_to_done_ms_max\":%.1f,"
                "\"cancel_to_done_ms_p50\":%.1f}\n", cancel_ms, lat.size(), cancelled,
                lat.empty() ? -1.0 : *std::max_element(lat.begin(), lat.end()), pct(lat, 0.5));
  }
  mm_engine_destroy(e);
  return 0;
}
