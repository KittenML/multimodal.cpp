// The in-process "bar" for the serving surface, for ANY model plugin: libmultimodal driven through the public C ABI
// (core/include/multimodal.h) in one process, closed loop at a fixed concurrency, no HTTP and no host layer. Same
// fixtures, seed, voice and output format as the server arm, so  server req/s / in-process req/s  is the cost of
// the transport.
//   mm_closed_loop --model kitten2 --pack DIR [--options '{"max_streams":4}'] [--device-kind cuda] [--device 0]
//                  --fixtures f.jsonl (--concurrency C --requests N --offset O | --levels 1,4 --requests-list 32,64
//                  --offsets 0,1000) [--voice NAME] [--seed 0] [--format pcm] [--warmup 4] [--out rows]
//   TTS fixtures: one JSON object per line with "text"; ASR (a model whose task is ASR): "audio" (a 16 kHz mono
//   s16le .pcm or .wav path; WAV headers are skipped).
// Timing: CLOCK_MONOTONIC, submit -> first AUDIO/TRANSCRIPT event (first_ms) and submit -> DONE (complete_ms).
// throughput_rps = completed / (first submit -> last DONE), the HTTP harness's definition.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "multimodal.h"

using json = nlohmann::json;

static int64_t now_ns() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

static std::vector<int> split_ints(const std::string& s) {
  std::vector<int> v;
  size_t p = 0;
  while (p <= s.size()) {
    size_t q = s.find(',', p);
    v.push_back(std::stoi(s.substr(p, q == std::string::npos ? std::string::npos : q - p)));
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return v;
}

static std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
  auto get = [&](const char* k, const char* d) { return a.count(k) ? a[k] : std::string(d); };
  const std::string model = get("--model", "kitten2"), pack = get("--pack", ""), options = get("--options", ""),
                    fixtures = get("--fixtures", ""), out = get("--out", ""), voice = get("--voice", ""),
                    format = get("--format", "pcm"), dk = get("--device-kind", "auto");
  const int warmup = std::stoi(get("--warmup", "4"));
  const uint64_t seed = std::stoull(get("--seed", "0"));

  mm_engine_config cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.abi_version = MM_ABI_VERSION;
  cfg.device_kind = dk == "cuda" ? MM_DEVICE_CUDA : dk == "hip" ? MM_DEVICE_HIP
                  : dk == "cpu" ? MM_DEVICE_CPU : dk == "metal" ? MM_DEVICE_METAL : MM_DEVICE_AUTO;
  cfg.device = std::stoi(get("--device", "0"));
  mm_engine* e = nullptr;
  mm_error err{};
  if (mm_engine_create(&cfg, &e, &err) != MM_OK) {
    std::cerr << "mm_engine_create: " << err.message << "\n";
    return 1;
  }
  mm_model_desc d{};
  d.struct_size = sizeof d;
  d.name = model.c_str();
  d.pack = pack.empty() ? nullptr : pack.c_str();
  d.options_json = options.empty() ? nullptr : options.c_str();
  mm_model_id mid = 0;
  if (mm_model_load(e, &d, &mid, &err) != MM_OK) {
    std::cerr << "mm_model_load: " << err.message << "\n";
    return 1;
  }
  mm_model_info info{};
  info.struct_size = sizeof info;
  mm_model_info_get(e, mid, &info);
  const bool asr = info.task == MM_TASK_ASR;
  mm_voice_id vid = MM_INVALID_ID;
  if (!asr && !voice.empty() && mm_voice_lookup(e, mid, voice.c_str(), &vid, &err) != MM_OK) {
    std::cerr << "voice " << voice << ": " << err.message << "\n";
    return 1;
  }
  struct Fixture {
    std::string text;
    std::string pcm;  // ASR: s16le 16 kHz mono
  };
  std::vector<Fixture> fx;
  {
    std::ifstream f(fixtures);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      json j = json::parse(line);
      Fixture x;
      if (asr) {
        x.pcm = read_file(j["audio"].get<std::string>());
        if (x.pcm.size() > 44 && x.pcm.compare(0, 4, "RIFF") == 0) x.pcm.erase(0, 44);
      } else {
        x.text = j["text"].get<std::string>();
      }
      fx.push_back(std::move(x));
    }
  }
  const int32_t vfmt = format == "wav" ? MM_FORMAT_WAV : MM_FORMAT_PCM;

  auto run_level = [&](int conc, int n, int offset, bool timed) -> bool {
    if (int(fx.size()) < offset + n) {
      std::cerr << "not enough fixtures for offset " << offset << " + " << n << "\n";
      std::exit(1);
    }
    struct Row {
      int idx = 0;
      int64_t submit = 0, first = 0, done = 0, bytes = 0;
      int status = -1;
    };
    std::vector<Row> rows(static_cast<size_t>(n));
    std::vector<std::string> rids(static_cast<size_t>(n));
    std::map<uint64_t, int> live;
    int next = 0, completed = 0;
    auto submit = [&](int i) {
      Row& r = rows[size_t(i)];
      r.idx = offset + i;
      rids[size_t(i)] = "bench-" + std::to_string(offset + i);
      mm_request_id id = 0;
      int32_t st;
      r.submit = now_ns();
      if (asr) {
        mm_asr_params p{};
        p.struct_size = sizeof p;
        p.model = mid;
        p.audio = fx[size_t(offset + i)].pcm.data();
        p.audio_len = fx[size_t(offset + i)].pcm.size();
        p.input = MM_AUDIO_IN_PCM_S16;
        p.sample_rate = 16000;
        p.request_id = rids[size_t(i)].c_str();
        st = mm_asr_submit(e, &p, &id, &err);
      } else {
        mm_tts_params p{};
        p.struct_size = sizeof p;
        p.model = mid;
        const std::string& t = fx[size_t(offset + i)].text;
        p.text = t.data();
        p.text_len = t.size();
        p.voice = vid;
        p.request_id = rids[size_t(i)].c_str();
        p.flags = MM_REQ_SEED;
        p.seed = seed;  // one seed for every request, as the HTTP harness sends
        p.speed = 1.0;
        p.format = vfmt;
        p.output = MM_OUTPUT_STREAM;
        st = mm_tts_submit(e, &p, &id, &err);
      }
      if (st != MM_OK) {
        std::cerr << "submit: " << err.code << " " << err.message << "\n";
        std::exit(1);
      }
      live[id] = i;
    };
    const int64_t t0 = now_ns();
    while (next < n && next < conc) submit(next++);
    mm_event ev[64];
    while (completed < n) {
      int32_t k = 0;
      mm_poll(e, ev, 64, 100, &k);
      std::vector<uint64_t> fin;
      for (int j = 0; j < k; ++j) {
        auto it = live.find(ev[j].id);
        if (it == live.end()) continue;
        Row& r = rows[size_t(it->second)];
        if (ev[j].kind == MM_EVENT_AUDIO || ev[j].kind == MM_EVENT_TRANSCRIPT) {
          if (!r.first && (ev[j].data_len || ev[j].kind == MM_EVENT_TRANSCRIPT)) r.first = now_ns();
          r.bytes += int64_t(ev[j].data_len);
        } else if (ev[j].kind == MM_EVENT_DONE) {
          r.done = now_ns();
          r.status = ev[j].status;
          fin.push_back(ev[j].id);
        }
      }
      mm_events_release(e, ev, k);
      for (uint64_t id : fin) {
        live.erase(id);
        mm_release(e, id);
        ++completed;
        if (next < n) submit(next++);
      }
    }
    int64_t last = 0;
    int ok = 0;
    std::vector<double> lat, first;
    std::ofstream rf;
    if (!out.empty() && timed) rf.open(out + ".c" + std::to_string(conc) + ".jsonl");
    for (auto& r : rows) {
      last = std::max(last, r.done);
      ok += r.status == MM_OK;
      lat.push_back((r.done - r.submit) / 1e6);
      first.push_back(((r.first ? r.first : r.done) - r.submit) / 1e6);
      if (rf)
        rf << json{{"fixture", r.idx}, {"submit_ns", r.submit}, {"first_ms", first.back()},
                   {"complete_ms", lat.back()}, {"bytes", r.bytes}, {"status", r.status}}
                  .dump()
           << "\n";
    }
    auto pct = [](std::vector<double> v, double p) {
      std::sort(v.begin(), v.end());
      return v[std::min(v.size() - 1, size_t(p * double(v.size() - 1) + 0.5))];
    };
    const double elapsed = (last - t0) / 1e9;
    if (timed)
      std::cout << json{{"arm", "inprocess-vc"}, {"model", model}, {"concurrency", conc}, {"requests", n}, {"ok", ok},
                        {"elapsed_s", elapsed}, {"throughput_rps", ok / elapsed}, {"complete_ms_p50", pct(lat, .5)},
                        {"complete_ms_p95", pct(lat, .95)}, {"first_ms_p50", pct(first, .5)},
                        {"first_ms_p95", pct(first, .95)}}
                       .dump()
                << std::endl;
    return ok == n;
  };
  bool all_ok = true;
  if (warmup > 0) {
    const int wo = std::max(0, int(fx.size()) - warmup);
    run_level(std::min(warmup, 4), warmup, wo, false);
  }
  if (!a.count("--levels")) {
    all_ok = run_level(std::stoi(get("--concurrency", "1")), std::stoi(get("--requests", "16")),
                       std::stoi(get("--offset", "0")), true);
  } else {
    auto L = split_ints(a["--levels"]), N = split_ints(a["--requests-list"]), O = split_ints(a["--offsets"]);
    for (size_t i = 0; i < L.size(); ++i) all_ok &= run_level(L[i], N[i], O[i], true);
  }
  mm_engine_destroy(e);
  return all_ok ? 0 : 1;
}
