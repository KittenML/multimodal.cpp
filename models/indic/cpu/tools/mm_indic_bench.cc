// mm_indic_bench: the indic-conformer plugin through the public C ABI (multimodal.h) only.
//
// 1. Correctness (the plugin's golden test): transcribes a fixture list at each concurrency level, checks the
//    transcripts against a reference column (vendor model_onnx.py outputs) and across levels (the B = 1/16/64
//    invariance gate), and exercises the request contract (missing / unknown language, unknown control key,
//    too-short audio, cancel of queued and running requests with the in-flight gauge back to 0).
// 2. Screens: closed-loop latency / throughput per level in one process (no HTTP). Not a registered number.
//
// Fixture list: TSV lines "id \t wav path \t language \t decoder (ctc|rnnt) \t expected text (optional)".
//   mm_indic_bench --pack DIR --lanes config/lanes.json --list fx.tsv [--levels 1,4,16] [--warm 4] [--rounds 1]
//                  [--options '{json}'] [--contract] [--out results.jsonl]
// Exit status: 0 = every check passed, 1 = a check failed, 2 = usage / setup error.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "multimodal.h"

namespace {

struct Fixture {
  std::string id, wav, lang, decoder, expected;
  std::vector<float> pcm;
};

struct Result {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  int32_t status = -1;
  std::string text, fields, err;
  double t_submit = 0, t_done = 0;
};

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<float> read_wav(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (b.size() < 44 || std::memcmp(b.data(), "RIFF", 4) || std::memcmp(b.data() + 8, "WAVE", 4))
    throw std::runtime_error("not a WAV: " + path);
  size_t p = 12;
  while (p + 8 <= b.size()) {
    uint32_t sz;
    std::memcpy(&sz, b.data() + p + 4, 4);
    if (!std::memcmp(b.data() + p, "data", 4)) {
      std::vector<float> s(std::min<size_t>(sz, b.size() - p - 8) / 2);
      for (size_t i = 0; i < s.size(); ++i) {
        int16_t v;
        std::memcpy(&v, b.data() + p + 8 + 2 * i, 2);
        s[i] = (float)v / 32768.f;  // what multimodal-server's WAV decoder produces for PCM16
      }
      return s;
    }
    p += 8 + sz + (sz & 1);
  }
  throw std::runtime_error("no data chunk: " + path);
}

std::string json_escape(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += (char)c;
    else if (c == '\n') o += "\\n";
    else if (c < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else o += (char)c;
  }
  return o;
}

int32_t on_event(void* user, const mm_event* ev) {
  auto* r = static_cast<Result*>(user);
  std::lock_guard<std::mutex> lk(r->mu);
  if (ev->kind == MM_EVENT_TRANSCRIPT) {
    r->text += ev->text ? ev->text : "";
    r->fields = ev->fields_json ? ev->fields_json : "";
  } else if (ev->kind == MM_EVENT_DONE) {
    r->status = ev->status;
    if (ev->error && ev->error->message[0]) r->err = ev->error->message;
    r->done = true;
    r->t_done = now_ms();
    r->cv.notify_all();
  }
  return 0;
}

struct Bench {
  mm_engine* e = nullptr;
  mm_model_id model = MM_INVALID_ID;

  // Returns the synchronous status; on MM_OK the result arrives through r.
  int32_t submit(const Fixture& fx, Result* r, mm_request_id* id, const char* lang_override = nullptr,
                 const char* control_override = nullptr, size_t n_override = (size_t)-1) {
    mm_asr_params p{};
    p.struct_size = sizeof p;
    p.model = model;
    p.audio = fx.pcm.data();
    p.audio_len = std::min(fx.pcm.size(), n_override) * sizeof(float);
    p.input = MM_AUDIO_IN_PCM_F32;
    p.sample_rate = 16000;
    p.language = lang_override ? (*lang_override ? lang_override : nullptr) : fx.lang.c_str();
    p.timestamps = MM_TIMESTAMPS_SEGMENT;
    const std::string control = "{\"decoder\":\"" + fx.decoder + "\"}";
    p.control_json = control_override ? control_override : control.c_str();
    p.on_event = &on_event;
    p.on_event_user = r;
    mm_error err{};
    r->t_submit = now_ms();
    const int32_t rc = mm_asr_submit(e, &p, id, &err);
    if (rc != MM_OK) r->err = err.message;
    return rc;
  }
  static void wait(Result* r) {
    std::unique_lock<std::mutex> lk(r->mu);
    r->cv.wait(lk, [&] { return r->done; });
  }
};

double pct(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const double pos = q * (v.size() - 1);
  const size_t i = (size_t)pos;
  return i + 1 < v.size() ? v[i] + (pos - i) * (v[i + 1] - v[i]) : v[i];
}

}  // namespace

int main(int argc, char** argv) {
  std::string pack, lanes, list, options = "{}", out_path, levels_s = "1", lane;
  int warm = 4, rounds = 1;
  bool contract = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--pack") pack = next();
    else if (a == "--lanes") lanes = next();
    else if (a == "--lane") lane = next();
    else if (a == "--list") list = next();
    else if (a == "--options") options = next();
    else if (a == "--out") out_path = next();
    else if (a == "--levels") levels_s = next();
    else if (a == "--warm") warm = std::atoi(next().c_str());
    else if (a == "--rounds") rounds = std::atoi(next().c_str());
    else if (a == "--contract") contract = true;
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (pack.empty() || list.empty()) {
    std::fprintf(stderr, "usage: mm_indic_bench --pack DIR --list fixtures.tsv [--lanes lanes.json] [--levels 1,4,16]\n");
    return 2;
  }
  std::vector<int> levels;
  {
    std::stringstream ss(levels_s);
    std::string x;
    while (std::getline(ss, x, ',')) levels.push_back(std::atoi(x.c_str()));
  }
  std::vector<Fixture> fx;
  {
    std::ifstream f(list);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      std::vector<std::string> col;
      std::stringstream ss(line);
      std::string c;
      while (std::getline(ss, c, '\t')) col.push_back(c);
      if (col.size() < 4) {
        std::fprintf(stderr, "bad fixture line: %s\n", line.c_str());
        return 2;
      }
      Fixture x{col[0], col[1], col[2], col[3], col.size() > 4 ? col[4] : std::string(), {}};
      try {
        x.pcm = read_wav(x.wav);
      } catch (const std::exception& ex) {
        std::fprintf(stderr, "%s\n", ex.what());
        return 2;
      }
      fx.push_back(std::move(x));
    }
  }
  if (fx.empty()) return 2;

  Bench b;
  mm_engine_config cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.abi_version = MM_ABI_VERSION;
  cfg.device_kind = MM_DEVICE_CPU;
  cfg.lanes_json = lanes.empty() ? nullptr : lanes.c_str();
  cfg.lane = lane.empty() ? nullptr : lane.c_str();
  mm_error err{};
  const double t_create = now_ms();
  if (mm_engine_create(&cfg, &b.e, &err) != MM_OK) {
    std::fprintf(stderr, "mm_engine_create: %s\n", err.message);
    return 2;
  }
  mm_model_desc d{};
  d.struct_size = sizeof d;
  d.name = "indic-conformer";
  d.pack = pack.c_str();
  d.options_json = options.c_str();
  if (mm_model_load(b.e, &d, &b.model, &err) != MM_OK) {
    std::fprintf(stderr, "mm_model_load: %s\n", err.message);
    return 2;
  }
  const double ready_ms = now_ms() - t_create;
  std::FILE* out = out_path.empty() ? nullptr : std::fopen(out_path.c_str(), "w");
  int failures = 0;
  auto check = [&](bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
  };
  std::printf("{\"kind\":\"load\",\"ready_ms\":%.1f}\n", ready_ms);

  // Warm-up: the first `warm` fixtures, sequentially, untimed.
  for (int i = 0; i < warm && i < (int)fx.size(); ++i) {
    Result r;
    mm_request_id id;
    if (b.submit(fx[i], &r, &id) != MM_OK) {
      std::fprintf(stderr, "warm-up submit failed: %s\n", r.err.c_str());
      return 1;
    }
    Bench::wait(&r);
    mm_release(b.e, id);
  }

  std::map<std::string, std::string> first_text;  // id/decoder -> transcript at the first level
  for (int round = 0; round < rounds; ++round) {
    for (int c : levels) {
      std::vector<Result> res(fx.size());
      std::vector<mm_request_id> ids(fx.size(), 0);
      std::atomic<size_t> next{0};
      const double t0 = now_ms();
      std::vector<std::thread> clients;
      std::atomic<int> submit_fail{0};
      for (int k = 0; k < c; ++k) {
        clients.emplace_back([&] {
          while (true) {
            const size_t i = next.fetch_add(1);
            if (i >= fx.size()) return;
            if (b.submit(fx[i], &res[i], &ids[i]) != MM_OK) {
              ++submit_fail;
              res[i].done = true;
              continue;
            }
            Bench::wait(&res[i]);
          }
        });
      }
      for (auto& t : clients) t.join();
      const double t1 = now_ms();
      std::vector<double> lat;
      int matches = 0, with_ref = 0, errors = 0, invariant = 0, compared = 0;
      for (size_t i = 0; i < fx.size(); ++i) {
        mm_release(b.e, ids[i]);
        if (res[i].status != MM_OK) {
          ++errors;
          continue;
        }
        lat.push_back(res[i].t_done - res[i].t_submit);
        if (!fx[i].expected.empty()) {
          ++with_ref;
          matches += res[i].text == fx[i].expected;
        }
        const std::string key = fx[i].id + "/" + fx[i].decoder;
        auto it = first_text.find(key);
        if (it == first_text.end()) first_text[key] = res[i].text;
        else {
          ++compared;
          invariant += it->second == res[i].text;
        }
        if (out)
          std::fprintf(out,
                       "{\"round\":%d,\"level\":%d,\"id\":\"%s\",\"language\":\"%s\",\"decoder\":\"%s\",\"ms\":%.3f,"
                       "\"match\":%s,\"text\":\"%s\",\"fields\":%s}\n",
                       round, c, fx[i].id.c_str(), fx[i].lang.c_str(), fx[i].decoder.c_str(),
                       res[i].t_done - res[i].t_submit,
                       fx[i].expected.empty() ? "null" : (res[i].text == fx[i].expected ? "true" : "false"),
                       json_escape(res[i].text).c_str(), res[i].fields.empty() ? "null" : res[i].fields.c_str());
      }
      std::printf("{\"kind\":\"level\",\"round\":%d,\"c\":%d,\"n\":%zu,\"errors\":%d,\"submit_fail\":%d,\"wall_s\":%.3f,"
                  "\"rps\":%.4f,\"p50_ms\":%.1f,\"p95_ms\":%.1f,\"mean_ms\":%.1f,\"ref_matches\":%d,\"ref_n\":%d,"
                  "\"invariant\":%d,\"compared\":%d}\n",
                  round, c, fx.size(), errors, submit_fail.load(), (t1 - t0) / 1000, fx.size() / ((t1 - t0) / 1000),
                  pct(lat, 0.5), pct(lat, 0.95),
                  lat.empty() ? 0 : [&] { double s = 0; for (double x : lat) s += x; return s / lat.size(); }(),
                  matches, with_ref, invariant, compared);
      check(errors == 0 && submit_fail == 0, "level c" + std::to_string(c) + ": every request succeeded");
      if (with_ref) check(matches == with_ref, "level c" + std::to_string(c) + ": transcripts == reference (" +
                                                   std::to_string(matches) + "/" + std::to_string(with_ref) + ")");
      if (compared) check(invariant == compared, "level c" + std::to_string(c) + ": transcripts == first level (" +
                                                      std::to_string(invariant) + "/" + std::to_string(compared) + ")");
    }
  }

  if (contract) {
    const Fixture& f0 = fx[0];
    auto expect_rc = [&](const char* what, int32_t want, const char* lang, const char* control, size_t n) {
      Result r;
      mm_request_id id = 0;
      int32_t rc = b.submit(f0, &r, &id, lang, control, n);
      if (rc == MM_OK) {  // some failures surface as the terminal event
        Bench::wait(&r);
        rc = r.status;
        mm_release(b.e, id);
      }
      check(rc == want, std::string(what) + " -> " + std::to_string(rc) + " (want " + std::to_string(want) + ")");
    };
    expect_rc("missing language", MM_ERR_INVALID_LANGUAGE, "", nullptr, (size_t)-1);
    expect_rc("unknown language 'xx'", MM_ERR_INVALID_LANGUAGE, "xx", nullptr, (size_t)-1);
    expect_rc("BCP-47 'hi-IN' accepted", MM_OK, "hi-IN", nullptr, (size_t)-1);
    expect_rc("unknown control key", MM_ERR_INVALID_REQUEST, nullptr, "{\"beam\":4}", (size_t)-1);
    expect_rc("bad decoder", MM_ERR_INVALID_REQUEST, nullptr, "{\"decoder\":\"ctx\"}", (size_t)-1);
    expect_rc("256 samples (too short)", MM_ERR_INVALID_AUDIO_DURATION, nullptr, nullptr, 256);
    expect_rc("257 samples", MM_OK, nullptr, nullptr, 257);
    // Cancel: 8 requests queued behind each other, cancel all right away; every one ends (OK or CANCELLED) and the
    // in-flight gauge returns to 0 within 100 ms of the last terminal event.
    std::vector<Result> rs(8);
    std::vector<mm_request_id> ids(8, 0);
    for (int i = 0; i < 8; ++i) b.submit(fx[i % fx.size()], &rs[i], &ids[i]);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const double tc = now_ms();
    for (int i = 0; i < 8; ++i) mm_cancel(b.e, ids[i], MM_CANCEL_REQUEST);
    int cancelled = 0;
    double last = tc;
    for (int i = 0; i < 8; ++i) {
      Bench::wait(&rs[i]);
      cancelled += rs[i].status == MM_ERR_CANCELLED;
      last = std::max(last, rs[i].t_done);
      check(rs[i].status == MM_OK || rs[i].status == MM_ERR_CANCELLED, "cancel: request " + std::to_string(i) + " ended");
    }
    for (int i = 0; i < 8; ++i) mm_release(b.e, ids[i]);
    mm_stats st{};
    st.struct_size = sizeof st;
    double gauge_ms = -1;
    for (int k = 0; k < 200; ++k) {
      mm_stats_get(b.e, &st);
      if (st.inflight_gauge == 0) {
        gauge_ms = now_ms() - last;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::printf("{\"kind\":\"cancel\",\"cancelled\":%d,\"of\":8,\"cancel_to_last_done_ms\":%.1f,\"gauge_zero_ms\":%.1f}\n",
                cancelled, last - tc, gauge_ms);
    check(cancelled >= 6, "cancel: at least 6 of 8 cancelled (" + std::to_string(cancelled) + ")");
    check(gauge_ms >= 0 && gauge_ms <= 100, "cancel: in-flight gauge back to 0 within 100 ms");
  }
  {
    char buf[4096];
    size_t len = 0;
    if (mm_stats_json(b.e, buf, sizeof buf, &len) == MM_OK) std::printf("{\"kind\":\"stats\",\"engine\":%s}\n", buf);
  }
  if (out) std::fclose(out);
  mm_engine_destroy(b.e);
  std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "OK", failures);
  return failures ? 1 : 0;
}
