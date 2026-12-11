// SPDX-License-Identifier: Apache-2.0
// sano-abi-cli: the "sano" plugin through the Multimodal.cpp C ABI only (multimodal.h; links libmultimodal, nothing else of
// ours). Bring-up, cross-ISA byte checks (qemu) and adb-shell probes of the production path; timed claims run in the
// app harness. One JSON line per event.
//   sano-abi-cli --pack DIR [--lanes lanes.json] [--options '{"threads":2}'] --fixtures fixtures.json
//                [--format f32|pcm] [--stream] [--out DIR] [--repeat R] [--cancel-after N] [--loop-seconds S]
//   fixtures.json: {"cold": {id, text}, "warmup": [...], "timed": [...]} (the phone bundle's file) or a JSONL file of
//   {"id", "text"} rows (--jsonl).
#include <fcntl.h>
#include <unistd.h>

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

#include "../../../../core/src/registry/json_lite.h"
#include "multimodal.h"

namespace {

using clk = std::chrono::steady_clock;
double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

[[noreturn]] void die(const std::string& m) {
  std::fprintf(stderr, "sano-abi-cli: %s\n", m.c_str());
  std::exit(1);
}

struct Collector {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<uint8_t> audio;
  bool done = false;
  int32_t status = 0;
  std::string error, metrics;
  int chunks = 0;
  clk::time_point first;
  bool have_first = false;
  int cancel_after = 0;
};

int32_t on_event(void* user, const mm_event* e) {
  auto* c = static_cast<Collector*>(user);
  std::lock_guard<std::mutex> lk(c->mu);
  if (e->kind == MM_EVENT_AUDIO) {
    if (e->data_len) {
      if (!c->have_first) {
        c->first = clk::now();
        c->have_first = true;
      }
      c->audio.insert(c->audio.end(), e->data, e->data + e->data_len);
      ++c->chunks;
      if (c->cancel_after > 0 && c->chunks >= c->cancel_after) return 1;  // nonzero cancels the request
    }
  } else if (e->kind == MM_EVENT_METRICS) {
    c->metrics = e->fields_json ? e->fields_json : "";
  } else if (e->kind == MM_EVENT_DONE) {
    c->status = e->status;
    if (e->error) c->error = e->error->message;
    c->done = true;
    c->cv.notify_all();
  }
  return 0;
}

std::string read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) die("cannot read " + p);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

double write_file(const std::string& path, const std::vector<uint8_t>& b) {
  const auto t0 = clk::now();
  const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
  if (fd < 0) die("open " + path);
  size_t off = 0;
  while (off < b.size()) {
    const ssize_t n = ::write(fd, b.data() + off, b.size() - off);
    if (n <= 0) die("write " + path);
    off += size_t(n);
  }
  ::fsync(fd);
  ::close(fd);
  return ms(t0, clk::now());
}

std::string status_field(const char* key) {
  std::ifstream f("/proc/self/status");
  std::string l;
  while (std::getline(f, l))
    if (l.rfind(key, 0) == 0) {
      size_t i = l.find_first_of("0123456789");
      return i == std::string::npos ? "0" : l.substr(i, l.find(' ', i) - i);
    }
  return "0";
}

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--stream" || k == "--jsonl") {
      a[k] = "1";
      continue;
    }
    if (i + 1 >= argc) die("missing value for " + k);
    a[k] = argv[++i];
  }
  auto get = [&](const char* k, const std::string& d) { return a.count(k) ? a[k] : d; };
  const std::string pack = get("--pack", ""), fixtures = get("--fixtures", ""), out_dir = get("--out", "");
  const std::string lanes = get("--lanes", ""), options = get("--options", "{}"), format = get("--format", "f32");
  const bool stream = a.count("--stream") > 0;
  const int repeat = std::stoi(get("--repeat", "1")), cancel_after = std::stoi(get("--cancel-after", "0"));
  const double loop_s = std::stod(get("--loop-seconds", "0"));
  if (pack.empty() || fixtures.empty()) die("--pack and --fixtures are required");

  std::vector<std::pair<std::string, std::pair<std::string, std::string>>> reqs;  // phase, (id, text)
  {
    const std::string txt = read_file(fixtures);
    if (txt.find_first_not_of(" \t\r\n") == std::string::npos) {
      // no requests: load-time probe only
    } else if (a.count("--jsonl")) {
      std::stringstream ss(txt);
      std::string line;
      while (std::getline(ss, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        vc::json::Value v;
        std::string err;
        if (!vc::json::parse(line, &v, &err)) die("fixtures: " + err);
        reqs.push_back({"q", {v.string_or("id", ""), v.string_or("text", "")}});
      }
    } else {
      vc::json::Value root;
      std::string err;
      if (!vc::json::parse(txt, &root, &err)) die("fixtures: " + err);
      const auto* cold = root.get("cold");
      if (cold) reqs.push_back({"cold", {cold->string_or("id", ""), cold->string_or("text", "")}});
      for (const char* ph : {"warmup", "timed"})
        if (const auto* arr = root.get(ph))
          for (const auto& x : arr->arr) reqs.push_back({ph, {x.string_or("id", ""), x.string_or("text", "")}});
    }
  }
  const std::string hwm0 = status_field("VmHWM");
  const auto t0 = clk::now();
  mm_engine_config cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.abi_version = MM_ABI_VERSION;
  cfg.device_kind = MM_DEVICE_CPU;
  if (!lanes.empty()) cfg.lanes_json = lanes.c_str();
  mm_engine* eng = nullptr;
  mm_error err{};
  if (mm_engine_create(&cfg, &eng, &err) != MM_OK) die(std::string("mm_engine_create: ") + err.message);
  const auto t1 = clk::now();
  mm_model_desc d{};
  d.struct_size = sizeof d;
  d.name = "sano";
  d.pack = pack.c_str();
  d.options_json = options.c_str();
  if (a.count("--sha256")) d.sha256 = a["--sha256"].c_str();
  mm_model_id model = 0;
  if (mm_model_load(eng, &d, &model, &err) != MM_OK) die(std::string("mm_model_load: ") + err.message);
  const auto t2 = clk::now();
  std::vector<char> buf(1 << 16);
  size_t len = 0;
  std::string stats = "{}";
  if (mm_stats_json(eng, buf.data(), buf.size(), &len) == MM_OK) stats.assign(buf.data(), strnlen(buf.data(), buf.size()));
  mm_model_info info{};
  info.struct_size = sizeof info;
  mm_model_info_get(eng, model, &info);
  std::printf("{\"event\":\"loaded\",\"engine_create_ms\":%.3f,\"model_load_ms\":%.3f,\"backend\":\"%s\",\"lane\":\"%s\","
              "\"tier\":\"%s\",\"caps\":%u,\"sample_rate\":%d,\"vmhwm_kb_preload\":%s,\"vmhwm_kb_loaded\":%s,"
              "\"build\":%s,\"stats\":%s}\n",
              ms(t0, t1), ms(t1, t2), info.backend, info.lane, info.precision_tier ? "P" : "X", info.caps,
              info.sample_rate, hwm0.c_str(), status_field("VmHWM").c_str(), mm_build_info(), stats.c_str());
  std::fflush(stdout);

  const int32_t fmt = format == "pcm" ? MM_FORMAT_PCM : format == "wav" ? MM_FORMAT_WAV : MM_FORMAT_F32;
  const int bps = fmt == MM_FORMAT_F32 ? 4 : 2;
  const auto loop_start = clk::now();
  for (int rep = 0;; ++rep) {
    if (loop_s <= 0 && rep >= repeat) break;
    if (loop_s > 0 && ms(loop_start, clk::now()) > loop_s * 1000.0) break;
    for (const auto& [phase, it] : reqs) {
      if (rep > 0 && phase == "cold") continue;
      Collector c;
      c.cancel_after = cancel_after;
      mm_tts_params p{};
      p.struct_size = sizeof p;
      p.flags = MM_REQ_METRICS;
      p.model = model;
      p.text = it.second.data();
      p.text_len = it.second.size();
      p.format = fmt;
      p.output = stream ? MM_OUTPUT_STREAM : MM_OUTPUT_COMPLETE;
      p.on_event = &on_event;
      p.on_event_user = &c;
      mm_request_id id = 0;
      const auto r0 = clk::now();
      if (mm_tts_submit(eng, &p, &id, &err) != MM_OK) die(std::string("mm_tts_submit: ") + err.message);
      {
        std::unique_lock<std::mutex> lk(c.mu);
        c.cv.wait(lk, [&] { return c.done; });
      }
      const auto r1 = clk::now();
      mm_release(eng, id);
      double wms = 0;
      if (!out_dir.empty() && c.status == MM_OK)
        wms = write_file(out_dir + "/" + phase + "-" + it.first + (rep ? "-r" + std::to_string(rep) : "") +
                             (fmt == MM_FORMAT_F32 ? ".f32le" : fmt == MM_FORMAT_WAV ? ".wav" : ".s16le"),
                         c.audio);
      const size_t hdr = fmt == MM_FORMAT_WAV ? 44 : 0;
      const double samples = c.audio.size() > hdr ? double(c.audio.size() - hdr) / bps : 0;
      const double dur = samples / (info.sample_rate ? info.sample_rate : 22050);
      std::printf("{\"rep\":%d,\"phase\":\"%s\",\"id\":\"%s\",\"status\":%d,\"error\":\"%s\",\"bytes\":%zu,\"chunks\":%d,"
                  "\"samples\":%.0f,\"request_ms\":%.3f,\"first_audio_ms\":%.3f,\"write_ms\":%.3f,\"rtf\":%.5f,"
                  "\"vmhwm_kb\":%s,\"metrics\":%s}\n",
                  rep, phase.c_str(), it.first.c_str(), c.status, c.error.c_str(), c.audio.size(), c.chunks, samples,
                  ms(r0, r1), c.have_first ? ms(r0, c.first) : -1.0, wms, dur > 0 ? (ms(r0, r1) + wms) / 1000.0 / dur : 0,
                  status_field("VmHWM").c_str(), c.metrics.empty() ? "{}" : c.metrics.c_str());
      std::fflush(stdout);
    }
  }
  if (mm_stats_json(eng, buf.data(), buf.size(), &len) == MM_OK) stats.assign(buf.data(), strnlen(buf.data(), buf.size()));
  std::printf("{\"event\":\"end\",\"vmhwm_kb\":%s,\"vmrss_kb\":%s,\"stats\":%s}\n", status_field("VmHWM").c_str(),
              status_field("VmRSS").c_str(), stats.c_str());
  mm_model_unload(eng, model);
  mm_engine_destroy(eng);
  return 0;
}
