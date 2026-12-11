// vcw_abi_check: drives the whisper-turbo plugin ONLY through the public C ABI (multimodal.h) in a closed loop.
//   vcw_abi_check --lanes config/lanes.json --pack MODEL.bin --list files.txt --concurrency 16 [--options JSON]
//                 [--out results.jsonl] [--cancel-every N]
// files.txt: one "<id>\t<wav path>" per line. Writes one JSON line per request: id, status, ms, text.
// --cancel-every N cancels every Nth request right after submit (cancellation path check: each must end with
// exactly one DONE carrying MM_ERR_CANCELLED or OK if it finished first).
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

struct Slot {
  std::mutex m;
  std::condition_variable cv;
  bool done = false;
  int status = 0;
  int transcripts = 0, dones = 0;
  std::string text, err;
};

int32_t on_event(void* user, const mm_event* ev) {
  Slot* s = static_cast<Slot*>(user);
  std::lock_guard<std::mutex> lk(s->m);
  if (ev->kind == MM_EVENT_TRANSCRIPT) { s->text += ev->text ? ev->text : ""; s->transcripts++; }
  if (ev->kind == MM_EVENT_DONE) {
    s->dones++;
    s->status = ev->status;
    if (ev->error) s->err = ev->error->message;
    s->done = true;
    s->cv.notify_all();
  }
  return 0;
}

std::string esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if ((unsigned char)c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += c;
  }
  return o;
}

std::vector<char> read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot read %s\n", p.c_str()); std::exit(2); }
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
  auto get = [&](const char* k, const char* d) { return a.count(k) ? a[k] : std::string(d ? d : ""); };
  const int conc = std::atoi(get("--concurrency", "4").c_str());
  const int cancel_every = std::atoi(get("--cancel-every", "0").c_str());
  std::vector<std::pair<std::string, std::string>> files;
  {
    std::ifstream f(get("--list", ""));
    std::string line;
    while (std::getline(f, line)) {
      auto t = line.find('\t');
      if (t != std::string::npos) files.push_back({line.substr(0, t), line.substr(t + 1)});
    }
  }
  if (files.empty()) { std::fprintf(stderr, "no files (--list)\n"); return 2; }

  const auto t_create = std::chrono::steady_clock::now();
  mm_engine_config cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.abi_version = MM_ABI_VERSION;
  cfg.device_kind = MM_DEVICE_HIP;
  const std::string lanes = get("--lanes", ""), lane = get("--lane", "amd-rx7900xtx");
  cfg.lanes_json = lanes.empty() ? nullptr : lanes.c_str();
  cfg.lane = lane.c_str();
  mm_engine* eng = nullptr;
  mm_error err{};
  if (mm_engine_create(&cfg, &eng, &err) != MM_OK) { std::fprintf(stderr, "engine: %s\n", err.message); return 1; }
  const std::string pack = get("--pack", ""), opts = get("--options", "{}");
  mm_model_desc d{};
  d.struct_size = sizeof d;
  d.name = "whisper-turbo";
  d.pack = pack.c_str();
  d.options_json = opts.c_str();
  mm_model_id model = 0;
  if (mm_model_load(eng, &d, &model, &err) != MM_OK) { std::fprintf(stderr, "load: %s\n", err.message); return 1; }
  const double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_create).count();
  mm_model_info info{};
  info.struct_size = sizeof info;
  mm_model_info_get(eng, model, &info);
  std::fprintf(stderr, "ready %.3f s backend=%s lane=%s caps=0x%x device_bytes=%llu\n", ready_s, info.backend, info.lane,
               info.caps, (unsigned long long)info.device_bytes);

  std::FILE* out = std::fopen(get("--out", "/dev/stdout").c_str(), "w");
  std::atomic<size_t> next{0};
  std::atomic<int> bad{0};
  std::mutex om;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> th;
  for (int w = 0; w < conc; ++w)
    th.emplace_back([&] {
      while (true) {
        const size_t i = next.fetch_add(1);
        if (i >= files.size()) return;
        std::vector<char> wav = read_file(files[i].second);
        Slot s;
        mm_asr_params p{};
        p.struct_size = sizeof p;
        p.model = model;
        p.audio = wav.data();
        p.audio_len = wav.size();
        p.input = MM_AUDIO_IN_ENCODED;
        p.audio_format = "wav";
        p.language = "en";
        p.task = MM_ASR_TRANSCRIBE;
        p.on_event = on_event;
        p.on_event_user = &s;
        const auto ts = std::chrono::steady_clock::now();
        mm_request_id rid = 0;
        mm_error e{};
        int rc = mm_asr_submit(eng, &p, &rid, &e);
        if (rc == MM_OK && cancel_every > 0 && (i % cancel_every) == 0) mm_cancel(eng, rid, MM_CANCEL_REQUEST);
        if (rc == MM_OK) {
          std::unique_lock<std::mutex> lk(s.m);
          s.cv.wait(lk, [&] { return s.done; });
        } else {
          s.status = rc;
          s.err = e.message;
        }
        // DONE is the last event of an id: give a racing duplicate a moment to show up before checking the count
        std::this_thread::sleep_for(std::chrono::milliseconds(rc == MM_OK ? 1 : 0));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
        {
          std::lock_guard<std::mutex> lk(s.m);
          if (rc == MM_OK && (s.dones != 1 || (s.status == MM_OK && s.transcripts != 1))) bad++;
        }
        std::lock_guard<std::mutex> lk(om);
        std::fprintf(out, "{\"id\":\"%s\",\"status\":%d,\"ms\":%.3f,\"dones\":%d,\"text\":\"%s\",\"error\":\"%s\"}\n",
                     esc(files[i].first).c_str(), s.status, ms, s.dones, esc(s.text).c_str(), esc(s.err).c_str());
      }
    });
  for (auto& t : th) t.join();
  const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fclose(out);
  std::fprintf(stderr, "requests %zu concurrency %d elapsed %.3f s -> %.3f req/s; event-contract violations %d\n",
               files.size(), conc, el, files.size() / el, bad.load());
  if (getenv("VCW_STATS")) {  // engine + plugin stats (per-op GPU profile with VCW_PROFILE=2)
    std::vector<char> buf(1 << 20);
    size_t len = 0;
    if (mm_stats_json(eng, buf.data(), buf.size(), &len) == MM_OK) std::fprintf(stderr, "stats %.*s\n", (int)len, buf.data());
  }
  mm_engine_destroy(eng);
  return bad.load() ? 3 : 0;
}
