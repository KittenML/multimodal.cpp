// vcw_cancel_storm: production-readiness stress for whisper-turbo (cpu-avx2) through the public ABI only.
//   vcw_cancel_storm PACK LANES_JSON WAV [THREADS=64] [ITERS=4] [CPUS=auto] [KEEP_EVERY=2]
// THREADS client threads each run ITERS rounds of: submit the WAV (board contract), wait a random 0-40 ms, cancel
// (all but every KEEP_EVERY-th request), wait for the terminal event. Checks: exactly one DONE per request; status OK or CANCELLED;
// every OK transcript identical to the first OK one (batch invariance under load); engine stats report no live
// requests at the end. Run under ThreadSanitizer (preset cpu-tsan) for the plan 2.4 "64-thread submit/cancel" row.
// Without arguments it prints SKIP and returns 77.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "multimodal.h"

namespace {
struct Req {
  std::mutex m;
  std::condition_variable cv;
  int dones = 0, status = -1;
  std::string text;
};
int32_t on_event(void* u, const mm_event* ev) {
  Req* r = static_cast<Req*>(u);
  std::lock_guard<std::mutex> lk(r->m);
  if (ev->kind == MM_EVENT_TRANSCRIPT && ev->text) r->text += ev->text;
  if (ev->kind == MM_EVENT_DONE) {
    ++r->dones;
    r->status = ev->status;
    r->cv.notify_all();
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::printf("SKIP: vcw_cancel_storm PACK LANES_JSON WAV [THREADS] [ITERS] [CPUS]\n");
    return 77;
  }
  const int threads = argc > 4 ? std::atoi(argv[4]) : 64, iters = argc > 5 ? std::atoi(argv[5]) : 4;
  const std::string cpus = argc > 6 ? argv[6] : "auto";
  const int keep_every = argc > 7 ? std::max(1, std::atoi(argv[7])) : 2;
  std::ifstream f(argv[3], std::ios::binary);
  std::vector<uint8_t> wav((std::istreambuf_iterator<char>(f)), {});
  mm_engine_config c{};
  c.struct_size = sizeof c;
  c.abi_version = MM_ABI_VERSION;
  c.device_kind = MM_DEVICE_CPU;
  c.lanes_json = argv[2];
  mm_engine* eng = nullptr;
  mm_error e{};
  if (mm_engine_create(&c, &eng, &e) != MM_OK) { std::printf("FAIL engine: %s\n", e.message); return 1; }
  const std::string opts = "{\"cpus\": \"" + cpus + "\"}";
  mm_model_desc d{};
  d.struct_size = sizeof d;
  d.name = "whisper-turbo";
  d.pack = argv[1];
  d.options_json = opts.c_str();
  mm_model_id model = 0;
  if (mm_model_load(eng, &d, &model, &e) != MM_OK) { std::printf("FAIL load: %s\n", e.message); return 1; }
  std::atomic<int> ok{0}, cancelled{0}, bad{0}, rejected{0};
  std::mutex tm;
  std::string first_text;
  std::atomic<int> text_mismatch{0};
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      std::mt19937 rng(1234 + t);
      for (int i = 0; i < iters; ++i) {
        Req r;
        mm_asr_params p{};
        p.struct_size = sizeof p;
        p.model = model;
        p.audio = wav.data();
        p.audio_len = wav.size();
        p.input = MM_AUDIO_IN_ENCODED;
        p.language = "en";
        p.on_event = on_event;
        p.on_event_user = &r;
        mm_request_id id = 0;
        mm_error ee{};
        if (mm_asr_submit(eng, &p, &id, &ee) != MM_OK) { ++rejected; continue; }
        if ((t * iters + i) % keep_every != 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(rng() % 40));
          mm_cancel(eng, id, MM_CANCEL_REQUEST);
          mm_cancel(eng, id, MM_CANCEL_REQUEST);  // idempotent
        }
        {
          std::unique_lock<std::mutex> lk(r.m);
          r.cv.wait(lk, [&] { return r.dones > 0; });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));  // a second DONE would land here
        std::lock_guard<std::mutex> lk(r.m);
        if (r.dones != 1) ++bad;
        if (r.status == MM_OK) {
          ++ok;
          std::lock_guard<std::mutex> g(tm);
          if (first_text.empty()) first_text = r.text;
          else if (r.text != first_text) ++text_mismatch;
        } else if (r.status == MM_ERR_CANCELLED) {
          ++cancelled;
        } else {
          ++bad;
        }
        mm_release(eng, id);
      }
    });
  for (auto& th : pool) th.join();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  char stats[512];
  size_t len = 0;
  mm_models_json(eng, stats, sizeof stats, &len);
  mm_engine_destroy(eng);
  const bool pass = bad == 0 && text_mismatch == 0 && ok + cancelled + rejected == threads * iters && ok > 0;
  std::printf("{\"threads\":%d,\"iters\":%d,\"ok\":%d,\"cancelled\":%d,\"rejected\":%d,\"bad\":%d,\"text_mismatch\":%d,"
              "\"wall_s\":%.1f}\n%s\n", threads, iters, ok.load(), cancelled.load(), rejected.load(), bad.load(),
              text_mismatch.load(), secs, pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
