// libvcw_cpu_abi_shim.so: the lane's blocking whisper_cpu.h calls (vcw_create / vcw_transcribe / vcw_destroy) implemented
// ONLY through the public Multimodal.cpp C ABI (multimodal.h -> libmultimodal -> whisper-turbo plugin, backend cpu-avx2).
// The board HTTP front end (cpu/bench/board_server.py --lib libvcw_cpu_abi_shim.so) then drives the production plugin
// path with the same ctypes signatures as the engine library, so lab arms differ only in what sits behind the ABI.
//   vcw_create(pack, cpus)  cpus: "0,1,2,3,4;6,7,8,9,10" (encoder ; decoder pool) or "" = the plugin's "auto" layout
//   env VCW_SHIM_LANES = lanes.json path (default: the built-in table), VCW_SHIM_OPTIONS = extra JSON object members
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include "multimodal.h"

namespace {

struct Wait {
  std::mutex m;
  std::condition_variable cv;
  bool done = false;
  int status = 0;
  std::string text, err, metrics;
};

int32_t on_event(void* user, const mm_event* ev) {
  Wait* w = static_cast<Wait*>(user);
  std::lock_guard<std::mutex> lk(w->m);
  if (ev->kind == MM_EVENT_TRANSCRIPT && ev->text) w->text += ev->text;
  if (ev->kind == MM_EVENT_METRICS && ev->fields_json) w->metrics = ev->fields_json;
  if (ev->kind == MM_EVENT_DONE) {
    w->status = ev->status;
    if (ev->error) w->err = ev->error->message;
    w->done = true;
    w->cv.notify_all();
  }
  return 0;
}

double field(const std::string& j, const char* k) {
  const std::string key = std::string("\"") + k + "\":";
  const auto p = j.find(key);
  return p == std::string::npos ? 0.0 : std::atof(j.c_str() + p + key.size());
}

}  // namespace

// Same layout as whisper_cpu.h's vcw_stats (the board server's ctypes Structure).
struct vcw_stats_shim {
  double mel_ms, encode_ms, decode_ms, total_ms, queue_ms;
  int segments, decode_steps, tokens, batch_peak;
};

struct vcw_engine {
  mm_engine* eng = nullptr;
  mm_model_id model = 0;
};

extern "C" {

__attribute__((visibility("default"))) vcw_engine* vcw_create(const char* pack, const char* cpus) {
  auto* h = new vcw_engine;
  mm_engine_config cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.abi_version = MM_ABI_VERSION;
  cfg.device_kind = MM_DEVICE_CPU;
  const char* lanes = std::getenv("VCW_SHIM_LANES");
  cfg.lanes_json = lanes && *lanes ? lanes : nullptr;
  mm_error e{};
  if (mm_engine_create(&cfg, &h->eng, &e) != MM_OK) {
    std::fprintf(stderr, "vcw_abi_shim: mm_engine_create: %s\n", e.message);
    delete h;
    return nullptr;
  }
  std::string opts = std::string("{\"cpus\": \"") + (cpus && *cpus ? cpus : "auto") + "\"";
  if (const char* x = std::getenv("VCW_SHIM_OPTIONS"); x && *x) opts += std::string(", ") + x;
  opts += "}";
  mm_model_desc d{};
  d.struct_size = sizeof d;
  d.name = "whisper-turbo";
  d.pack = pack;
  d.options_json = opts.c_str();
  if (mm_model_load(h->eng, &d, &h->model, &e) != MM_OK) {
    std::fprintf(stderr, "vcw_abi_shim: mm_model_load: %s\n", e.message);
    mm_engine_destroy(h->eng);
    delete h;
    return nullptr;
  }
  mm_model_info info{};
  info.struct_size = sizeof info;
  if (mm_model_info_get(h->eng, h->model, &info) == MM_OK)
    std::fprintf(stderr, "{\"event\":\"vcw_abi_shim_loaded\",\"backend\":\"%s\",\"lane\":\"%s\",\"tier\":%d}\n",
                 info.backend, info.lane, info.precision_tier);
  return h;
}

// Board contract: language en, transcribe, no timestamps, beam 5 (the plugin's defaults for these params).
__attribute__((visibility("default"))) int vcw_transcribe(vcw_engine* h, const float* pcm, int n, char* out, int cap,
                                                          vcw_stats_shim* stats) {
  if (!h || n < 0 || (n > 0 && !pcm)) return -1;
  Wait w;
  mm_asr_params p{};
  p.struct_size = sizeof p;
  p.flags = MM_REQ_METRICS;
  p.model = h->model;
  p.audio = pcm;
  p.audio_len = (size_t)n * sizeof(float);
  p.input = MM_AUDIO_IN_PCM_F32;
  p.sample_rate = 16000;
  p.language = "en";
  p.task = MM_ASR_TRANSCRIBE;
  p.timestamps = MM_TIMESTAMPS_NONE;
  p.on_event = on_event;
  p.on_event_user = &w;
  mm_request_id id = 0;
  mm_error e{};
  if (mm_asr_submit(h->eng, &p, &id, &e) != MM_OK) {
    std::fprintf(stderr, "vcw_abi_shim: mm_asr_submit: %s\n", e.message);
    return -1;
  }
  {
    std::unique_lock<std::mutex> lk(w.m);
    w.cv.wait(lk, [&] { return w.done; });
  }
  mm_release(h->eng, id);
  if (w.status != MM_OK) {
    std::fprintf(stderr, "vcw_abi_shim: request failed: %s\n", w.err.c_str());
    return -1;
  }
  if (stats) {
    stats->queue_ms = field(w.metrics, "queue_ms");
    stats->mel_ms = field(w.metrics, "mel_ms");
    stats->encode_ms = field(w.metrics, "encode_ms");
    stats->decode_ms = field(w.metrics, "decode_ms");
    stats->total_ms = field(w.metrics, "total_ms");
    stats->segments = (int)field(w.metrics, "windows");
    stats->decode_steps = (int)field(w.metrics, "decode_steps");
    stats->tokens = (int)field(w.metrics, "tokens");
    stats->batch_peak = (int)field(w.metrics, "batch_peak");
  }
  const int len = (int)w.text.size();
  if (len <= cap && out) std::memcpy(out, w.text.data(), (size_t)len);
  return len;
}

__attribute__((visibility("default"))) void vcw_destroy(vcw_engine* h) {
  if (!h) return;
  mm_engine_destroy(h->eng);
  delete h;
}

}  // extern "C"
