// libvcw_abi_shim.so: the lane's vcwhisper.h functions implemented ONLY through the public Multimodal.cpp C ABI
// (multimodal.h -> libmultimodal -> whisper-turbo plugin, backend vck-hip). Lets the board's HTTP front (bench/
// vcw_board_server.py --lib libvcw_abi_shim.so) and other ctypes clients drive the production plugin path.
//   vcw_create(pack, lanes_json, max_active, err, errlen)   (second argument: lanes.json path, "" = built-in table)
#include <chrono>
#include <condition_variable>
#include <cstdio>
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
  auto p = j.find(std::string("\"") + k + "\":");
  return p == std::string::npos ? 0.0 : std::atof(j.c_str() + p + std::strlen(k) + 3);
}

}  // namespace

struct vcw_engine {
  mm_engine* eng = nullptr;
  mm_model_id model = 0;
};

extern "C" {

__attribute__((visibility("default"))) vcw_engine* vcw_create(const char* pack, const char* lanes_json, int max_active,
                                                              char* err, int errlen) {
  auto* h = new vcw_engine;
  mm_engine_config cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.abi_version = MM_ABI_VERSION;
  cfg.device_kind = MM_DEVICE_HIP;
  cfg.lanes_json = lanes_json && *lanes_json ? lanes_json : nullptr;
  cfg.lane = "amd-rx7900xtx";
  mm_error e{};
  if (mm_engine_create(&cfg, &h->eng, &e) != MM_OK) {
    if (err && errlen > 0) std::snprintf(err, errlen, "mm_engine_create: %s", e.message);
    delete h;
    return nullptr;
  }
  char opts[128];
  std::snprintf(opts, sizeof opts, "{\"max_active\": %d}", max_active > 0 ? max_active : 16);
  mm_model_desc d{};
  d.struct_size = sizeof d;
  d.name = "whisper-turbo";
  d.pack = pack;
  d.options_json = opts;
  if (mm_model_load(h->eng, &d, &h->model, &e) != MM_OK) {
    if (err && errlen > 0) std::snprintf(err, errlen, "mm_model_load: %s", e.message);
    mm_engine_destroy(h->eng);
    delete h;
    return nullptr;
  }
  return h;
}

__attribute__((visibility("default"))) int vcw_transcribe_pcm16(vcw_engine* h, const int16_t* pcm, int n, char* text,
                                                                int cap, double* tm) {
  Wait w;
  mm_asr_params p{};
  p.struct_size = sizeof p;
  p.flags = MM_REQ_METRICS;
  p.model = h->model;
  p.audio = pcm;
  p.audio_len = (size_t)n * 2;
  p.input = MM_AUDIO_IN_PCM_S16;
  p.sample_rate = 16000;
  p.language = "en";
  p.task = MM_ASR_TRANSCRIBE;
  p.on_event = on_event;
  p.on_event_user = &w;
  mm_request_id id = 0;
  mm_error e{};
  int rc = mm_asr_submit(h->eng, &p, &id, &e);
  if (rc != MM_OK) {
    if (text && cap > 0) std::snprintf(text, cap, "%s", e.message);
    return -rc;
  }
  {
    std::unique_lock<std::mutex> lk(w.m);
    w.cv.wait(lk, [&] { return w.done; });
  }
  mm_release(h->eng, id);
  if (w.status != MM_OK) {
    if (text && cap > 0) std::snprintf(text, cap, "%s", w.err.c_str());
    return -w.status;
  }
  if (text && cap > 0) std::snprintf(text, cap, "%s", w.text.c_str());
  if (tm) {
    const char* keys[6] = {"queue_ms", "mel_ms", "encode_ms", "decode_ms", "total_ms", "tokens"};
    for (int i = 0; i < 6; ++i) tm[i] = field(w.metrics, keys[i]);
  }
  return 0;
}

__attribute__((visibility("default"))) int vcw_stats(vcw_engine* h, char* out, int cap) {
  size_t len = 0;
  int rc = mm_models_json(h->eng, out, (size_t)cap, &len);
  return rc == MM_OK ? 0 : -rc;
}

__attribute__((visibility("default"))) void vcw_destroy(vcw_engine* h) {
  if (!h) return;
  mm_engine_destroy(h->eng);
  delete h;
}

}  // extern "C"
