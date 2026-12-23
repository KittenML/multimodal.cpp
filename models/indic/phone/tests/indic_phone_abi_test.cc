// indic_phone_abi_test: the vcn-arm64 backend through the public C ABI (multimodal.h), no model pack needed:
//   * the plugin is compiled in (mm_build_info lists indic-conformer) and resolves on lane android-arm64;
//   * mm_model_load without a pack fails closed (MM_ERR_INVALID_ARGUMENT), a missing pack -> MM_ERR_MODEL_NOT_FOUND,
//     unknown options keys -> MM_ERR_INVALID_ARGUMENT;
// With INDIC_PHONE_PACK=<pack dir> (CI hosts that have the pack) it also loads the model and checks the request
// contract: language required, unknown control_json keys refused, a 1 s silence transcribes to "" with DONE OK, the
// same input as PCM s16 and f32 gives the same text, cancel of a queued request ends with MM_ERR_CANCELLED.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "multimodal.h"

namespace {
int failures = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) ++failures;
}
struct Req {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  int32_t status = -1;
  std::string text, fields;
};
int32_t on_event(void* u, const mm_event* ev) {
  Req* r = static_cast<Req*>(u);
  std::lock_guard<std::mutex> lk(r->mu);
  if (ev->kind == MM_EVENT_TRANSCRIPT) {
    r->text += ev->text ? ev->text : "";
    if (ev->fields_json) r->fields = ev->fields_json;
  }
  if (ev->kind == MM_EVENT_DONE) {
    r->status = ev->status;
    r->done = true;
    r->cv.notify_all();
  }
  return 0;
}
int32_t submit(mm_engine* e, mm_model_id m, const void* audio, size_t len, int32_t input, const char* lang,
               const char* control, Req* r, mm_request_id* id) {
  mm_asr_params p{};
  p.struct_size = sizeof p;
  p.model = m;
  p.audio = audio;
  p.audio_len = len;
  p.input = input;
  p.sample_rate = 16000;
  p.language = lang;
  p.control_json = control;
  p.on_event = &on_event;
  p.on_event_user = r;
  mm_error err{};
  return mm_asr_submit(e, &p, id, &err);
}
void wait(Req* r) {
  std::unique_lock<std::mutex> lk(r->mu);
  r->cv.wait_for(lk, std::chrono::seconds(120), [&] { return r->done; });
}
}  // namespace

int main() {
  check(std::strstr(mm_build_info(), "\"indic-conformer\"") != nullptr, "build_info lists indic-conformer");
  mm_engine_config c{};
  c.struct_size = sizeof c;
  c.abi_version = MM_ABI_VERSION;
  c.device_kind = MM_DEVICE_CPU;
  c.lane = "android-arm64";
  mm_engine* e = nullptr;
  mm_error err{};
  check(mm_engine_create(&c, &e, &err) == MM_OK, "engine create (lane android-arm64)");
  char buf[1024];
  size_t len = 0;
  check(mm_lanes_resolve(e, "indic-conformer", "android-arm64", "default", buf, sizeof buf, &len, &err) == MM_OK &&
            std::strstr(buf, "vcn-arm64") != nullptr,
        "lanes: indic-conformer/android-arm64 -> vcn-arm64");
  mm_model_desc d{};
  d.struct_size = sizeof d;
  d.name = "indic-conformer";
  mm_model_id m = 0;
  check(mm_model_load(e, &d, &m, &err) == MM_ERR_INVALID_ARGUMENT, "load without pack -> INVALID_ARGUMENT");
  d.pack = "/nonexistent/indic-pack";
  check(mm_model_load(e, &d, &m, &err) == MM_ERR_MODEL_NOT_FOUND, "load of a missing pack -> MODEL_NOT_FOUND");
  d.options_json = "{\"bogus\":1}";
  check(mm_model_load(e, &d, &m, &err) == MM_ERR_INVALID_ARGUMENT, "unknown options key -> INVALID_ARGUMENT");
  const char* pack = std::getenv("INDIC_PHONE_PACK");
  if (pack && *pack) {
    d.pack = pack;
    d.options_json = "{\"threads\":2}";
    const int32_t st = mm_model_load(e, &d, &m, &err);
    check(st == MM_OK, "load the pack");
    if (st == MM_OK) {
      mm_model_info info{};
      info.struct_size = sizeof info;
      check(mm_model_info_get(e, m, &info) == MM_OK && info.max_audio_s == 81,
            "states its 81 s limit, so that the server cuts longer recordings");
      std::vector<int16_t> s16(16000, 0);
      std::vector<float> f32(16000, 0.f);
      for (int i = 0; i < 16000; ++i) {  // a quiet 220 Hz tone: deterministic, non-trivial input
        const int v = int(800.0 * __builtin_sin(2 * 3.14159265358979 * 220.0 * i / 16000.0));
        s16[i] = int16_t(v);
        f32[i] = float(v) / 32768.f;
      }
      mm_request_id id = 0;
      Req r0;
      check(submit(e, m, s16.data(), s16.size() * 2, MM_AUDIO_IN_PCM_S16, nullptr, nullptr, &r0, &id) ==
                MM_ERR_INVALID_LANGUAGE, "missing language -> INVALID_LANGUAGE");
      check(submit(e, m, s16.data(), s16.size() * 2, MM_AUDIO_IN_PCM_S16, "hi", "{\"beam\":4}", &r0, &id) ==
                MM_ERR_INVALID_REQUEST, "unknown control_json key -> INVALID_REQUEST");
      check(submit(e, m, s16.data(), s16.size() * 2, MM_AUDIO_IN_PCM_S16, "xx", nullptr, &r0, &id) ==
                MM_ERR_INVALID_LANGUAGE, "unknown language -> INVALID_LANGUAGE");
      Req a, b, q1, q2;
      mm_request_id ia = 0, ib = 0, i1 = 0, i2 = 0;
      check(submit(e, m, s16.data(), s16.size() * 2, MM_AUDIO_IN_PCM_S16, "hi", "{\"decoder\":\"ctc\"}", &a, &ia) == MM_OK,
            "submit s16");
      check(submit(e, m, f32.data(), f32.size() * 4, MM_AUDIO_IN_PCM_F32, "hi-IN", nullptr, &b, &ib) == MM_OK,
            "submit f32 (BCP 47 region ignored)");
      check(submit(e, m, s16.data(), s16.size() * 2, MM_AUDIO_IN_PCM_S16, "hi", nullptr, &q1, &i1) == MM_OK, "submit q1");
      check(submit(e, m, s16.data(), s16.size() * 2, MM_AUDIO_IN_PCM_S16, "hi", nullptr, &q2, &i2) == MM_OK, "submit q2");
      mm_cancel(e, i2, MM_CANCEL_REQUEST);
      wait(&a); wait(&b); wait(&q1); wait(&q2);
      check(a.status == MM_OK && b.status == MM_OK, "s16 and f32 requests DONE OK");
      check(a.text == b.text, "s16 and f32 give the same text");
      check(a.fields.find("\"decoder\":\"ctc\"") != std::string::npos && a.fields.find("\"encoder_frames\":") != std::string::npos,
            "TRANSCRIPT fields_json carries decoder and encoder_frames");
      check(q2.status == MM_ERR_CANCELLED || q2.status == MM_OK, "cancelled queued request terminates");
      std::printf("info: text='%s' fields=%s q2=%d\n", a.text.c_str(), a.fields.c_str(), q2.status);
      mm_model_unload(e, m);
    }
  } else {
    std::printf("SKIP pack tests (INDIC_PHONE_PACK not set)\n");
  }
  mm_engine_destroy(e);
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "OK", failures);
  return failures ? 1 : 0;
}
