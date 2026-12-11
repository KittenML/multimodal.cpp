// libFuzzer target for the public C ABI (core/include/multimodal.h) with the core's CPU stub plugins: TTS submit with
// arbitrary text / control JSON, ASR submit with arbitrary encoded audio (the in-process container decoder),
// mm_model_load with arbitrary options_json (the core JSON parser), voice lookup by arbitrary name.
// Build: -DMM_SERVER_FUZZ=ON with clang (target mm_fuzz_abi). Run with -max_len=4096 (stub-tts makes 50 ms of
// audio per input byte).
#include <cstdint>
#include <cstring>
#include <string>

#include "multimodal.h"

namespace {
mm_engine* g_e = nullptr;
mm_model_id g_tts = 0, g_asr = 0;

void init() {
  if (g_e) return;
  mm_engine_config c{};
  c.struct_size = sizeof(c);
  c.abi_version = MM_ABI_VERSION;
  c.device_kind = MM_DEVICE_CPU;
  mm_error err{};
  if (mm_engine_create(&c, &g_e, &err) != MM_OK) __builtin_trap();
  mm_model_desc d{};
  d.struct_size = sizeof(d);
  d.name = "stub-tts";
  if (mm_model_load(g_e, &d, &g_tts, &err) != MM_OK) __builtin_trap();
  d.name = "stub-asr";
  if (mm_model_load(g_e, &d, &g_asr, &err) != MM_OK) __builtin_trap();
}

// Waits for the terminal event of `id` (events of other ids cannot exist: one request at a time).
void drain(uint64_t id) {
  mm_event ev[16];
  for (int spins = 0; spins < 20000; ++spins) {
    int32_t n = 0;
    if (mm_poll(g_e, ev, 16, 50, &n) != MM_OK) __builtin_trap();
    bool done = false;
    for (int i = 0; i < n; ++i)
      if (ev[i].id == id && ev[i].kind == MM_EVENT_DONE) done = true;
    mm_events_release(g_e, ev, n);
    if (done) {
      mm_release(g_e, id);
      return;
    }
  }
  __builtin_trap();  // a request that never finishes is a bug (every request ends with exactly one DONE)
}
}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  init();
  if (size == 0) return 0;
  const uint8_t sel = data[0];
  const std::string s(reinterpret_cast<const char*>(data) + 1, size - 1);
  mm_error err{};
  switch (sel % 5) {
    case 0: {  // TTS text
      mm_tts_params p{};
      p.struct_size = sizeof(p);
      p.model = g_tts;
      p.text = s.data();
      p.text_len = s.size();
      p.format = MM_FORMAT_PCM;
      p.output = (sel >> 3) & 1 ? MM_OUTPUT_STREAM : MM_OUTPUT_COMPLETE;
      if ((sel >> 4) & 1) {
        p.flags |= MM_REQ_SEED;
        p.seed = 7;
      }
      mm_request_id id = 0;
      if (mm_tts_submit(g_e, &p, &id, &err) == MM_OK) drain(id);
      break;
    }
    case 1: {  // TTS control JSON (text fixed)
      mm_tts_params p{};
      p.struct_size = sizeof(p);
      p.model = g_tts;
      p.text = "fuzz";
      p.text_len = 4;
      p.format = MM_FORMAT_PCM;
      p.control_json = s.c_str();
      mm_request_id id = 0;
      if (mm_tts_submit(g_e, &p, &id, &err) == MM_OK) drain(id);
      break;
    }
    case 2: {  // ASR: encoded container bytes
      mm_asr_params a{};
      a.struct_size = sizeof(a);
      a.model = g_asr;
      a.audio = s.data();
      a.audio_len = s.size();
      a.input = MM_AUDIO_IN_ENCODED;
      a.audio_format = (sel >> 3) & 1 ? "wav" : nullptr;
      mm_request_id id = 0;
      if (mm_asr_submit(g_e, &a, &id, &err) == MM_OK) drain(id);
      break;
    }
    case 3: {  // model load with arbitrary options_json
      mm_model_desc d{};
      d.struct_size = sizeof(d);
      d.name = "stub-tts";
      d.options_json = s.c_str();
      mm_model_id m = 0;
      if (mm_model_load(g_e, &d, &m, &err) == MM_OK) mm_model_unload(g_e, m);
      break;
    }
    default: {  // voice lookup by name
      mm_voice_id v = 0;
      (void)mm_voice_lookup(g_e, g_tts, s.c_str(), &v, &err);
      break;
    }
  }
  return 0;
}
