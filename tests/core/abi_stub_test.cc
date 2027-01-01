// The multimodal.h C ABI end to end on the CPU stub models: no GPU, no model files.
// Covers: create / ABI mismatch, model load / lookup / info / NO_BACKEND, TTS poll path, seeded determinism,
// per-request callbacks, the engine sink, cancel, release rules, sessions, ASR offline + streaming, admission
// (MM_ERR_OVERLOADED), old callers (smaller struct_size), stats / metrics, and a 64-thread submit/cancel storm.
#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "mm_test.h"
#include "multimodal.h"

namespace {

mm_engine* make_engine(uint32_t flags = 0, int32_t max_inflight = 0, const char* lanes = nullptr) {
  mm_engine_config c{};
  c.struct_size = sizeof(c);
  c.abi_version = MM_ABI_VERSION;
  c.device_kind = MM_DEVICE_CPU;
  c.flags = flags;
  c.max_inflight = max_inflight;
  c.lanes_json = lanes;
  mm_engine* e = nullptr;
  mm_error err{};
  const int32_t rc = mm_engine_create(&c, &e, &err);
  if (rc != MM_OK) std::printf("  create: %d %s\n", rc, err.message);
  return e;
}

mm_model_id load(mm_engine* e, const char* name, const char* options = nullptr) {
  mm_model_desc d{};
  d.struct_size = sizeof(d);
  d.name = name;
  d.options_json = options;
  mm_model_id id = 0;
  mm_error err{};
  const int32_t rc = mm_model_load(e, &d, &id, &err);
  if (rc != MM_OK) std::printf("  load %s: %d %s\n", name, rc, err.message);
  return id;
}

struct Result {
  std::string bytes;
  int32_t status = -1;
  int audio_events = 0;
  int phrase_done = 0;
  std::string transcript;
  uint64_t last_seq = 0;
  bool seq_ok = true;
};

// Polls until `id` reaches its terminal event.
Result wait_poll(mm_engine* e, uint64_t id) {
  Result r;
  bool done = false;
  uint64_t expect = 0;
  for (int spins = 0; !done && spins < 3000; ++spins) {
    mm_event ev[8];
    int32_t n = 0;
    if (mm_poll(e, ev, 8, 10, &n) != MM_OK) break;
    for (int32_t i = 0; i < n; ++i) {
      if (ev[i].id != id) continue;
      if (ev[i].seq != expect++) r.seq_ok = false;
      if (ev[i].kind == MM_EVENT_AUDIO) {
        r.bytes.append(reinterpret_cast<const char*>(ev[i].data), ev[i].data_len);
        r.audio_events++;
      } else if (ev[i].kind == MM_EVENT_PHRASE_DONE) {
        r.phrase_done++;
      } else if (ev[i].kind == MM_EVENT_TRANSCRIPT) {
        r.transcript = ev[i].text ? ev[i].text : "";
      } else if (ev[i].kind == MM_EVENT_DONE) {
        r.status = ev[i].status;
        done = true;
      }
    }
    mm_events_release(e, ev, n);
  }
  return r;
}

uint64_t submit_tts(mm_engine* e, mm_model_id m, const std::string& text, uint64_t seed, int32_t output,
                    mm_event_cb cb = nullptr, void* user = nullptr, int32_t* rc_out = nullptr) {
  mm_tts_params p{};
  p.struct_size = sizeof(p);
  p.model = m;
  p.text = text.c_str();
  p.text_len = text.size();
  p.flags = MM_REQ_SEED;
  p.seed = seed;
  p.output = output;
  p.format = MM_FORMAT_PCM;
  p.on_event = cb;
  p.on_event_user = user;
  uint64_t id = 0;
  mm_error err{};
  const int32_t rc = mm_tts_submit(e, &p, &id, &err);
  if (rc_out) *rc_out = rc;
  return rc == MM_OK ? id : 0;
}

}  // namespace

TEST(create_and_abi_mismatch) {
  mm_engine_config c{};
  c.struct_size = sizeof(c);
  c.abi_version = MM_ABI_VERSION + 1;
  mm_engine* e = nullptr;
  mm_error err{};
  CHECK(mm_engine_create(&c, &e, &err) == MM_ERR_ABI_MISMATCH);
  CHECK(e == nullptr);
  CHECK(std::strlen(err.message) > 0);
  CHECK(mm_abi_version() == MM_ABI_VERSION);
  CHECK(std::strstr(mm_build_info(), "\"stub-tts\"") != nullptr);
  mm_engine_destroy(nullptr);
}

TEST(model_registry) {
  mm_engine* e = make_engine();
  CHECK(e != nullptr);
  const mm_model_id tts = load(e, "stub-tts");
  CHECK(tts != 0);
  mm_model_id again = 0;
  CHECK(mm_model_lookup(e, "stub-tts", &again) == MM_OK && again == tts);
  mm_model_desc d{};
  d.struct_size = sizeof(d);
  d.name = "no-such-model";
  mm_model_id x = 0;
  mm_error err{};
  CHECK(mm_model_load(e, &d, &x, &err) == MM_ERR_MODEL_NOT_FOUND);
  CHECK(std::string(err.code) == "model_not_found" && err.http_status == 404);
  d.name = "stub-tts";
  CHECK(mm_model_load(e, &d, &x, &err) == MM_ERR_INVALID_REQUEST);  // already loaded
  mm_model_info info{};
  info.struct_size = sizeof(info);
  CHECK(mm_model_info_get(e, tts, &info) == MM_OK);
  CHECK(info.task == MM_TASK_TTS && info.sample_rate == 24000 && std::string(info.backend) == "cpu-stub");
  CHECK(info.caps & MM_CAP_SEEDED_DETERMINISM);
  char buf[4096];
  size_t len = 0;
  CHECK(mm_models_json(e, buf, sizeof buf, &len) == MM_OK && std::strstr(buf, "\"stub-tts\""));
  CHECK(mm_models_json(e, buf, 4, &len) == MM_ERR_TOO_SMALL && len > 4);
  CHECK(mm_lanes_resolve(e, "indic-conformer", "android-arm64", nullptr, buf, sizeof buf, &len, &err) == MM_OK);
  CHECK(std::strstr(buf, "\"vcn-arm64\"") != nullptr);
  CHECK(mm_lanes_resolve(e, "nope", nullptr, nullptr, buf, sizeof buf, &len, &err) == MM_ERR_NO_BACKEND);
  mm_batch_policy bp{};
  bp.struct_size = sizeof(bp);
  CHECK(mm_batch_policy_get(e, tts, &bp) == MM_OK && bp.n_buckets == 1 && bp.buckets[0] == 1);
  bp.run_ahead = 3;
  CHECK(mm_batch_policy_set(e, tts, &bp, &err) == MM_ERR_UNSUPPORTED);  // lab-only field without MM_CFG_LAB
  CHECK(mm_set_step_observer(e, [](void*, const mm_step_info*) {}, nullptr) == MM_ERR_UNSUPPORTED);
  CHECK(mm_model_share_device(e, tts, 1) == MM_OK && mm_model_share_device(e, 0, 1) == MM_ERR_INVALID_HANDLE);
  CHECK(mm_model_unload(e, tts) == MM_OK);
  CHECK(mm_model_unload(e, tts) == MM_ERR_INVALID_HANDLE);
  mm_engine_destroy(e);
}

TEST(no_backend_from_lanes_file) {
  const std::string path = "mm_abi_stub_test_lanes.json";
  {
    std::ofstream f(path);
    f << R"({"schema":"multimodal.lanes.v1","entries":[
      {"model":"stub-tts","lane":"*","backend":"cpu-stub","tier":"X","status":"active"},
      {"model":"stub-asr","lane":"*","backend":"cpu-stub","tier":"X","status":"disabled","reason":"test"}]})";
  }
  mm_engine* e = make_engine(0, 0, path.c_str());
  CHECK(e != nullptr);
  CHECK(load(e, "stub-tts") != 0);
  mm_model_desc d{};
  d.struct_size = sizeof(d);
  d.name = "stub-asr";
  mm_model_id x = 0;
  mm_error err{};
  CHECK(mm_model_load(e, &d, &x, &err) == MM_ERR_NO_BACKEND);
  CHECK(std::strstr(err.message, path.c_str()) != nullptr);  // names the file to repair
  mm_engine_destroy(e);
}

TEST(tts_poll_and_determinism) {
  mm_engine* e = make_engine();
  const mm_model_id m = load(e, "stub-tts");
  const uint64_t a = submit_tts(e, m, "hello world", 7, MM_OUTPUT_STREAM);
  Result ra = wait_poll(e, a);
  CHECK(ra.status == MM_OK);
  CHECK(ra.seq_ok);
  CHECK(ra.bytes.size() == size_t(11) * 1200 * 2);
  CHECK(ra.audio_events == 3);  // 13,200 samples in 4,800-sample chunks
  CHECK(mm_release(e, a) == MM_OK);
  CHECK(mm_release(e, a) == MM_ERR_INVALID_HANDLE);
  const uint64_t b = submit_tts(e, m, "hello world", 7, MM_OUTPUT_COMPLETE);
  Result rb = wait_poll(e, b);
  CHECK(rb.audio_events == 1);
  CHECK(rb.bytes == ra.bytes);  // streamed == complete bytes for a seeded request
  const uint64_t c = submit_tts(e, m, "hello world", 8, MM_OUTPUT_COMPLETE);
  Result rc = wait_poll(e, c);
  CHECK(rc.bytes.size() == ra.bytes.size() && rc.bytes != ra.bytes);
  mm_stats st{};
  st.struct_size = sizeof(st);
  CHECK(mm_stats_get(e, &st) == MM_OK && st.requests_done == 3 && st.inflight_gauge == 0);
  char buf[8192];
  size_t len = 0;
  CHECK(mm_metrics_text(e, buf, sizeof buf, &len) == MM_OK && std::strstr(buf, "multimodal_requests_done_total 3"));
  CHECK(mm_stats_json(e, buf, sizeof buf, &len) == MM_OK && std::strstr(buf, "\"requests_done\":3"));
  mm_engine_destroy(e);
}

TEST(validation_errors) {
  mm_engine* e = make_engine();
  const mm_model_id m = load(e, "stub-tts");
  mm_tts_params p{};
  p.struct_size = sizeof(p);
  p.model = m;
  p.text = "x";
  p.text_len = 1;
  p.format = MM_FORMAT_MP3;
  uint64_t id = 0;
  mm_error err{};
  CHECK(mm_tts_submit(e, &p, &id, &err) == MM_ERR_INVALID_RESPONSE_FORMAT);
  CHECK(std::string(err.param) == "response_format" && err.http_status == 400);
  p.format = MM_FORMAT_PCM;
  p.text_len = 0;
  CHECK(mm_tts_submit(e, &p, &id, &err) == MM_ERR_INVALID_INPUT);
  p.text_len = 1;
  p.voice = 12345;
  CHECK(mm_tts_submit(e, &p, &id, &err) == MM_ERR_INVALID_VOICE);
  p.voice = 0;
  p.marking = MM_MARKING_NONE;
  CHECK(mm_tts_submit(e, &p, &id, &err) == MM_ERR_INVALID_REQUEST);  // lab-only
  p.marking = 0;
  p.model = 999;
  CHECK(mm_tts_submit(e, &p, &id, &err) == MM_ERR_MODEL_NOT_FOUND);
  mm_stats st{};
  st.struct_size = sizeof(st);
  CHECK(mm_stats_get(e, &st) == MM_OK && st.inflight_gauge == 0);  // refused requests leave nothing behind
  mm_engine_destroy(e);
}

TEST(old_caller_struct_size) {
  // A caller built against a header whose mm_tts_params ended at `output`: the rest reads as zero.
  mm_engine* e = make_engine();
  const mm_model_id m = load(e, "stub-tts");
  mm_tts_params p{};
  p.struct_size = uint32_t(offsetof(mm_tts_params, output) + sizeof(int32_t));
  p.model = m;
  p.text = "abc";
  p.text_len = 3;
  p.on_event = reinterpret_cast<mm_event_cb>(0x1);  // beyond struct_size: must be ignored
  uint64_t id = 0;
  mm_error err{};
  CHECK(mm_tts_submit(e, &p, &id, &err) == MM_OK);
  Result r = wait_poll(e, id);
  CHECK(r.status == MM_OK && r.bytes.size() == 3 * 1200 * 2);
  mm_engine_destroy(e);
}

TEST(callbacks_and_sink) {
  mm_engine* e = make_engine();
  const mm_model_id m = load(e, "stub-tts");
  struct Acc {
    std::mutex mu;
    std::string bytes;
    int done = 0;
    uint64_t next_seq = 0;
    bool seq_ok = true;
  } per_req, sink;
  auto cb = [](void* user, const mm_event* ev) -> int32_t {
    auto* a = static_cast<Acc*>(user);
    std::lock_guard<std::mutex> lk(a->mu);
    if (ev->seq != a->next_seq++) a->seq_ok = false;
    if (ev->kind == MM_EVENT_AUDIO) a->bytes.append(reinterpret_cast<const char*>(ev->data), ev->data_len);
    if (ev->kind == MM_EVENT_DONE) a->done++;
    return 0;
  };
  const uint64_t id = submit_tts(e, m, "callback", 3, MM_OUTPUT_STREAM, cb, &per_req);
  CHECK(id != 0);
  CHECK(mm_set_event_sink(e, cb, &sink) == MM_OK);
  const uint64_t id2 = submit_tts(e, m, "callback", 3, MM_OUTPUT_STREAM);
  CHECK(id2 != 0);
  for (int i = 0; i < 500; ++i) {
    {
      std::lock_guard<std::mutex> a(per_req.mu), b(sink.mu);
      if (per_req.done && sink.done) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  CHECK(per_req.done == 1 && sink.done == 1);
  CHECK(per_req.seq_ok && sink.seq_ok);
  CHECK(per_req.bytes == sink.bytes && per_req.bytes.size() == 8 * 1200 * 2);
  mm_event ev[4];
  int32_t n = 0;
  CHECK(mm_poll(e, ev, 4, 0, &n) == MM_OK && n == 0);  // nothing went to the poll queue
  mm_engine_destroy(e);
}

TEST(callback_return_cancels) {
  mm_engine* e = make_engine();
  const mm_model_id m = load(e, "stub-tts", "{\"chunk_delay_ms\": 5}");
  struct St {
    std::atomic<int> audio{0};
    std::atomic<int> status{-1};
  } st;
  auto cb = [](void* user, const mm_event* ev) -> int32_t {
    auto* s = static_cast<St*>(user);
    if (ev->kind == MM_EVENT_AUDIO) s->audio++;
    if (ev->kind == MM_EVENT_DONE) s->status = ev->status;
    return ev->kind == MM_EVENT_AUDIO ? 1 : 0;  // "client gone" after the first chunk
  };
  const std::string text(400, 'a');  // 20 s of audio, 100 chunks
  const uint64_t id = submit_tts(e, m, text, 1, MM_OUTPUT_STREAM, cb, &st);
  CHECK(id != 0);
  for (int i = 0; i < 500 && st.status.load() < 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  CHECK(st.status.load() == MM_ERR_CANCELLED);
  CHECK(st.audio.load() < 100);
  mm_engine_destroy(e);
}

TEST(cancel_and_release_rules) {
  mm_engine* e = make_engine();
  const mm_model_id m = load(e, "stub-tts", "{\"chunk_delay_ms\": 5}");
  const std::string text(600, 'b');
  const uint64_t id = submit_tts(e, m, text, 1, MM_OUTPUT_STREAM);
  CHECK(mm_release(e, id) == MM_ERR_NOT_READY);  // not finished yet
  CHECK(mm_cancel(e, id, MM_CANCEL_REQUEST) == MM_OK);
  CHECK(mm_cancel(e, id, MM_CANCEL_REQUEST) == MM_OK);  // idempotent
  CHECK(mm_cancel(e, id, 99) == MM_ERR_INVALID_ARGUMENT);
  Result r = wait_poll(e, id);
  CHECK(r.status == MM_ERR_CANCELLED);
  CHECK(r.bytes.size() < text.size() * 1200 * 2);
  CHECK(mm_release(e, id) == MM_OK);
  CHECK(mm_cancel(e, id, MM_CANCEL_REQUEST) == MM_ERR_INVALID_HANDLE);
  CHECK(mm_cancel(e, 0x7700000000000001ull, MM_CANCEL_REQUEST) == MM_ERR_INVALID_HANDLE);
  mm_stats st{};
  st.struct_size = sizeof(st);
  CHECK(mm_stats_get(e, &st) == MM_OK && st.requests_cancelled == 1 && st.inflight_gauge == 0);
  mm_engine_destroy(e);
}

TEST(sessions) {
  mm_engine* e = make_engine();
  const mm_model_id m = load(e, "stub-tts");
  mm_voice_id beta = 0;
  mm_error err{};
  CHECK(mm_voice_lookup(e, m, "beta", &beta, &err) == MM_OK && beta != 0);
  mm_voice_info vi{};
  vi.struct_size = sizeof(vi);
  CHECK(mm_voice_info_get(e, beta, &vi) == MM_OK && std::string(vi.name) == "beta");
  mm_voice_id bad = 0;
  CHECK(mm_voice_lookup(e, m, "gamma", &bad, &err) == MM_ERR_INVALID_VOICE);
  mm_tts_session_params p{};
  p.struct_size = sizeof(p);
  p.model = m;
  p.voice = beta;
  p.format = MM_FORMAT_PCM;
  mm_session_id s = 0;
  CHECK(mm_tts_session_open(e, &p, &s, &err) == MM_OK);
  CHECK(mm_tts_session_append(e, s, "one ", 4, &err) == MM_OK);
  CHECK(mm_tts_session_commit(e, s, &err) == MM_OK);
  CHECK(mm_tts_session_append(e, s, "two", 3, &err) == MM_OK);
  CHECK(mm_tts_session_done(e, s, &err) == MM_OK);
  // The stub can finish and retire the session before this append reaches it.
  const int32_t after_close = mm_tts_session_append(e, s, "x", 1, &err);
  CHECK(after_close == MM_ERR_INPUT_ALREADY_CLOSED || after_close == MM_ERR_INVALID_HANDLE);
  CHECK(mm_tts_session_commit(e, 12345, &err) == MM_ERR_INVALID_HANDLE);
  Result r = wait_poll(e, s);
  CHECK(r.status == MM_OK && r.phrase_done == 2 && r.bytes.size() == 7 * 1200 * 2 && r.seq_ok);
  CHECK(mm_tts_session_append(e, s, "x", 1, &err) == MM_ERR_INVALID_HANDLE);
  mm_engine_destroy(e);
}

TEST(asr_offline_and_stream) {
  mm_engine* e = make_engine();
  const mm_model_id m = load(e, "stub-asr");
  const mm_model_id t = load(e, "stub-tts");
  std::vector<int16_t> pcm(16000 * 2, 0);
  mm_asr_params p{};
  p.struct_size = sizeof(p);
  p.model = m;
  p.audio = pcm.data();
  p.audio_len = pcm.size() * 2;
  p.input = MM_AUDIO_IN_PCM_S16;
  p.sample_rate = 16000;
  uint64_t id = 0;
  mm_error err{};
  CHECK(mm_asr_submit(e, &p, &id, &err) == MM_OK);
  Result r = wait_poll(e, id);
  CHECK(r.status == MM_OK && r.transcript == "stub transcript: 32000 samples at 16000 Hz");
  p.model = t;
  CHECK(mm_asr_submit(e, &p, &id, &err) == MM_ERR_INVALID_REQUEST);  // TTS model
  p.model = m;
  p.sample_rate = 0;
  CHECK(mm_asr_submit(e, &p, &id, &err) == MM_ERR_INVALID_REQUEST);
  p.sample_rate = 16000;
  p.audio = nullptr;
  uint64_t s = 0;
  CHECK(mm_asr_stream_open(e, &p, &s, &err) == MM_OK);
  CHECK(mm_asr_stream_feed(e, s, pcm.data(), 16000 * 2, &err) == MM_OK);
  CHECK(mm_asr_stream_feed(e, s, pcm.data(), 8000 * 2, &err) == MM_OK);
  CHECK(mm_asr_stream_finalize(e, s, &err) == MM_OK);
  CHECK(mm_asr_stream_feed(e, s, pcm.data(), 2, &err) != MM_OK);
  Result rs = wait_poll(e, s);
  CHECK(rs.status == MM_OK && rs.transcript == "stub transcript: 24000 samples at 16000 Hz");
  mm_engine_destroy(e);
}

TEST(admission_overloaded) {
  mm_engine* e = make_engine(0, 2);
  const mm_model_id m = load(e, "stub-tts", "{\"chunk_delay_ms\": 5}");
  const std::string text(400, 'c');
  int32_t rc = 0;
  const uint64_t a = submit_tts(e, m, text, 1, MM_OUTPUT_STREAM, nullptr, nullptr, &rc);
  const uint64_t b = submit_tts(e, m, text, 1, MM_OUTPUT_STREAM, nullptr, nullptr, &rc);
  CHECK(a && b);
  const uint64_t c = submit_tts(e, m, text, 1, MM_OUTPUT_STREAM, nullptr, nullptr, &rc);
  CHECK(c == 0 && rc == MM_ERR_OVERLOADED);
  CHECK(mm_error_lookup(rc)->http_status == 429);
  mm_cancel(e, a, MM_CANCEL_REQUEST);
  mm_cancel(e, b, MM_CANCEL_REQUEST);
  int terminals = 0;
  for (int spins = 0; terminals < 2 && spins < 1000; ++spins) {  // both ids: one poll loop (events of the other
    mm_event ev[8];                                                // id must not be dropped)
    int32_t n = 0;
    mm_poll(e, ev, 8, 10, &n);
    for (int32_t i = 0; i < n; ++i) terminals += ev[i].kind == MM_EVENT_DONE;
    mm_events_release(e, ev, n);
  }
  CHECK(terminals == 2);
  CHECK(mm_release(e, a) == MM_OK);
  CHECK(mm_release(e, b) == MM_OK);
  const uint64_t d = submit_tts(e, m, "ok", 1, MM_OUTPUT_STREAM, nullptr, nullptr, &rc);
  CHECK(d != 0);
  wait_poll(e, d);
  mm_stats st{};
  st.struct_size = sizeof(st);
  CHECK(mm_stats_get(e, &st) == MM_OK && st.requests_rejected == 1);
  mm_engine_destroy(e);
}

TEST(storm_64_threads) {
  // Production gate: 64-thread submit/cancel; run this binary under the sanitizer presets.
  mm_engine* e = make_engine();
  const mm_model_id m = load(e, "stub-tts");
  std::atomic<int> submitted{0}, terminal{0};
  auto cb = [](void* user, const mm_event* ev) -> int32_t {
    if (ev->kind == MM_EVENT_DONE) static_cast<std::atomic<int>*>(user)->fetch_add(1);
    return 0;
  };
  std::vector<std::thread> threads;
  for (int t = 0; t < 64; ++t) {
    threads.emplace_back([&, t] {
      for (int k = 0; k < 8; ++k) {
        const std::string text(size_t(1 + (t + k) % 40), 'x');
        int32_t rc = 0;
        const uint64_t id = submit_tts(e, m, text, uint64_t(t * 100 + k), MM_OUTPUT_STREAM, cb, &terminal, &rc);
        if (!id) continue;
        submitted++;
        if ((t + k) % 3 == 0) mm_cancel(e, id, MM_CANCEL_REQUEST);
      }
    });
  }
  for (auto& th : threads) th.join();
  for (int i = 0; i < 2000 && terminal.load() < submitted.load(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  CHECK(submitted.load() == 64 * 8);
  CHECK(terminal.load() == submitted.load());
  mm_stats st{};
  st.struct_size = sizeof(st);
  CHECK(mm_stats_get(e, &st) == MM_OK && st.inflight_gauge == 0);
  CHECK(st.requests_done + st.requests_cancelled == uint64_t(submitted.load()));
  mm_engine_destroy(e);
}

TEST(destroy_with_work_in_flight) {
  mm_engine* e = make_engine();
  const mm_model_id m = load(e, "stub-tts", "{\"chunk_delay_ms\": 5}");
  for (int i = 0; i < 8; ++i) submit_tts(e, m, std::string(300, 'z'), uint64_t(i), MM_OUTPUT_STREAM);
  mm_engine_destroy(e);  // must cancel, deliver and free without hanging or leaking (ASan preset)
  CHECK(true);
}

TEST_MAIN
