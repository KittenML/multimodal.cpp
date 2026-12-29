// The parts the Moonshine plugin gives the model, with a stand-in for the model that writes one word for each: a live
// stream that ends in the pause of its last part writes nothing more and no part is longer than 30 seconds. With the
// lanes option, recordings that arrive together are shared among the workers and each written once, busy workers use
// all the threads between them, and a worker that cannot start does not hold the others up.
#include "../models/moonshine_asr/model.h"

#include "vc/registry.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

MM_DECLARE_PLUGINS(moonshine_asr);

namespace {

std::mutex encoded_mutex;
std::vector<int64_t> encoded;  // the samples of each part
std::set<const void*> encoders;  // the models that took one
std::set<int> thread_counts;     // the numbers of threads a model was given
size_t most_slots = 0;           // the most recordings decoded in one step
std::atomic<int> steps_a_part{1};
std::atomic<bool> no_more_models{false};
int failures = 0;

void expect(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "%s\n", what);
  ++failures;
}

struct Sink : vc::EventSink {
  std::mutex mutex;
  std::condition_variable more;
  int transcripts = 0, done = 0;
  void publish(uint64_t, vc::EventRecord&& event) override {
    std::lock_guard lock(mutex);
    if (event.kind == MM_EVENT_TRANSCRIPT && event.is_final) ++transcripts;
    if (event.kind == MM_EVENT_DONE) ++done;
    more.notify_all();
  }
  bool wait(const int& count, int wanted) {
    std::unique_lock lock(mutex);
    return more.wait_for(lock, std::chrono::seconds(20), [&] { return count >= wanted; });
  }
};

// A 440 Hz tone of the given loudness.
std::vector<float> tone(double seconds, float level) {
  std::vector<float> pcm(static_cast<size_t>(seconds * 16000));
  for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = level * std::sin(0.1727876f * static_cast<float>(i));
  return pcm;
}

mm_asr_params params() {
  mm_asr_params p{};
  p.struct_size = sizeof(p);
  p.input = MM_AUDIO_IN_PCM_F32;
  p.sample_rate = 16000;
  p.task = MM_ASR_TRANSCRIBE;
  return p;
}

// Speaks, pauses until that part is written, then sends `rest` and ends the stream. Returns the parts written.
int after_a_pause(vc::ModelInstance& model, Sink& sink, uint64_t id, const std::vector<float>& rest) {
  const int transcripts = sink.transcripts, done = sink.done;
  const mm_asr_params p = params();
  expect(model.asr_stream_open({id, 0}, p).ok(), "open");
  const auto feed = [&](const std::vector<float>& pcm) {
    expect(model.asr_stream_feed(id, pcm.data(), pcm.size() * sizeof(float)).ok(), "feed");
  };
  auto spoken = tone(2, 0.1f);
  const auto pause = tone(0.7, 0.0005f);
  spoken.insert(spoken.end(), pause.begin(), pause.end());
  feed(spoken);
  expect(sink.wait(sink.transcripts, transcripts + 1), "the pause did not end a part");
  feed(rest);
  expect(model.asr_stream_finalize(id).ok(), "finalize");
  expect(sink.wait(sink.done, done + 1), "the stream did not end");
  return sink.transcripts - transcripts;
}

}  // namespace

// The registry, without the other plugins of the library.
namespace vc {
ModelRegistry::ModelRegistry() = default;
ModelRegistry& ModelRegistry::instance() {
  static ModelRegistry registry;
  return registry;
}
void ModelRegistry::add(ModelPlugin* plugin) { plugins_.push_back(plugin); }
}  // namespace vc

// The stand-in model.
namespace mm_moonshine {
struct Model::Impl {
  std::vector<int> written = std::vector<int>(64);
};
Model::Model(const std::filesystem::path&, int, int, ggml_backend_t backend) : p_(std::make_unique<Impl>()) {
  ggml_backend_free(backend);
}
Model::Model(const Model&, ggml_backend_t backend) : p_(std::make_unique<Impl>()) {
  ggml_backend_free(backend);
  if (no_more_models) throw std::runtime_error("out of memory");
}
Model::~Model() = default;
void Model::set_threads(int threads) {
  std::lock_guard lock(encoded_mutex);
  thread_counts.insert(threads);
}
int Model::max_positions() const { return 4096; }
int Model::eos() const { return 0; }
std::string Model::piece(int) const { return " word"; }
void Model::encode(std::span<const Audio> audio) {
  std::lock_guard lock(encoded_mutex);
  encoders.insert(this);
  for (const Audio& one : audio) {
    encoded.push_back(one.count);
    p_->written[one.slot] = 0;
  }
}
void Model::step(std::span<const int> slots, int32_t* tokens) {
  std::this_thread::sleep_for(std::chrono::milliseconds(5));  // long enough for more recordings to arrive
  for (size_t i = 0; i < slots.size(); ++i) tokens[i] = ++p_->written[slots[i]] > steps_a_part ? eos() : 1;
  std::lock_guard lock(encoded_mutex);
  most_slots = std::max(most_slots, slots.size());
}
void Model::release(int) {}
}  // namespace mm_moonshine

int main() {
  mm_register_plugins_moonshine_asr(vc::ModelRegistry::instance());
  Sink sink;
  mm_model_desc desc{};
  desc.struct_size = sizeof(desc);
  desc.pack = "stand-in";
  vc::LoadContext context;
  context.desc = &desc;
  context.options_json = "{}";
  context.sink = &sink;
  std::unique_ptr<vc::ModelInstance> model;
  const vc::Status loaded = vc::ModelRegistry::instance().plugins().front()->load(context, &model);
  if (!loaded.ok()) {
    std::fprintf(stderr, "load: %s\n", loaded.message.c_str());
    return 1;
  }

  expect(after_a_pause(*model, sink, 1, tone(0.2, 0.0005f)) == 1, "the end of the pause was written as a part");
  expect(after_a_pause(*model, sink, 2, tone(0.05, 0.0005f)) == 1, "a shorter end of the pause was written");
  auto word = tone(0.3, 0.03f);  // 10 dB softer than the speech before the pause
  const auto silence = tone(1.5, 0.0005f);
  word.insert(word.begin(), silence.begin(), silence.begin() + 8000);
  expect(after_a_pause(*model, sink, 3, word) == 2, "a soft word after the pause was lost");

  // A stream that is soft throughout has no earlier part to be a pause of: it is written.
  const int transcripts = sink.transcripts, done = sink.done;
  const auto soft = tone(0.5, 0.0005f);
  expect(model->asr_stream_open({4, 0}, params()).ok(), "open");
  expect(model->asr_stream_feed(4, soft.data(), soft.size() * sizeof(float)).ok(), "feed");
  expect(model->asr_stream_finalize(4).ok(), "finalize");
  expect(sink.wait(sink.done, done + 1) && sink.transcripts == transcripts + 1, "a soft recording was not written");

  // Past about 40 seconds of one part the model stops writing: the server and the plugin cut at 30.
  mm_model_info info{};
  model->info(&info);
  expect(info.max_audio_s == 30, "the model says it takes more than 30 seconds at once");
  const auto speech = tone(100, 0.1f);
  mm_asr_params whole = params();
  whole.audio = speech.data();
  whole.audio_len = speech.size() * sizeof(float);
  const int uploaded = sink.done;
  expect(model->asr_submit({5, 0}, whole).ok(), "submit");
  expect(sink.wait(sink.done, uploaded + 1), "the upload did not end");
  const auto longest = [] {
    const std::lock_guard lock(encoded_mutex);
    return *std::max_element(encoded.begin(), encoded.end());
  };
  expect(longest() <= 30 * 16000, "a part longer than 30 seconds");

  // The server gives a live stream over whole, however long: each sample goes to the model once, 30 s at most at a time.
  {
    const std::lock_guard lock(encoded_mutex);
    encoded.clear();
  }
  const int live = sink.done;
  expect(model->asr_stream_open({6, 0}, params()).ok(), "open");
  expect(model->asr_stream_feed(6, speech.data(), speech.size() * sizeof(float)).ok(), "feed");
  expect(model->asr_stream_finalize(6).ok(), "finalize");
  expect(sink.wait(sink.done, live + 1), "the long stream did not end");
  expect(longest() <= 30 * 16000, "a live part longer than 30 seconds");
  {
    const std::lock_guard lock(encoded_mutex);
    expect(std::accumulate(encoded.begin(), encoded.end(), int64_t{0}) == 100 * 16000, "live audio lost or repeated");
  }
  {
    const std::lock_guard lock(encoded_mutex);
    encoders.clear();
  }

  model.reset();
  context.options_json = R"({"threads":4,"lanes":4})";
  expect(vc::ModelRegistry::instance().plugins().front()->load(context, &model).ok(), "load with 4 workers");
  const int parts = sink.transcripts, ended = sink.done;
  const auto second = tone(1, 0.1f);
  whole.audio = second.data();
  whole.audio_len = second.size() * sizeof(float);
  for (uint64_t id = 100; id < 132; ++id) expect(model->asr_submit({id, 0}, whole).ok(), "submit");
  expect(sink.wait(sink.done, ended + 32) && sink.transcripts == parts + 32, "32 recordings, not each written once");
  {
    const std::lock_guard lock(encoded_mutex);
    expect(encoders.size() > 1, "recordings that arrived together stayed on one worker");
  }

  // Three busy workers of three share 8 threads as 3, 3 and 2.
  model.reset();
  context.options_json = R"({"threads":8,"lanes":3})";
  expect(vc::ModelRegistry::instance().plugins().front()->load(context, &model).ok(), "load with 3 workers");
  steps_a_part = 100;  // half a second a part, so that the three overlap
  const auto twenty = tone(20, 0.1f);  // long enough that the plugin lets it take 100 tokens
  whole.audio = twenty.data();
  whole.audio_len = twenty.size() * sizeof(float);
  const int shared = sink.done;
  for (uint64_t id = 200; id < 203; ++id) expect(model->asr_submit({id, 0}, whole).ok(), "submit");
  expect(sink.wait(sink.done, shared + 3), "the three did not end");
  {
    const std::lock_guard lock(encoded_mutex);
    expect(thread_counts.count(3) == 1, "busy workers left threads idle");
  }

  // Workers that cannot start leave the recordings to the first, which takes a new one while it decodes another.
  model.reset();
  context.options_json = R"({"threads":4,"lanes":4})";
  expect(vc::ModelRegistry::instance().plugins().front()->load(context, &model).ok(), "load with 4 workers");
  no_more_models = true;
  size_t before;
  {
    const std::lock_guard lock(encoded_mutex);
    before = encoded.size();
    most_slots = 0;
  }
  const int alone = sink.done;
  expect(model->asr_submit({300, 0}, whole).ok(), "submit");
  for (int i = 0; i < 4000; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const std::lock_guard lock(encoded_mutex);
    if (encoded.size() > before) break;
  }
  expect(model->asr_submit({301, 0}, whole).ok(), "submit");
  expect(sink.wait(sink.done, alone + 2), "the two did not end");
  {
    const std::lock_guard lock(encoded_mutex);
    expect(most_slots == 2, "a worker that could not start held up the recording it was started for");
  }

  model.reset();
  return failures ? 1 : 0;
}
