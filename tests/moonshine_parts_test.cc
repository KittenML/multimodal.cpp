// The parts the Moonshine plugin gives the model, with a stand-in for the model that writes one word for each: a live
// stream that ends in the pause of its last part writes nothing more, and no part is longer than 30 seconds.
#include "../models/moonshine_asr/model.h"

#include "vc/registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <vector>

MM_DECLARE_PLUGINS(moonshine_asr);

namespace {

std::mutex encoded_mutex;
std::vector<int64_t> encoded;  // the samples of each part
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
Model::~Model() = default;
int Model::max_positions() const { return 4096; }
int Model::eos() const { return 0; }
std::string Model::piece(int) const { return " word"; }
void Model::encode(std::span<const Audio> audio) {
  std::lock_guard lock(encoded_mutex);
  for (const Audio& one : audio) {
    encoded.push_back(one.count);
    p_->written[one.slot] = 0;
  }
}
void Model::step(std::span<const int> slots, int32_t* tokens) {
  for (size_t i = 0; i < slots.size(); ++i) tokens[i] = p_->written[slots[i]]++ ? eos() : 1;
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
  const std::lock_guard lock(encoded_mutex);
  expect(*std::max_element(encoded.begin(), encoded.end()) <= 30 * 16000, "a part longer than 30 seconds");

  model.reset();
  return failures ? 1 : 0;
}
