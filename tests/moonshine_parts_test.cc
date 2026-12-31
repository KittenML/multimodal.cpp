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
#include <functional>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

MM_DECLARE_PLUGINS(moonshine_asr);

namespace {

std::mutex encoded_mutex;
std::vector<int64_t> encoded;  // the samples of each part
std::set<const void*> encoders;  // the models that took one
std::set<int> thread_counts;     // the numbers of threads a model was given
size_t most_slots = 0;           // the most recordings decoded in one step
std::atomic<int> steps_a_part{1};
std::function<void()> on_encode;
std::atomic<int> empty_from{0};  // simulate a decoder that gives no text for parts this long
std::atomic<bool> no_more_models{false};
std::mutex states_mutex;  // a leaf lock: release() and trim() run under the plugin's lock
int64_t held_states = 0, most_states = 0;  // the encoder states that all the models hold in their slots
int trims = 0, trims_holding = 0;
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
  std::vector<int64_t> times;
  void publish(uint64_t id, vc::EventRecord&& event) override {
    std::lock_guard lock(mutex);
    if (event.kind == MM_EVENT_TRANSCRIPT && event.is_final) {
      ++transcripts;
      if (id == 55) times.insert(times.end(), {event.t0_ms, event.t1_ms});
    }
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
int after_a_pause(vc::ModelInstance& model, Sink& sink, uint64_t id, const std::vector<float>& rest, int pauses = 1) {
  const int transcripts = sink.transcripts, done = sink.done;
  const mm_asr_params p = params();
  expect(model.asr_stream_open({id, 0}, p).ok(), "open");
  const auto feed = [&](const std::vector<float>& pcm) {
    expect(model.asr_stream_feed(id, pcm.data(), pcm.size() * sizeof(float)).ok(), "feed");
  };
  auto spoken = tone(2, 0.1f);
  const auto pause = tone(0.7, 0.0005f);
  spoken.insert(spoken.end(), pause.begin(), pause.end());
  feed(spoken);  // the two-slot sink queues the second pause when it hears the first
  expect(sink.wait(sink.transcripts, transcripts + pauses), "the pause did not end a part");
  feed(rest);
  expect(model.asr_stream_finalize(id).ok(), "finalize");
  expect(sink.wait(sink.done, done + pauses), "the streams did not end");
  return sink.transcripts - transcripts;
}

// An empty piece ends a decode, including the check across the cut.
enum class Check { normal, bypass, bad_token, bad_encode };
struct BoundarySink : Sink {
  Check check = Check::normal;
  std::vector<std::string> pieces, finals;
  std::vector<int64_t> times;
  std::string deltas;
  size_t next = 0, ends = 0;
  bool in_order = true, early = false, ok = true;
  vc::ModelInstance* pair = nullptr;
  int peer_slot = -1, peer_token = 0;
  std::string peer_text;
  bool before = false, after = false, peer_final = false, active_at_failure = false;

  int step() {
    if (encoded.size() != ends + 1 || next >= pieces.size()) {
      in_order = false;
      return 0;
    }
    if (!pieces[next++].empty()) return static_cast<int>(next);
    ++ends;
    return ends == 3 && check == Check::bad_token ? -1 : 0;
  }

  void publish(uint64_t id, vc::EventRecord&& event) override {
    if (event.kind == MM_EVENT_DONE && event.status != MM_OK) ok = false;
    if (event.kind == MM_EVENT_TRANSCRIPT) {
      if (id == 8) {
        if (event.is_final) {
          peer_final = event.text == "Mixed opinions" && event.t0_ms == 0 && event.t1_ms == 2000;
        } else {
          peer_text += event.text;
          if (ends < 3) before = true;
          else after = true;
        }
        return;  // only the first stream drives after_a_pause
      }
      if (id == 7 && !finals.empty() && ends < 2 * finals.size() + 1) early = true;
      if (event.is_final) {
        finals.push_back(event.text);
        times.insert(times.end(), {event.t0_ms, event.t1_ms});
        if (pair && finals.size() == 1) {
          // Queue both parts from this callback, before the sole worker can take either.
          auto pcm = tone(2, 0.1f);
          pcm.resize(43200);  // another 700 ms pause
          if (!pair->asr_stream_feed(7, pcm.data(), pcm.size() * sizeof(float)).ok() ||
              !pair->asr_stream_finalize(8).ok()) ok = false;
        }
      } else {
        deltas += event.text;
      }
    }
    Sink::publish(id, std::move(event));
  }
};
BoundarySink* boundary = nullptr;  // set only for the lifetime of the isolated stand-in

void check_boundary(vc::LoadContext context, std::vector<std::string> pieces,
                    const std::string& first, const std::string& second, Check check = Check::normal) {
  BoundarySink sink;
  sink.check = check;
  sink.pieces = std::move(pieces);
  const bool fallback = check == Check::bad_token || check == Check::bad_encode;
  if (fallback) {
    if (check == Check::bad_token) sink.pieces.insert(sink.pieces.end(), {" she could to soothe her", ""});
    sink.pieces.insert(sink.pieces.end(), {" Feelings", " were mixed", "", " her feelings were mixed", ""});
    sink.peer_token = static_cast<int>(sink.pieces.size());
    sink.pieces.insert(sink.pieces.end(), {" Mixed", " o", "p", "in", "i", "ons"});
  }
  context.sink = &sink;
  context.options_json = R"({"lanes":1})";
  encoded.clear();
  boundary = &sink;
  std::unique_ptr<vc::ModelInstance> model;
  const auto loaded = vc::ModelRegistry::instance().plugins().front()->load(context, &model);
  expect(loaded.ok(), "load boundary stand-in");
  if (loaded.ok()) {
    if (fallback) {
      sink.pair = model.get();
      const auto other = tone(2, 0.1f);
      expect(model->asr_stream_open({8, 0}, params()).ok(), "open unrelated stream");
      expect(model->asr_stream_feed(8, other.data(), other.size() * sizeof(float)).ok(), "feed unrelated stream");
    }
    after_a_pause(*model, sink, 7, tone(3, 0.1f), fallback ? 2 : 1);
  }
  model.reset();
  boundary = nullptr;
  expect(sink.in_order && sink.ends == encoded.size(), "a decode was replaced before EOS");
  expect(sink.ok, "optional verification failed a request");
  if (check != Check::bypass) {
    expect(encoded.size() == (fallback ? 5u : 3u) && encoded[2] == 4 * 16000 &&
           (!fallback || encoded[4] == 4 * 16000), "expected two seconds on either side of the cut");
    expect(!sink.early, "text escaped before the boundary check finished");
  } else {
    expect(sink.ends == 2, "an unambiguous part triggered the boundary check");
  }
  std::vector<std::string> expected{first, second};
  std::vector<int64_t> times{0, 2340, 2340, fallback ? 5040 : 5700};
  if (fallback) {
    expect(sink.active_at_failure && sink.before && sink.after && sink.peer_final && sink.peer_text == "Mixed opinions",
           "another slot did not keep decoding across verification failure");
    expected.push_back(" were mixed");
    times.insert(times.end(), {5040, 8400});
  }
  expect(sink.finals == expected, "wrong words at the cut");
  expect(sink.deltas == std::accumulate(expected.begin(), expected.end(), std::string{}), "partial text differs");
  expect(sink.times == times, "boundary check changed segment times");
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
  std::vector<int64_t> states = std::vector<int64_t>(64);  // held by each slot
  void hold(int slot, int64_t n) {
    const std::lock_guard lock(states_mutex);
    held_states += n - states[slot];
    states[slot] = n;
    most_states = std::max(most_states, held_states);
  }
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
std::string Model::piece(int token) const { return boundary ? boundary->pieces[token - 1] : " word"; }
void Model::encode(std::span<const Audio> audio) {
  std::lock_guard lock(encoded_mutex);
  if (on_encode) std::exchange(on_encode, {})();
  encoders.insert(this);
  for (const Audio& one : audio) {
    if (boundary && boundary->pair && one.count == 2 * 16000) {
      boundary->peer_slot = one.slot;
      continue;
    }
    encoded.push_back(one.count);
    p_->hold(one.slot, one.count / kSamplesPerState + 1);
    p_->written[one.slot] = empty_from && one.count >= empty_from ? steps_a_part.load() : 0;
  }
  if (boundary && boundary->check == Check::bad_encode && encoded.size() == 3) {
    boundary->active_at_failure = boundary->peer_slot >= 0 && boundary->peer_slot != audio.front().slot;
    ++boundary->ends;
    throw std::runtime_error("verification encode failed");
  }
}
void Model::step(std::span<const int> slots, int32_t* tokens) {
  if (boundary) {
    for (size_t i = 0; i < slots.size(); ++i) {
      if (slots[i] == boundary->peer_slot) {
        int& token = boundary->peer_token;
        tokens[i] = token < static_cast<int>(boundary->pieces.size()) ? ++token : eos();
      } else {
        tokens[i] = boundary->step();
        if (tokens[i] < 0) boundary->active_at_failure =
            std::find(slots.begin(), slots.end(), boundary->peer_slot) != slots.end();
      }
    }
    return;
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(5));  // long enough for more recordings to arrive
  for (size_t i = 0; i < slots.size(); ++i) tokens[i] = ++p_->written[slots[i]] > steps_a_part ? eos() : 1;
  std::lock_guard lock(encoded_mutex);
  most_slots = std::max(most_slots, slots.size());
}
void Model::trim() {
  const std::lock_guard lock(states_mutex);
  ++trims;
  if (std::any_of(p_->states.begin(), p_->states.end(), [](int64_t n) { return n != 0; })) ++trims_holding;
}
void Model::drop_encoder() {}
void Model::release(int slot) {
  p_->hold(slot, 0);
  if (boundary && slot == boundary->peer_slot) boundary->peer_slot = -1;
}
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
  check_boundary(context, {" myself to the", "", " The", " cause, and", "", " myself to the cause,", ""},
                 "myself to the", " cause, and");
  check_boundary(context, {" despatch it to", "", " to", " the oven", "", " dispatch it to the oven.", ""},
                 "despatch it to", " the oven");
  check_boundary(context, {" expect me to.", "", " To", " get acquainted", ""},
                 "expect me to.", " To get acquainted", Check::bypass);
  check_boundary(context, {" now somewhere and", "", " And", " then someone", "", " somewhere.' And then", ""},
                 "now somewhere and", " then someone");
  check_boundary(context, {" now somewhere and", "", " And", " then someone", "", " somewhere.' And and then", ""},
                 "now somewhere and", " And then someone");
  check_boundary(context, {" height of about", "", " About", " 9,500 feet", ""},
                 "height of about", " About 9,500 feet", Check::bypass);
  check_boundary(context, {" in that", "", " that", " place", "", " in that case", ""},
                 "in that", " that place");
  check_boundary(context, {" the ship entered the", "", " The", " bay", "", " the ship entered the bay", ""},
                 "the ship entered the", " bay");
  check_boundary(context, {" entered the", "", " The", " bay", "", " entered the port and entered the bay", ""},
                 "entered the", " The bay");
  for (const bool repeated : {false, true}) {
    check_boundary(context, {" all she could", " to", "", " To", " soothe", " her feelings", "",
                             repeated ? " she could to to soothe her" : " she could to soothe her", ""},
                   "all she could to", repeated ? " To soothe her feelings" : " soothe her feelings");
  }
  check_boundary(context, {" but it", "", " It", "'s", " been helpful", ""},
                 "but it", " It's been helpful", Check::bypass);
  for (const auto failure : {Check::bad_token, Check::bad_encode})
    check_boundary(context, {" all she could to", "", " To", " soothe her feelings", ""},
                   "all she could to", " To soothe her feelings", failure);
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

  // When a part gives no words, a pause can separate it into two shorter recordings.
  auto pair = tone(8, 0.1f);
  pair.resize(pair.size() + 4);  // a partial input frame
  std::fill(pair.begin() + 3 * 16000, pair.begin() + 4 * 16000, 0.f);
  const auto empty_part = [&](uint64_t id, int threshold, const char* control, int written, size_t attempts) {
    empty_from = threshold;
    {
      const std::lock_guard lock(encoded_mutex);
      encoded.clear();
    }
    auto request = params();
    request.audio = pair.data();
    request.audio_len = pair.size() * sizeof(float);
    request.control_json = control;
    const int before = sink.transcripts, ended = sink.done;
    expect(model->asr_submit({id, 0}, request).ok(), "submit an empty part");
    expect(sink.wait(sink.done, ended + 1), "empty part did not end");
    expect(sink.transcripts == before + written, "wrong number of transcripts after an empty part");
    const std::lock_guard lock(encoded_mutex);
    expect(encoded.size() == attempts, "wrong number of attempts on an empty part");
    if (encoded.size() > 1) {
      expect(std::accumulate(encoded.begin() + 1, encoded.end(), int64_t{0}) == encoded[0], "lost or repeated audio");
    }
    if (encoded.size() == 3) {
      expect(encoded[1] >= 3 * 16000 && encoded[1] <= 4 * 16000, "missed the pause");
      expect(encoded[1] % mm_moonshine::kFrame == 0, "the retry split an input frame");
    }
  };
  empty_part(50, 6 * 16000, nullptr, 2, 3);
  empty_part(51, 1, nullptr, 0, 3);  // neither half gives any words
  empty_part(52, 1, R"({"max_tokens":1})", 0, 1);
  pair = tone(8, 0.1f);
  empty_part(53, 1, nullptr, 0, 1);  // no pause
  pair = tone(8, 0.f);
  empty_part(54, 1, nullptr, 0, 1);
  pair = tone(24, 0.1f);
  for (int sec : {5, 17}) std::fill_n(pair.begin() + sec * 16000, 16000, 0.001f);
  std::fill_n(pair.begin() + 12 * 16000, 16000, 0.f);
  empty_part(56, 10 * 16000, nullptr, 4, 5);
  empty_part(57, 1, nullptr, 0, 5);  // no further splits

  // More audio arrives while the first part is being encoded. The louder second half must not make
  // the following soft word count as the end of a pause. Times must still cover the original 7.64 s.
  pair = tone(8, 0.12f);
  std::transform(pair.begin(), pair.begin() + 3 * 16000, pair.begin(), [](float x) { return x / 3; });
  std::fill_n(pair.begin() + 3 * 16000, 3840, 0.f);  // too short to end the part, long enough for the retry
  std::fill(pair.end() - 11200, pair.end(), 0.f);
  empty_from = 6 * 16000;
  const int pending = sink.done;
  expect(model->asr_stream_open({55, 0}, params()).ok(), "open for retry");
  on_encode = [&] {
    const auto tail = tone(1, 0.013f);
    expect(model->asr_stream_feed(55, tail.data(), tail.size() * sizeof(float)).ok(), "feed during encode");
    expect(model->asr_stream_finalize(55).ok(), "finalize during encode");
  };
  expect(model->asr_stream_feed(55, pair.data(), pair.size() * sizeof(float)).ok(), "feed for retry");
  expect(sink.wait(sink.done, pending + 1), "retry stream did not end");
  expect(sink.times == std::vector<int64_t>({0, 3110, 3110, 7640, 7640, 9000}), "lost the soft word or its time");
  empty_from = 0;

  // A live part ends in a pause and not inside a word, and no sample is left out or given twice.
  const auto cuts = [&](uint64_t id, const std::vector<std::pair<double, float>>& sounds) {
    const int ended = sink.done;
    {
      const std::lock_guard lock(encoded_mutex);
      encoded.clear();
    }
    expect(model->asr_stream_open({id, 0}, params()).ok(), "open");
    size_t samples = 0;
    std::vector<float> pcm;
    for (const auto& [seconds, level] : sounds) {
      const auto sound = tone(seconds, level);
      pcm.insert(pcm.end(), sound.begin(), sound.end());
    }
    for (; samples < pcm.size(); samples += 1600) {  // 0.1 s at a time, as a microphone does
      const size_t n = std::min<size_t>(1600, pcm.size() - samples);
      expect(model->asr_stream_feed(id, pcm.data() + samples, n * sizeof(float)).ok(), "feed");
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    expect(model->asr_stream_finalize(id).ok(), "finalize");
    expect(sink.wait(sink.done, ended + 1), "the stream did not end");
    std::vector<double> at;
    const std::lock_guard lock(encoded_mutex);
    double total = 0;
    for (const int64_t part : encoded) at.push_back(total += double(part) / 16000);
    expect(std::abs(total - double(pcm.size()) / 16000) < 1e-6, "live audio lost or repeated");
    return at;
  };
  const auto inside = [](const std::vector<double>& at, double begin, double end) {
    return std::any_of(at.begin(), at.end(), [&](double t) { return t >= begin && t <= end; });
  };
  const float quiet = 0.0005f;
  // The next word has begun in the last 40 ms of the 0.6 s that sounded like a pause.
  const auto next = cuts(60, {{3, 0.1f}, {0.5, quiet}, {0.3, 0.02f}, {2, 0.1f}});
  expect(inside(next, 3, 3.5) && !inside(next, 3.51, 5.79), "a cut inside the word after a pause");
  // A soft word between two louder ones is not a pause.
  const auto softly = cuts(61, {{4, 0.1f}, {0.2, 0.013f}, {4, 0.1f}});
  expect(!inside(softly, 4, 4.2), "a cut inside a soft word");
  // A long silence is no part of the words after it.
  const auto waited = cuts(62, {{2, 0.1f}, {4, quiet}, {3, 0.1f}});
  expect(inside(waited, 5.4, 6), "the words after a long silence begin with it");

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

  // Workers that take recordings side by side hold no more than two full encodes' states between them (2 x 2048 on
  // a CPU), and free their buffers only while they hold none.
  model.reset();
  context.options_json = R"({"threads":4,"lanes":4})";
  expect(vc::ModelRegistry::instance().plugins().front()->load(context, &model).ok(), "load with 4 workers");
  steps_a_part = 20;
  {
    const std::lock_guard lock(states_mutex);
    most_states = 0;
    trims = 0;
  }
  whole.audio = speech.data();
  whole.audio_len = 25 * 16000 * sizeof(float);
  const int held = sink.done;
  for (uint64_t id = 150; id < 162; ++id) expect(model->asr_submit({id, 0}, whole).ok(), "submit");
  expect(sink.wait(sink.done, held + 12), "the long recordings did not end");
  {
    const std::lock_guard lock(states_mutex);
    expect(most_states <= 2 * 2048, "the workers held more states than their shared limit");
    expect(held_states == 0, "a slot was not released");
    expect(trims > 0, "a worker beside busy ones kept its buffers");
    expect(trims_holding == 0, "buffers were freed while a slot held a recording");
  }
  steps_a_part = 1;

  // Without the lanes option there is one worker.
  model.reset();
  context.options_json = R"({"threads":4})";
  expect(vc::ModelRegistry::instance().plugins().front()->load(context, &model).ok(), "load without lanes");
  {
    const std::lock_guard lock(encoded_mutex);
    encoders.clear();
  }
  whole.audio = second.data();
  whole.audio_len = second.size() * sizeof(float);
  const int usual = sink.done;
  for (uint64_t id = 170; id < 186; ++id) expect(model->asr_submit({id, 0}, whole).ok(), "submit");
  expect(sink.wait(sink.done, usual + 16), "the recordings did not end");
  {
    const std::lock_guard lock(encoded_mutex);
    expect(encoders.size() == 1, "more than one worker without the lanes option");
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
