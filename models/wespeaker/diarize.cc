#include "diarize.h"

#include "fbank.h"
#include "model.h"

#include <algorithm>
#include <exception>
#include <thread>

namespace mm_wespeaker {
namespace {

// The publisher's diar_batch_size, 32 windows of 150 frames; longer windows go in smaller batches.
constexpr int kBatchFrames = 32 * kWindowFrames;

// The frames [first, last) of feats, repeated from the start until they fill a window of `frames` (np.resize), and with
// cmn less each mel bin's mean over that window.
void append_window(std::vector<float>* batch, const std::vector<float>& feats, int64_t first, int64_t last, int frames,
                   bool cmn) {
  const size_t at = batch->size();
  batch->resize(at + static_cast<size_t>(frames) * kMels);
  float* window = batch->data() + at;
  for (int t = 0; t < frames; ++t) {
    const size_t from = static_cast<size_t>(first + t % (last - first)) * kMels;
    std::copy_n(feats.data() + from, kMels, window + static_cast<size_t>(t) * kMels);
  }
  for (int m = 0; cmn && m < kMels; ++m) {
    float sum = 0;
    for (int t = 0; t < frames; ++t) sum += window[t * kMels + m];
    const float mean = sum / static_cast<float>(frames);
    for (int t = 0; t < frames; ++t) window[t * kMels + m] -= mean;
  }
}

// Appends the embeddings of the `count` windows in batch.
void embed(Model& model, const std::vector<float>& batch, int count, int threads, std::vector<float>* out) {
  if (model.batches()) {
    const std::vector<float> some = model.embed(batch, count);
    out->insert(out->end(), some.begin(), some.end());
    return;
  }
  const size_t at = out->size(), size = batch.size() / static_cast<size_t>(count);
  out->resize(at + static_cast<size_t>(count) * kEmbedding);
  const int workers = std::clamp(threads, 1, count);
  std::vector<std::exception_ptr> failed(static_cast<size_t>(workers));
  const auto run = [&](int worker) {
    try {
      for (int w = worker; w < count; w += workers) {
        const auto begin = batch.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(w) * size);
        const std::vector<float> one = model.embed(std::vector<float>(begin, begin + static_cast<ptrdiff_t>(size)));
        std::copy(one.begin(), one.end(), out->begin() + static_cast<ptrdiff_t>(at + static_cast<size_t>(w) * kEmbedding));
      }
    } catch (...) {
      failed[static_cast<size_t>(worker)] = std::current_exception();
    }
  };
  std::vector<std::thread> helpers;
  for (int i = 1; i < workers; ++i) helpers.emplace_back(run, i);
  run(0);
  for (auto& helper : helpers) helper.join();
  for (const auto& error : failed) {
    if (error) std::rethrow_exception(error);
  }
}

}  // namespace

std::vector<Window> subsegments(int64_t length, int window, int period) {
  if (length <= window) return {{0, length}};
  std::vector<Window> windows;
  for (int64_t first = 0; first < length - window + period; first += period) {
    windows.push_back({first, std::min<int64_t>(first + window, length)});
  }
  return windows;
}

std::vector<Turn> diarize(Model& model, const std::vector<float>& pcm,
                          const std::vector<std::pair<double, double>>& speech, const Settings& settings, int threads,
                          const std::function<bool()>& stop) {
  // Frames as the publisher counts them: whole milliseconds over the 10 ms shift.
  const int frames_per_window = static_cast<int>(settings.window_secs * 1000) / 10;
  const int period = std::max(1, static_cast<int>(settings.period_secs * 1000) / 10);
  const int batch_size = std::max(1, kBatchFrames / frames_per_window);
  std::vector<Turn> windows;
  std::vector<float> batch, embeddings;
  int waiting = 0;
  const auto flush = [&] {
    if (!waiting || stop()) return;
    embed(model, batch, waiting, threads, &embeddings);
    batch.clear();
    waiting = 0;
  };
  const double duration = static_cast<double>(pcm.size()) / kSampleRate;
  for (const auto& [from, to] : speech) {
    // A time past the end may not even fit an integer.
    const double begin = std::min(from, duration), end = std::min(to, duration);
    if (end - begin < settings.min_duration) continue;
    // Times are cut to whole samples and milliseconds as the publisher cuts them.
    const size_t first = std::min(pcm.size(), static_cast<size_t>(begin * kSampleRate));
    const size_t last = std::min(pcm.size(), static_cast<size_t>(end * kSampleRate));
    const int64_t begin_ms = static_cast<int64_t>(begin * 1000), end_ms = static_cast<int64_t>(end * 1000);
    if (last <= first) continue;
    const std::vector<float> feats = model.features(std::vector<float>(pcm.begin() + static_cast<ptrdiff_t>(first),
                                                                       pcm.begin() + static_cast<ptrdiff_t>(last)),
                                                    false);
    const int64_t frames = static_cast<int64_t>(feats.size() / kMels);
    for (const Window& window : subsegments((end_ms - begin_ms) / 10, frames_per_window, period)) {
      if (window.first >= frames) break;
      append_window(&batch, feats, window.first, std::min(window.last, frames), frames_per_window, settings.subseg_cmn);
      windows.push_back({static_cast<double>(begin_ms + window.first * 10) / 1000.0,
                         static_cast<double>(begin_ms + window.last * 10) / 1000.0, 0});
      if (++waiting == batch_size) flush();
      if (stop()) return {};
    }
  }
  flush();
  if (stop()) return {};
  const std::vector<int> labels = cluster_speakers(embeddings, windows.size(), kEmbedding, stop);
  if (stop()) return {};
  for (size_t i = 0; i < windows.size(); ++i) windows[i].speaker = labels[i];
  return merge_turns(windows);
}

}  // namespace mm_wespeaker
