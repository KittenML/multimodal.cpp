#include "pipeline.h"

#include "../wespeaker/fbank.h"
#include "../wespeaker/model.h"

#include "vc/platform/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>

namespace mm_pyannote {
namespace {

using mm_wespeaker::kChannels;
using mm_wespeaker::kEmbedding;
using mm_wespeaker::kMels;
static_assert(kEmbedding == kDimension);

constexpr int kFbankFrames = 1 + (kChunk - mm_wespeaker::kWindow) / mm_wespeaker::kShift;  // 998
constexpr int kFbankStep = kStep / mm_wespeaker::kShift;                                   // 100
// The publisher cannot embed less than 400 samples, so a mask of this many frames or fewer is too short for it:
// ceil(kFrames * 400 / kChunk).
constexpr int kShortest = 2;
constexpr double kMinActive = 0.2;  // of a chunk alone, for an embedding to take part in the clustering

double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// f(i) for i in [0, count) on up to `threads` threads; the first exception is rethrown.
template <class F>
void each(int count, int threads, F&& f) {
  std::atomic<int> next{0};
  std::exception_ptr failed;
  std::mutex mutex;
  const auto run = [&] {
    try {
      for (int i = next++; i < count; i = next++) f(i);
    } catch (...) {
      std::lock_guard lock(mutex);
      if (!failed) failed = std::current_exception();
      next = count;
    }
  };
  std::vector<std::thread> helpers;
  for (int i = 1; i < std::min(threads, count); ++i) helpers.emplace_back(run);
  run();
  for (auto& helper : helpers) helper.join();
  if (failed) std::rethrow_exception(failed);
}

// Where chunk c starts on the frame grid: the frame nearest to c seconds (ties to even, as numpy rounds).
int64_t first_frame(int c) { return static_cast<int64_t>(std::nearbyint(c * 1.0 / kFrameStep)); }

// The statistics pooling of one mask over `length` frames of kChannels values, channel after channel: the weighted
// mean, then the unbiased weighted deviation, as the publisher computes them.
void pool(const float* frames, int length, const float* weights, float* out) {
  float v1 = 1e-8f, v2 = 0;
  for (int t = 0; t < length; ++t) v1 += weights[t], v2 += weights[t] * weights[t];
  const float below = v1 - v2 / v1 + 1e-8f;
  for (int c = 0; c < kChannels; ++c) {
    const float* x = frames + static_cast<size_t>(c) * length;
    float sum = 0;
    for (int t = 0; t < length; ++t) sum += x[t] * weights[t];
    const float mean = sum / v1;
    float square = 0;
    for (int t = 0; t < length; ++t) square += (x[t] - mean) * (x[t] - mean) * weights[t];
    out[c] = mean;
    out[kChannels + c] = std::sqrt(square / below);
  }
}

// Each speaker's turns in a frames x speakers activation: on from the first frame above one half to the first below.
std::vector<Turn> turns_of(const std::vector<uint8_t>& on, int64_t frames, int speakers) {
  std::vector<Turn> turns;
  const auto middle = [](int64_t t) { return static_cast<double>(t) * kFrameStep + kFrameDuration / 2; };
  for (int k = 0; k < speakers; ++k) {
    bool active = false;
    int64_t start = 0;
    for (int64_t t = 0; t < frames; ++t) {
      const bool now_on = on[static_cast<size_t>(t * speakers + k)] != 0;
      if (now_on == active) continue;
      if (active) turns.push_back({middle(start), middle(t), k});
      else start = t;
      active = now_on;
    }
    if (active && start < frames - 1) turns.push_back({middle(start), middle(frames - 1), k});
  }
  std::sort(turns.begin(), turns.end(), [](const Turn& a, const Turn& b) {
    return a.begin != b.begin ? a.begin < b.begin : a.end != b.end ? a.end < b.end : a.speaker < b.speaker;
  });
  return turns;
}

}  // namespace

Result diarize(const Models& models, std::span<const float> pcm, const Settings& settings,
               const std::function<bool()>& stop, Times* times) {
  Times spent;
  const double started = now();
  if (pcm.empty()) return {};
  const int64_t samples = static_cast<int64_t>(pcm.size());
  // Whole chunks, and one more, padded with silence, for what is left over.
  const int64_t whole = samples >= kChunk ? (samples - kChunk) / kStep + 1 : 0;
  const int chunks = static_cast<int>(whole + (samples < kChunk || (samples - kChunk) % kStep > 0));
  std::vector<float> padded(static_cast<size_t>(chunks - 1) * kStep + kChunk, 0.f);
  std::copy_n(pcm.begin(), std::min<size_t>(pcm.size(), padded.size()), padded.begin());

  // Who talks in each chunk (bit s of a frame for local speaker s), and an embedding for each local speaker who
  // talks. The embedding network's frames are the same for the speakers of a chunk, so it runs once per chunk and only
  // the pooling runs once per speaker. (The publisher runs all of it for each.)
  std::vector<uint8_t> local(static_cast<size_t>(chunks) * kFrames);
  std::vector<int> talking(static_cast<size_t>(chunks) * kSpeakers, 0);  // frames of each local speaker
  std::vector<int> alone(talking.size(), 0);                             // and of those, with nobody else
  std::vector<float> embeddings(talking.size() * kEmbedding, 0.f);
  // The features of the whole recording, once: a chunk's frames are 100 frames after the last one's, each made from
  // its own 400 samples alone.
  const std::vector<float> fbank = models.embedding.features(padded, false);
  spent.front_end = now() - started;

  const auto segment = [&](int c) {
    if (stop()) return;
    uint8_t* mask = &local[c * size_t{kFrames}];
    models.segmentation.run(padded.data() + static_cast<size_t>(c) * kStep, mask);
    for (int f = 0; f < kFrames; ++f) {
      for (int s = 0; s < kSpeakers; ++s) {
        if (!(mask[f] >> s & 1)) continue;
        ++talking[c * kSpeakers + s];
        alone[c * kSpeakers + s] += mask[f] == 1u << s;
      }
    }
  };
  const auto active = [&](int c) {
    return talking[c * kSpeakers] || talking[c * kSpeakers + 1] || talking[c * kSpeakers + 2];
  };
  // The embeddings of one group of chunks, which go through the network in one graph.
  const auto embed = [&](const int* wanted, int n) {
    std::vector<float> feats(static_cast<size_t>(n) * kFbankFrames * kMels);
    for (int i = 0; i < n; ++i) {
      float* to = feats.data() + static_cast<size_t>(i) * kFbankFrames * kMels;
      const float* from = fbank.data() + static_cast<size_t>(wanted[i]) * kFbankStep * kMels;
      std::copy_n(from, static_cast<size_t>(kFbankFrames) * kMels, to);
      for (int m = 0; m < kMels; ++m) {  // less each bin's mean over the chunk
        float sum = 0;
        for (int t = 0; t < kFbankFrames; ++t) sum += to[t * kMels + m];
        const float mean = sum / kFbankFrames;
        for (int t = 0; t < kFbankFrames; ++t) to[t * kMels + m] -= mean;
      }
    }
    int steps = 0;
    const std::vector<float> frames = models.embedding.frames(feats, n, &steps);
    std::vector<float> statistics;
    std::vector<size_t> where;
    std::vector<float> weights(static_cast<size_t>(steps));
    for (int i = 0; i < n; ++i) {
      const int c = wanted[i];
      for (int s = 0; s < kSpeakers; ++s) {
        if (!talking[c * kSpeakers + s]) continue;
        // The speaker's frames without the ones where another talks too, or all of them if that leaves too few.
        const bool clean = alone[c * kSpeakers + s] > kShortest;
        for (int t = 0; t < steps; ++t) {  // the nearest of the kFrames of the mask, as torch interpolates
          const int f = std::min(static_cast<int>(std::floor(t * (static_cast<float>(kFrames) / steps))), kFrames - 1);
          const unsigned mask = local[c * size_t{kFrames} + f];
          weights[t] = (mask >> s & 1) && (!clean || mask == 1u << s) ? 1.f : 0.f;
        }
        statistics.resize(statistics.size() + 2 * kChannels);
        pool(frames.data() + static_cast<size_t>(i) * kChannels * steps, steps, weights.data(),
             statistics.data() + statistics.size() - 2 * kChannels);
        where.push_back(static_cast<size_t>(c * kSpeakers + s));
      }
    }
    const std::vector<float> made = models.embedding.project(statistics, static_cast<int>(where.size()));
    for (size_t i = 0; i < where.size(); ++i) {
      std::copy_n(made.data() + i * kEmbedding, kEmbedding, embeddings.data() + where[i] * kEmbedding);
    }
  };

  if (models.embedding.batches()) {
    // The segmentation runs on the processor and the embedding network on the other device, so they run side by side:
    // a chunk's embeddings can be made as soon as it is segmented.
    std::mutex mutex;
    std::condition_variable segmented;
    std::vector<char> ready(chunks, 0);
    std::atomic<bool> abandoned{false};
    std::exception_ptr failed;
    std::thread segmenter([&] {
      try {
        each(chunks, models.threads, [&](int c) {
          if (!abandoned) segment(c);
          {
            std::lock_guard lock(mutex);
            ready[c] = 1;
          }
          segmented.notify_one();
        });
      } catch (...) {
        std::lock_guard lock(mutex);
        failed = std::current_exception();
      }
      spent.segmentation = now() - started - spent.front_end;
      segmented.notify_one();
    });
    struct Join {
      std::thread& thread;
      std::atomic<bool>& abandoned;
      ~Join() {
        abandoned = true;  // the chunks left, if this is an error
        if (thread.joinable()) thread.join();
      }
    } join{segmenter, abandoned};
    const int batch = std::max(1, models.batch);
    std::vector<int> group;
    for (int c = 0; c < chunks && !stop(); ++c) {
      {
        std::unique_lock lock(mutex);
        segmented.wait(lock, [&] { return ready[c] || failed; });
        if (failed) std::rethrow_exception(failed);
      }
      if (active(c)) group.push_back(c);
      if (static_cast<int>(group.size()) == batch || (c + 1 == chunks && !group.empty())) {
        embed(group.data(), static_cast<int>(group.size()));
        group.clear();
      }
    }
    segmenter.join();
    if (failed) std::rethrow_exception(failed);
  } else {
    each(chunks, models.threads, segment);
    spent.segmentation = now() - started - spent.front_end;
    std::vector<int> wanted;
    for (int c = 0; c < chunks; ++c) {
      if (active(c)) wanted.push_back(c);
    }
    // The CPU kernels take chunks side by side on the model's pool.
    each(static_cast<int>(wanted.size()), models.threads, [&](int i) {
      if (!stop()) embed(&wanted[i], 1);
    });
  }
  if (stop()) return {};
  spent.embedding = now() - started - spent.front_end;
  double mark = now();

  // How many talk in each frame of the recording: the mean over the chunks that hear it, rounded.
  const int64_t length = static_cast<int64_t>(
                             std::nearbyint((kChunk / 16000.0 + (chunks - 1) * 1.0) / kFrameStep)) + 1;
  std::vector<float> total(static_cast<size_t>(length), 0), heard(static_cast<size_t>(length), 0);
  for (int c = 0; c < chunks; ++c) {
    const int64_t first = first_frame(c);
    for (int f = 0; f < kFrames && first + f < length; ++f) {
      const unsigned mask = local[c * size_t{kFrames} + f];
      int count = 0;
      for (int s = 0; s < kSpeakers; ++s) count += mask >> s & 1;
      total[first + f] += static_cast<float>(count);
      heard[first + f] += 1;
    }
  }
  std::vector<int> count(static_cast<size_t>(length), 0);
  int most = 0;
  for (int64_t t = 0; t < length; ++t) {
    if (heard[t] > 0) count[t] = static_cast<int>(std::nearbyint(total[t] / heard[t]));
    most = std::max(most, count[t]);
  }
  if (!most) return {};

  // The embeddings that are alone long enough to count go into the clustering.
  std::vector<size_t> train;
  for (size_t i = 0; i < talking.size(); ++i) {
    const float* e = embeddings.data() + i * kEmbedding;
    if (talking[i] && alone[i] >= kMinActive * kFrames &&
        std::all_of(e, e + kEmbedding, [](float v) { return !std::isnan(v); })) {
      train.push_back(i);
    }
  }
  const size_t n = train.size();
  std::vector<float> chosen(n * kEmbedding);
  for (size_t i = 0; i < n; ++i) std::copy_n(&embeddings[train[i] * kEmbedding], kEmbedding, &chosen[i * kEmbedding]);

  const int wanted_speakers = settings.num_speakers;
  int low = wanted_speakers ? wanted_speakers : settings.min_speakers ? settings.min_speakers : 1;
  const int high = wanted_speakers ? wanted_speakers
                   : settings.max_speakers ? settings.max_speakers : std::numeric_limits<int>::max();
  low = std::min(low, high);

  std::vector<int> hard(talking.size(), 0);  // the speaker of each local speaker of each chunk
  std::vector<double> centres;               // speakers x kEmbedding
  int clusters = 1;
  if (n < 2) {
    centres.assign(kEmbedding, 0);
    for (size_t i = 0; i < n; ++i) {
      for (int d = 0; d < kEmbedding; ++d) centres[d] = chosen[i * kEmbedding + d];
    }
  } else {
    std::vector<double> unit(n * kEmbedding);
    for (size_t i = 0; i < n; ++i) {
      double norm = 0;
      for (int d = 0; d < kEmbedding; ++d) {
        unit[i * kEmbedding + d] = chosen[i * kEmbedding + d];
        norm += unit[i * kEmbedding + d] * unit[i * kEmbedding + d];
      }
      norm = std::sqrt(norm);
      for (int d = 0; d < kEmbedding; ++d) unit[i * kEmbedding + d] /= norm;
    }
    const Hyper hyper;
    std::vector<int> initial = centroid_linkage(unit, n, kEmbedding, hyper.threshold, models.threads, stop);
    if (stop()) return {};
    const std::vector<double> features = models.plda.transform(chosen, n);
    std::vector<double> priors;
    const std::vector<double> gamma = vbx(initial, features, n, models.plda.phi, hyper.fa, hyper.fb, &priors);
    std::vector<size_t> kept;
    for (size_t k = 0; k < priors.size(); ++k) {
      if (priors[k] > 1e-7) kept.push_back(k);
    }
    clusters = static_cast<int>(kept.size());
    centres.assign(kept.size() * kEmbedding, 0);
    for (size_t k = 0; k < kept.size(); ++k) {
      double mass = 0;
      for (size_t i = 0; i < n; ++i) {
        const double weight = gamma[i * priors.size() + kept[k]];
        mass += weight;
        for (int d = 0; d < kEmbedding; ++d) centres[k * kEmbedding + d] += weight * chosen[i * kEmbedding + d];
      }
      for (int d = 0; d < kEmbedding; ++d) centres[k * kEmbedding + d] /= mass;
    }
    // A forced number of speakers that VBx did not find: k-means, as the publisher does.
    const int forced = std::min<int64_t>(clusters < low ? low : clusters > high ? high : wanted_speakers,
                                         static_cast<int64_t>(n));
    const bool constrained = !forced || forced == clusters;
    if (!constrained) {
      const std::vector<int> labels = kmeans(unit, n, kEmbedding, forced);
      clusters = forced;
      centres.assign(static_cast<size_t>(forced) * kEmbedding, 0);
      std::vector<double> sizes(forced, 0);
      for (size_t i = 0; i < n; ++i) {
        ++sizes[labels[i]];
        for (int d = 0; d < kEmbedding; ++d) centres[labels[i] * kEmbedding + d] += chosen[i * kEmbedding + d];
      }
      for (int k = 0; k < forced; ++k) {
        for (int d = 0; d < kEmbedding; ++d) centres[k * kEmbedding + d] /= std::max(sizes[k], 1.0);
      }
    }

    // Each local speaker who talks to the closest centre by cosine; in one chunk to different speakers (unless the
    // number was forced).
    std::vector<double> lengths(clusters, 0);
    for (int k = 0; k < clusters; ++k) {
      for (int d = 0; d < kEmbedding; ++d) lengths[k] += centres[k * kEmbedding + d] * centres[k * kEmbedding + d];
      lengths[k] = std::sqrt(lengths[k]);
    }
    std::vector<double> scores(talking.size() * clusters, 0);
    double lowest = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < talking.size(); ++i) {
      if (!talking[i]) continue;
      const float* e = embeddings.data() + i * kEmbedding;
      double norm = 0;
      for (int d = 0; d < kEmbedding; ++d) norm += static_cast<double>(e[d]) * e[d];
      norm = std::sqrt(norm);
      for (int k = 0; k < clusters; ++k) {
        double dot = 0;
        for (int d = 0; d < kEmbedding; ++d) dot += e[d] * centres[k * kEmbedding + d];
        const double score = 2 - (1 - dot / (norm * lengths[k]));
        scores[i * clusters + k] = score;
        lowest = std::min(lowest, score);
      }
    }
    for (size_t i = 0; i < talking.size(); ++i) {
      if (!talking[i]) std::fill_n(&scores[i * clusters], clusters, lowest - 1);
    }
    for (int c = 0; c < chunks; ++c) {
      if (constrained) {
        assign(&scores[static_cast<size_t>(c) * kSpeakers * clusters], kSpeakers, clusters, &hard[c * kSpeakers]);
        continue;
      }
      for (int s = 0; s < kSpeakers; ++s) {
        const double* row = &scores[static_cast<size_t>(c * kSpeakers + s) * clusters];
        hard[c * kSpeakers + s] = static_cast<int>(std::max_element(row, row + clusters) - row);
      }
    }
  }
  for (size_t i = 0; i < talking.size(); ++i) {
    if (!talking[i]) hard[i] = -2;
  }

  // Back to one time line: each speaker's activity is the number of chunks that hear them in a frame, and the `count`
  // most active speakers talk.
  const int found = *std::max_element(hard.begin(), hard.end()) + 1;
  int limit = std::min(high, settings.exclusive ? 1 : most);
  for (int& value : count) value = std::min(value, limit);
  const int speakers = std::max(found, std::min(most, limit));
  std::vector<float> activity(static_cast<size_t>(length) * speakers, 0.f);
  for (int c = 0; c < chunks; ++c) {
    const int64_t first = first_frame(c);
    for (int f = 0; f < kFrames && first + f < length; ++f) {
      const unsigned mask = local[c * size_t{kFrames} + f];
      for (int s = 0; s < kSpeakers; ++s) {
        const int k = hard[c * kSpeakers + s];
        if (k < 0 || !(mask >> s & 1)) continue;
        bool again = false;
        for (int other = 0; other < s; ++other) again |= hard[c * kSpeakers + other] == k && (mask >> other & 1);
        if (!again) activity[static_cast<size_t>((first + f) * speakers + k)] += 1;
      }
    }
  }
  std::vector<uint8_t> on(static_cast<size_t>(length) * speakers, 0);
  std::vector<int> order(speakers);
  for (int64_t t = 0; t < length; ++t) {
    const int talk = std::min(count[t], speakers);
    if (!talk) continue;
    const float* row = &activity[static_cast<size_t>(t * speakers)];
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return row[a] > row[b]; });
    for (int i = 0; i < talk; ++i) on[static_cast<size_t>(t * speakers + order[i])] = 1;
  }

  Result result;
  result.turns = turns_of(on, length, speakers);
  std::vector<int> number(speakers, -1);
  for (Turn& turn : result.turns) {
    if (number[turn.speaker] < 0) {
      number[turn.speaker] = static_cast<int>(result.voice.size());
      std::vector<float> voice(kEmbedding, 0.f);
      if (turn.speaker < static_cast<int>(centres.size() / kEmbedding) && n) {
        for (int d = 0; d < kEmbedding; ++d) voice[d] = static_cast<float>(centres[turn.speaker * kEmbedding + d]);
      }
      result.voice.push_back(std::move(voice));
    }
    turn.speaker = number[turn.speaker];
  }
  spent.clustering = now() - mark;
  spent.total = now() - started;
  if (times) *times = spent;
  return result;
}

}  // namespace mm_pyannote
