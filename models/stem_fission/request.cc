#include "request.h"

#include <algorithm>
#include <stdexcept>

namespace vc::stem_fission {
namespace {

// The sample at `i` of a signal of `n` samples that is reflected at both ends without repeating them (torch's
// "reflect"). Valid for -n < i < 2n - 1.
size_t reflected(ptrdiff_t i, size_t n) {
  if (i < 0) return static_cast<size_t>(-i);
  const size_t u = static_cast<size_t>(i);
  return u < n ? u : 2 * n - 2 - u;
}

}  // namespace

Request parse_request(const std::map<std::string, std::string>& fields) {
  Request r;
  std::string stems;
  for (const auto& [name, value] : fields) {
    if (name == "model") {
      if (value != "stem-fission-v1-small") throw std::invalid_argument("model must be stem-fission-v1-small");
    } else if (name == "stems") {
      stems = value;
      if (stems.empty()) throw std::invalid_argument("stems must name at least one stem");
    } else if (name == "quality") {
      r.quality = value;
    } else {
      throw std::invalid_argument("unknown field " + name);
    }
  }
  // v1-Small's separator runs once per chunk at every quality; only the overlap changes.
  if (r.quality == "medium" || r.quality == "high") r.overlap = 2;
  else if (r.quality == "highest") r.overlap = 4;
  else throw std::invalid_argument("quality must be medium, high or highest");

  if (stems.empty()) {
    r.stems.assign(kStems.begin(), kStems.end());
    return r;
  }
  for (size_t begin = 0;;) {
    const size_t comma = stems.find(',', begin);
    const std::string stem = stems.substr(begin, comma == std::string::npos ? comma : comma - begin);
    head_of(stem);
    if (std::find(r.stems.begin(), r.stems.end(), stem) != r.stems.end())
      throw std::invalid_argument("stem named twice: " + stem);
    r.stems.push_back(stem);
    if (comma == std::string::npos) return r;
    begin = comma + 1;
  }
}

size_t head_of(std::string_view stem) {
  for (size_t h = 0; h < kHeads; ++h)
    if (kHeadStems[h] == stem) return h;
  throw std::invalid_argument("stems are vocals, drums, bass and other, not \"" + std::string(stem) + "\"");
}

Plan plan_song(size_t samples, int overlap) {
  if (samples == 0 || (overlap != 2 && overlap != 4)) throw std::invalid_argument("empty song or bad overlap");
  const size_t hop = kChunk / static_cast<size_t>(overlap);
  const size_t margin = kChunk - hop;
  Plan plan;
  plan.samples = samples;
  plan.padding = samples > 2 * margin ? margin : 0;
  const size_t total = samples + 2 * plan.padding;
  // Chunks that start after the song hold only padding, so the starts end at padding + samples.
  for (size_t start = 0; start < plan.padding + samples; start += hop) {
    const size_t length = std::min(kChunk, total - start);
    plan.chunks.push_back({start, length, start == 0, start + length == total});
  }
  return plan;
}

std::vector<float> chunk_window(const Chunk& chunk) {
  constexpr size_t fade = kChunk / 10;
  std::vector<float> window(chunk.length, 1.0f);
  const float step = 1.0f / static_cast<float>(fade - 1);  // torch.linspace(0, 1, fade)
  if (!chunk.first)
    for (size_t i = 0; i < std::min(fade, chunk.length); ++i) window[i] = static_cast<float>(i) * step;
  if (!chunk.last) {  // a chunk that is not the last one is whole, so it is longer than the fade
    for (size_t i = 0; i < fade; ++i) window[chunk.length - fade + i] = static_cast<float>(fade - 1 - i) * step;
  }
  return window;
}

std::vector<float> pad_chunk(const std::vector<float>& chunk) {
  const size_t n = chunk.size() / kChannels;
  if (n == 0 || n > kChunk) throw std::invalid_argument("bad chunk length");
  std::vector<float> out(kChannels * kChunk, 0.0f);
  const bool reflect = n > kChunk / 2;  // then the padding is shorter than the chunk
  for (size_t c = 0; c < kChannels; ++c) {
    const float* in = chunk.data() + c * n;
    float* to = out.data() + c * kChunk;
    std::copy(in, in + n, to);
    if (reflect)
      for (size_t i = n; i < kChunk; ++i) to[i] = in[reflected(static_cast<ptrdiff_t>(i), n)];
  }
  return out;
}

std::vector<std::vector<float>> separate_song(const std::vector<float>& mixture, const Request& request,
                                              const ChunkModel& model) {
  if (mixture.empty() || mixture.size() % kChannels) throw std::invalid_argument("expected planar stereo");
  const size_t samples = mixture.size() / kChannels;
  const Plan plan = plan_song(samples, request.overlap);
  const size_t total = samples + 2 * plan.padding;

  std::vector<size_t> heads;
  for (const auto& stem : request.stems) heads.push_back(head_of(stem));
  // Only the requested heads are cross-faded and kept.
  std::vector<std::vector<float>> sums(heads.size(), std::vector<float>(kChannels * total, 0.0f));
  std::vector<float> weight(total, 0.0f);
  for (const Chunk& chunk : plan.chunks) {
    std::vector<float> in(kChannels * chunk.length);
    for (size_t c = 0; c < kChannels; ++c)
      for (size_t i = 0; i < chunk.length; ++i) {
        const auto at = static_cast<ptrdiff_t>(chunk.start + i) - static_cast<ptrdiff_t>(plan.padding);
        in[c * chunk.length + i] = mixture[c * samples + reflected(at, samples)];
      }
    const std::vector<float> out = model(in);
    if (out.size() != kHeads * kChannels * chunk.length)
      throw std::runtime_error("the model returned a wrong number of samples");
    const std::vector<float> window = chunk_window(chunk);
    for (size_t s = 0; s < heads.size(); ++s)
      for (size_t c = 0; c < kChannels; ++c) {
        const float* from = out.data() + (heads[s] * kChannels + c) * chunk.length;
        float* to = sums[s].data() + c * total + chunk.start;
        for (size_t i = 0; i < chunk.length; ++i) to[i] += window[i] * from[i];
      }
    for (size_t i = 0; i < chunk.length; ++i) weight[chunk.start + i] += window[i];
  }

  std::vector<std::vector<float>> stems(heads.size(), std::vector<float>(kChannels * samples));
  for (size_t s = 0; s < heads.size(); ++s)
    for (size_t c = 0; c < kChannels; ++c)
      for (size_t i = 0; i < samples; ++i)
        stems[s][c * samples + i] = sums[s][c * total + plan.padding + i] / weight[plan.padding + i];
  return stems;
}

}  // namespace vc::stem_fission
