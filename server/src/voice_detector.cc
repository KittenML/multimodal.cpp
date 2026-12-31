#include "voice_detector.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <utility>

#include "vc/file_range.h"

namespace vc {
namespace {

constexpr size_t kBins = 129, kSpan = 256, kHop = 128, kFrames = 4, kCells = 128;
// {inputs, outputs, stride} of the four convolutions over time, each three frames wide.
constexpr struct { size_t in, out, stride; } kConv[] = {{kBins, 128, 1}, {128, 64, 2}, {64, 64, 2}, {64, 128, 1}};

// out += x * weights[x's row]. All layers work this way: the compiler turns it into vector code without -ffast-math.
void add(const float* x, size_t inputs, const float* weights, size_t outputs, float* out) {
  for (size_t i = 0; i < inputs; ++i) {
    const float value = x[i];
    const float* row = weights + i * outputs;
    for (size_t o = 0; o < outputs; ++o) out[o] += value * row[o];
  }
}

float sigmoid(float x) { return 1 / (1 + std::exp(-x)); }

// Python's round(samples / 16000, 1): to the tenth nearest to the binary value of the quotient.
double tenths(size_t samples) {
  const double seconds = double(samples) / 16000;
  const size_t low = samples / 1600;
  const double rest = std::fma(seconds, 10.0, -(double(low) + 0.5));  // its sign is exact
  return double(low + (rest > 0 || (rest == 0 && low % 2))) / 10;
}

}  // namespace

std::shared_ptr<const VoiceDetector> VoiceDetector::load(const std::string& path) {
  try {
    std::string bytes;
    if (!vc::FileRange(path).read_all(bytes)) throw std::runtime_error("cannot read " + path);
    uint64_t length = 0;  // safetensors: the length of a JSON header, the header, the numbers (little-endian)
    if (bytes.size() < sizeof length) throw std::runtime_error("cannot read " + path);
    std::memcpy(&length, bytes.data(), sizeof length);
    if (length > bytes.size() - sizeof length) throw std::runtime_error("damaged file " + path);
    const std::string header = bytes.substr(sizeof length, length);
    const char* data = bytes.data() + sizeof length + length;
    const size_t size = bytes.size() - sizeof length - length;
    const auto tensor = [&](const char* name, size_t count) {
      // One tensor's part of the header: "name":{"dtype":"F32","shape":[...],"data_offsets":[begin,end]}. No JSON
      // library is needed for this one file, so that every build of the models has the detector.
      const size_t at = header.find('"' + std::string(name) + "\":{");
      const std::string entry = at == std::string::npos ? "" : header.substr(at, header.find('}', at) - at);
      const size_t offsets = entry.find("\"data_offsets\":[");
      unsigned long long begin = 0, end = 0;
      if (offsets == std::string::npos || entry.find("\"dtype\":\"F32\"") == std::string::npos ||
          std::sscanf(entry.c_str() + offsets, "\"data_offsets\":[%llu,%llu]", &begin, &end) != 2 || begin > end ||
          end > size || end - begin != count * sizeof(float))
        throw std::runtime_error(std::string("unexpected tensor ") + name + " in " + path);
      std::vector<float> values(count);
      std::memcpy(values.data(), data + begin, end - begin);
      return values;
    };
    // [outputs][inputs][frames] becomes [frames][inputs][outputs].
    const auto turned = [&](const char* name, size_t outputs, size_t inputs, size_t frames) {
      const auto from = tensor(name, outputs * inputs * frames);
      std::vector<float> to(from.size());
      for (size_t o = 0; o < outputs; ++o)
        for (size_t i = 0; i < inputs; ++i)
          for (size_t f = 0; f < frames; ++f) to[(f * inputs + i) * outputs + o] = from[(o * inputs + i) * frames + f];
      return to;
    };
    auto detector = std::make_shared<VoiceDetector>();
    detector->basis_.weight = turned("stft_conv.weight", 2 * kBins, kSpan, 1);
    for (size_t i = 0; i < 4; ++i) {
      const std::string name = "conv" + std::to_string(i + 1);
      detector->convs_[i] = {turned((name + ".weight").c_str(), kConv[i].out, kConv[i].in, 3),
                             tensor((name + ".bias").c_str(), kConv[i].out)};
    }
    detector->input_ = {turned("lstm_cell.weight_ih", 4 * kCells, 128, 1), tensor("lstm_cell.bias_ih", 4 * kCells)};
    detector->hidden_ = {turned("lstm_cell.weight_hh", 4 * kCells, kCells, 1), tensor("lstm_cell.bias_hh", 4 * kCells)};
    detector->output_ = {turned("final_conv.weight", 1, kCells, 1), tensor("final_conv.bias", 1)};
    return detector;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "voice detector unusable: %s\n", ex.what());
    return nullptr;
  }
}

float VoiceDetector::probability(State& state, std::span<const float, kWindow> window, float limit) const {
  // The end of the last window, this one, and this one's end mirrored.
  std::array<float, 64 + kWindow + 64> x;
  std::copy(state.before.begin(), state.before.end(), x.begin());
  // A broken sample, such as NaN, would spoil the memory of the network for good.
  std::transform(window.begin(), window.end(), x.begin() + 64,
                 [limit](float sample) { return std::isfinite(sample) ? std::clamp(sample, -limit, limit) : 0; });
  for (size_t i = 0; i < 64; ++i) x[64 + kWindow + i] = x[64 + kWindow - 2 - i];
  std::copy_n(x.begin() + kWindow, 64, state.before.begin());

  // The strength of each frequency in four overlapping spans of 16 ms.
  std::array<float, kFrames * kBins> spectrum;
  for (size_t f = 0; f < kFrames; ++f) {
    std::array<float, 2 * kBins> waves{};
    add(x.data() + f * kHop, kSpan, basis_.weight.data(), waves.size(), waves.data());
    for (size_t b = 0; b < kBins; ++b)
      spectrum[f * kBins + b] = std::sqrt(waves[b] * waves[b] + waves[kBins + b] * waves[kBins + b]);
  }

  std::array<float, kFrames * 128> from, to;  // the widest layer has 128 outputs a frame
  const float* in = spectrum.data();
  size_t frames = kFrames;
  for (size_t layer = 0; layer < 4; ++layer) {
    const auto [inputs, outputs, stride] = kConv[layer];
    const size_t made = (frames - 1) / stride + 1;
    for (size_t f = 0; f < made; ++f) {
      float* out = to.data() + f * outputs;
      std::copy(convs_[layer].bias.begin(), convs_[layer].bias.end(), out);
      for (size_t k = 0; k < 3; ++k) {
        const size_t at = f * stride + k;  // one more than the frame, which can be before the first
        if (at >= 1 && at <= frames)
          add(in + (at - 1) * inputs, inputs, convs_[layer].weight.data() + k * inputs * outputs, outputs, out);
      }
      for (size_t o = 0; o < outputs; ++o) out[o] = std::max(out[o], 0.f);
    }
    std::swap(from, to);
    in = from.data();
    frames = made;
  }

  // The memory of what came before (LSTM).
  std::array<float, 4 * kCells> gates;
  for (size_t i = 0; i < gates.size(); ++i) gates[i] = input_.bias[i] + hidden_.bias[i];
  add(in, 128, input_.weight.data(), gates.size(), gates.data());
  add(state.hidden.data(), kCells, hidden_.weight.data(), gates.size(), gates.data());
  float result = output_.bias[0];
  for (size_t i = 0; i < kCells; ++i) {
    state.cell[i] = sigmoid(gates[kCells + i]) * state.cell[i] + sigmoid(gates[i]) * std::tanh(gates[2 * kCells + i]);
    state.hidden[i] = sigmoid(gates[3 * kCells + i]) * std::tanh(state.cell[i]);
    result += std::max(state.hidden[i], 0.f) * output_.weight[i];
  }
  return sigmoid(result);
}

bool VoiceDetector::hears(std::span<const float> pcm) const {
  float peak = 0;
  for (const float sample : pcm)
    if (std::isfinite(sample)) peak = std::max(peak, std::fabs(sample));
  // The network misses a very quiet voice, so it also gets the recording at full level.
  for (const float gain : {peak > 0 ? 0.9f / peak : 1.f, 1.f}) {
    State state;
    std::array<float, kWindow> window;
    for (size_t at = 0; at < pcm.size(); at += kWindow) {
      window.fill(0);
      for (size_t i = at; i < std::min(at + kWindow, pcm.size()); ++i) window[i - at] = gain * pcm[i];
      if (probability(state, window) >= 0.25f) return true;
    }
  }
  return false;
}

SpeechFinder::Change SpeechFinder::next(std::span<const float, VoiceDetector::kWindow> window) {
  return next_probability(detector_->probability(state_, window));
}

SpeechFinder::Change SpeechFinder::next_probability(float likely) {
  // Speech lasts for a quarter of a second or more; the default limits remain 0.5 and 0.35.
  constexpr size_t kShortest = 4000;
  const size_t at = std::exchange(at_, at_ + VoiceDetector::kWindow);
  voice_ = likely >= limits_.start;
  if (voice_) {
    if (!std::exchange(heard_, true)) begin_ = at;
    quiet_.reset();
  } else if (heard_ && likely < limits_.end) {
    if (!quiet_) quiet_ = at;
    if (at - *quiet_ >= pause_) {
      heard_ = false;
      return std::exchange(speaking_, false) ? Change::kEnded : Change::kNone;
    }
  }
  if (!heard_ || speaking_ || quiet_ || at_ - begin_ < kShortest) return Change::kNone;
  speaking_ = true;
  return Change::kBegan;
}

std::vector<AudioPiece> VoiceDetector::speech(std::span<const float> pcm, std::vector<AudioPiece>* pauses,
                                              std::optional<float> threshold) const {
  std::vector<AudioPiece> found;
  SpeechFinder finder(*this, 32000, threshold);
  std::array<float, kWindow> window;
  const auto add = [&] { found.push_back({finder.begin(), std::min(finder.end(), pcm.size())}); };
  for (size_t at = 0; at < pcm.size(); at += kWindow) {
    window.fill(0);
    std::copy_n(pcm.begin() + ptrdiff_t(at), std::min(kWindow, pcm.size() - at), window.begin());
    if (finder.next(window) == SpeechFinder::Change::kEnded) add();
    if (!pauses || finder.voice()) continue;
    if (pauses->empty() || pauses->back().end != at) pauses->push_back({at, at});
    pauses->back().end = std::min(at + kWindow, pcm.size());
  }
  if (finder.speaking()) add();
  return found;
}

std::vector<std::pair<double, double>> speech_timestamps(std::span<const float> probabilities, size_t samples) {
  constexpr float kStart = 0.5f, kEnd = 0.35f;
  constexpr size_t kShortest = 4000, kSilence = 1600, kPad = 480;  // 250, 100 and 30 ms
  std::vector<std::pair<size_t, size_t>> found;
  std::optional<size_t> start, quiet;
  for (size_t i = 0; i < probabilities.size(); ++i) {
    const size_t at = i * VoiceDetector::kWindow;
    const float likely = probabilities[i];
    if (likely >= kStart) {
      quiet.reset();
      if (!start) start = at;
    } else if (likely < kEnd && start) {
      if (!quiet) quiet = at;
      if (at - *quiet < kSilence) continue;
      if (*quiet - *start > kShortest) found.emplace_back(*start, *quiet);
      start.reset();
      quiet.reset();
    }
  }
  if (start && samples - *start > kShortest) found.emplace_back(*start, samples);

  // Two stretches are at least kSilence apart, so their margins never meet.
  std::vector<std::pair<double, double>> seconds;
  for (const auto& [from, to] : found)
    seconds.emplace_back(tenths(from - std::min(from, kPad)),
                         std::min(tenths(std::min(samples, to + kPad)), double(samples) / 16000));
  return seconds;
}

std::vector<std::pair<double, double>> VoiceDetector::timestamps(std::span<const float> pcm, float gain) const {
  State state;
  std::vector<float> probabilities;
  probabilities.reserve(pcm.size() / kWindow + 1);
  std::array<float, kWindow> window;
  for (size_t at = 0; at < pcm.size(); at += kWindow) {
    window.fill(0);
    std::copy_n(pcm.begin() + ptrdiff_t(at), std::min(kWindow, pcm.size() - at), window.begin());
    for (float& sample : window) sample *= gain;
    probabilities.push_back(probability(state, window, 8 * gain));
  }
  return speech_timestamps(probabilities, pcm.size());
}

}  // namespace vc
