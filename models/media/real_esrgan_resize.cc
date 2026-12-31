#include "real_esrgan.h"
#include "vc/platform/usable_cpus.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <future>
#include <thread>

// OpenCV's resize, as the publisher's script applies --outscale (imgproc/src/resize.cpp): the same source positions,
// coefficients, border replication and, for 8-bit images, 11-bit fixed-point arithmetic.

namespace vc::media {
namespace {

void lanczos4(float x, float* coefficients) {
  static const double s45 = 0.70710678118654752440084436210485;
  static const double cs[][2] = {{1, 0}, {-s45, -s45}, {0, 1}, {s45, -s45}, {-1, 0}, {s45, s45}, {0, -1}, {-s45, s45}};
  if (x < FLT_EPSILON) {
    for (int i = 0; i < 8; ++i) coefficients[i] = 0;
    coefficients[3] = 1;
    return;
  }
  float sum = 0;
  const double pi = 3.1415926535897932384626433832795;
  const double y0 = -(x + 3) * pi * 0.25, s0 = std::sin(y0), c0 = std::cos(y0);
  for (int i = 0; i < 8; ++i) {
    const float y0_ = x + 3 - i;
    if (std::fabs(y0_) >= 1e-6f) {
      const double y = -y0_ * pi * 0.25;
      coefficients[i] = float((cs[i][0] * s0 + cs[i][1] * c0) / (y * y));
    } else {
      coefficients[i] = 1e30f;
    }
    sum += coefficients[i];
  }
  sum = 1.f / sum;
  for (int i = 0; i < 8; ++i) coefficients[i] *= sum;
}

struct Axis {
  std::vector<int> first;        // source index of each output's first tap
  std::vector<float> weights;    // taps per output
  std::vector<int16_t> fixed;    // the same in 1/2048
};

Axis axis(int from, int to, int taps) {
  Axis a;
  a.first.resize(size_t(to));
  a.weights.resize(size_t(to) * taps);
  a.fixed.resize(size_t(to) * taps);
  const double scale = 1.0 / (double(to) / from);
  for (int d = 0; d < to; ++d) {
    float f = float((d + 0.5) * scale - 0.5);
    int s = int(std::floor(f));
    f -= float(s);
    if (taps == 2) {
      if (s < 0) f = 0, s = 0;
      if (s >= from - 1) f = 0, s = from - 1;
    }
    float* w = &a.weights[size_t(d) * taps];
    if (taps == 8) {
      lanczos4(f, w);
    } else {
      w[0] = 1.f - f;
      w[1] = f;
    }
    a.first[size_t(d)] = s - (taps / 2 - 1);
    for (int k = 0; k < taps; ++k)
      a.fixed[size_t(d) * taps + k] = int16_t(std::clamp(int(std::nearbyintf(w[k] * 2048.f)), -32768, 32767));
  }
  return a;
}

// Rows [0, rows) in slices on up to 16 threads.
template <class Work>
void parallel_rows(int rows, const Work& work) {
  const int count = std::clamp(std::min(rows / 64, int(vc::platform::usable_cpus())), 1, 16);
  std::vector<std::future<void>> parts;
  for (int i = 1; i < count; ++i)
    parts.push_back(std::async(std::launch::async, work, int(int64_t(rows) * i / count), int(int64_t(rows) * (i + 1) / count)));
  work(0, rows / count);
  for (auto& part : parts) part.get();
}

// Lanczos4 over integer pixels: T is the value type, W the sum type (int for 8 bits, float for 16).
template <class T, class W, class C>
void resample(const T* in, int width, int height, int channels, T* out, int out_width, int out_height, const Axis& x,
              const Axis& y, const C* xw, const C* yw) {
  parallel_rows(out_height, [&](int from, int to) {
    const int row = out_width * channels;
    // a ring of 8 horizontally resampled source rows
    std::vector<W> ring(size_t(row) * 8);
    int held[8];
    std::fill(held, held + 8, -1);
    for (int dy = from; dy < to; ++dy) {
      const W* lines[8];
      for (int k = 0; k < 8; ++k) {
        const int sy = std::clamp(y.first[size_t(dy)] + k, 0, height - 1);
        W* line = &ring[size_t(sy % 8) * row];
        if (held[sy % 8] != sy) {
          const T* source = in + size_t(sy) * width * channels;
          for (int dx = 0; dx < out_width; ++dx) {
            const int first = x.first[size_t(dx)];
            const C* w = xw + size_t(dx) * 8;
            int at[8];
            for (int j = 0; j < 8; ++j) at[j] = std::clamp(first + j, 0, width - 1) * channels;
            for (int c = 0; c < channels; ++c) {
              W sum = 0;
              for (int j = 0; j < 8; ++j) sum += W(source[at[j] + c]) * W(w[j]);
              line[dx * channels + c] = sum;
            }
          }
          held[sy % 8] = sy;
        }
        lines[k] = line;
      }
      const C* w = yw + size_t(dy) * 8;
      T* target = out + size_t(dy) * row;
      for (int i = 0; i < row; ++i) {
        W sum = 0;
        for (int k = 0; k < 8; ++k) sum += lines[k][i] * W(w[k]);
        if constexpr (std::is_same_v<W, int>) {
          target[i] = T(std::clamp((sum + (1 << 21)) >> 22, 0, 255));
        } else {
          target[i] = T(std::clamp(int(std::nearbyintf(sum)), 0, 65535));
        }
      }
    }
  });
}

}  // namespace

SrImage sr_resize(const SrImage& input, int width, int height) {
  SrImage out;
  out.width = width;
  out.height = height;
  out.channels = input.channels;
  out.deep = input.deep;
  out.bytes.resize(size_t(width) * height * input.channels * (input.deep ? 2 : 1));
  const Axis x = axis(input.width, width, 8), y = axis(input.height, height, 8);
  if (input.deep) {
    resample<uint16_t, float, float>(reinterpret_cast<const uint16_t*>(input.bytes.data()), input.width, input.height,
                                     input.channels, reinterpret_cast<uint16_t*>(out.bytes.data()), width, height, x, y,
                                     x.weights.data(), y.weights.data());
  } else {
    resample<uint8_t, int, int16_t>(input.bytes.data(), input.width, input.height, input.channels, out.bytes.data(), width,
                                    height, x, y, x.fixed.data(), y.fixed.data());
  }
  return out;
}

std::vector<float> sr_resize_linear(const std::vector<float>& plane, int width, int height, int out_width, int out_height) {
  const Axis x = axis(width, out_width, 2), y = axis(height, out_height, 2);
  std::vector<float> out(size_t(out_width) * out_height);
  parallel_rows(out_height, [&](int from, int to) {
    for (int dy = from; dy < to; ++dy) {
      const int y0 = std::clamp(y.first[size_t(dy)], 0, height - 1), y1 = std::clamp(y.first[size_t(dy)] + 1, 0, height - 1);
      const float b0 = y.weights[size_t(dy) * 2], b1 = y.weights[size_t(dy) * 2 + 1];
      for (int dx = 0; dx < out_width; ++dx) {
        const int x0 = std::clamp(x.first[size_t(dx)], 0, width - 1), x1 = std::clamp(x.first[size_t(dx)] + 1, 0, width - 1);
        const float a0 = x.weights[size_t(dx) * 2], a1 = x.weights[size_t(dx) * 2 + 1];
        const float top = plane[size_t(y0) * width + x0] * a0 + plane[size_t(y0) * width + x1] * a1;
        const float bottom = plane[size_t(y1) * width + x0] * a0 + plane[size_t(y1) * width + x1] * a1;
        out[size_t(dy) * out_width + dx] = top * b0 + bottom * b1;
      }
    }
  });
  return out;
}

}  // namespace vc::media
