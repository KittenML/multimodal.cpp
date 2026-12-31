// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/fbank.rs and src/vad.rs).
#include "audio.h"

#include "host.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace tinyasr {
namespace {

constexpr int kLen = 400, kShift = 160, kFft = 512, kHalf = kFft / 2;

struct Tables {
  float window[kLen];
  struct Mel {
    int first;
    std::vector<float> w;
  } mel[kBins];
  float cs[kHalf], sn[kHalf];

  Tables() {
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < kLen; ++i) window[i] = static_cast<float>(std::pow(0.5 - 0.5 * std::cos(2.0 * pi * i / (kLen - 1)), 0.85));
    const auto scale = [](double f) { return 1127.0 * std::log(1.0 + f / 700.0); };
    const double lo = scale(20.0), delta = (scale(7600.0) - lo) / (kBins + 1);
    for (int b = 0; b < kBins; ++b) {
      const double l = lo + b * delta, c = lo + (b + 1) * delta, r = lo + (b + 2) * delta;
      mel[b].first = -1;
      for (int i = 0; i < kHalf; ++i) {
        const double m = scale(i * 16000.0 / kFft);
        if (m > l && m < r) {
          if (mel[b].first < 0) mel[b].first = i;
          mel[b].w.push_back(static_cast<float>(m <= c ? (m - l) / (c - l) : (r - m) / (r - c)));
        }
      }
      if (mel[b].first < 0) mel[b].first = 0;
    }
    for (int k = 0; k < kHalf; ++k) {
      const double a = -2.0 * pi * k / kFft;
      cs[k] = static_cast<float>(std::cos(a));
      sn[k] = static_cast<float>(std::sin(a));
    }
  }

  // In-place radix-2 FFT of length 256, with every other twiddle of the 512-point table.
  void fft(float* re, float* im) const {
    int j = 0;
    for (int i = 1; i < kHalf; ++i) {
      int bit = kHalf >> 1;
      while (j & bit) {
        j ^= bit;
        bit >>= 1;
      }
      j |= bit;
      if (i < j) {
        std::swap(re[i], re[j]);
        std::swap(im[i], im[j]);
      }
    }
    for (int len = 2; len <= kHalf; len <<= 1) {
      const int step = kFft / len;
      for (int s = 0; s < kHalf; s += len) {
        for (int k = 0; k < len / 2; ++k) {
          const float c = cs[k * step], d = sn[k * step];
          const int a = s + k, b = s + k + len / 2;
          const float xr = re[b] * c - im[b] * d, xi = re[b] * d + im[b] * c;
          re[b] = re[a] - xr;
          im[b] = im[a] - xi;
          re[a] += xr;
          im[a] += xi;
        }
      }
    }
  }

  void frame(const float* x, size_t len, size_t off, size_t i, float* out) const {
    const int64_t n = static_cast<int64_t>(off + len), start = static_cast<int64_t>(i) * kShift + kShift / 2 - kLen / 2;
    float w[kLen];
    for (int j = 0; j < kLen; ++j) {
      int64_t s = start + j;
      while (s < 0 || s >= n) s = s < 0 ? -s - 1 : 2 * n - 1 - s;
      w[j] = x[s - static_cast<int64_t>(off)];
    }
    float sum = 0;
    for (const float v : w) sum += v;
    const float mean = sum / kLen;
    for (float& v : w) v -= mean;
    for (int j = kLen - 1; j > 0; --j) w[j] -= 0.97f * w[j - 1];
    w[0] -= 0.97f * w[0];
    // Real 512-point FFT through a 256-point complex one: even samples in re, odd in im.
    float re[kHalf] = {}, im[kHalf] = {};
    for (int k = 0; k < kLen / 2; ++k) {
      re[k] = w[2 * k] * window[2 * k];
      im[k] = w[2 * k + 1] * window[2 * k + 1];
    }
    fft(re, im);
    float pow[kHalf];
    const float x0 = re[0] + im[0];
    pow[0] = x0 * x0;
    for (int k = 1; k < kHalf / 2; ++k) {
      const int nk = kHalf - k;
      const float zr = re[k], zi = im[k], znr = re[nk], zni = im[nk];
      const float er = 0.5f * (zr + znr), ei = 0.5f * (zi - zni), orr = 0.5f * (zi + zni), oi = 0.5f * (znr - zr);
      const float c = cs[k], s = sn[k], tr = orr * c - oi * s, ti = orr * s + oi * c;
      const float ar = er + tr, ai = ei + ti, br = er - tr, bi = ti - ei;
      pow[k] = ar * ar + ai * ai;
      pow[nk] = br * br + bi * bi;
    }
    pow[kHalf / 2] = re[kHalf / 2] * re[kHalf / 2] + im[kHalf / 2] * im[kHalf / 2];
    for (int b = 0; b < kBins; ++b) {
      float e = 0;
      for (size_t j = 0; j < mel[b].w.size(); ++j) e += mel[b].w[j] * pow[mel[b].first + j];
      out[b] = std::log(std::max(e, std::numeric_limits<float>::epsilon()));
    }
  }
};

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

}  // namespace

std::vector<float> fbank(const float* x, size_t len, size_t off, size_t lo, size_t hi) {
  static const Tables tables;
  std::vector<float> out((hi - lo) * kBins);
  for (size_t i = lo; i < hi; ++i) tables.frame(x, len, off, i, out.data() + (i - lo) * kBins);
  return out;
}

float vad_chunk(const VadWeights& w, VadState& st, const float* x) {
  // 64 samples of context, the chunk, and 64 samples mirrored on the right.
  constexpr size_t n = 64 + kVadChunk;
  float a[n + 64];
  std::memcpy(a, st.ctx, sizeof(st.ctx));
  std::memcpy(a + 64, x, kVadChunk * sizeof(float));
  for (size_t i = 0; i < 64; ++i) a[n + i] = a[n - 2 - i];
  std::memcpy(st.ctx, x + kVadChunk - 64, sizeof(st.ctx));
  // STFT magnitudes, frames of 256 every 128: (frames x 129), time major. Four rows at a time through panel_mm.
  int frames = static_cast<int>((n + 64 - 256) / 128 + 1), ch = 129;
  static_assert((64 + kVadChunk + 64 - 256) / 128 + 1 == 4, "the STFT is one panel_mm of four frames");
  float spec[4][panel_rows(258)];
  {
    const float* in[4];
    float* out[4];
    for (int t = 0; t < 4; ++t) in[t] = a + t * 128, out[t] = spec[t];
    panel_mm(w.basis.data(), panel_rows(258) / kPanel, 256, in, 4, out);
  }
  std::vector<float> h(static_cast<size_t>(frames) * ch);
  for (int t = 0; t < frames; ++t) {
    for (int k = 0; k < 129; ++k) h[static_cast<size_t>(t) * 129 + k] = std::sqrt(spec[t][k] * spec[t][k] + spec[t][129 + k] * spec[t][129 + k]);
  }
  constexpr int out_ch[4] = {128, 64, 64, 128}, stride[4] = {1, 2, 2, 1};
  std::vector<float> col, next;
  for (int c = 0; c < 4; ++c) {
    const int out_t = (frames - 1) / stride[c] + 1;
    col.assign(static_cast<size_t>(out_t) * ch * 3, 0.f);  // [channel][tap] rows for a k = 3, pad = 1 convolution
    for (int t = 0; t < out_t; ++t) {
      for (int j = 0; j < 3; ++j) {
        const int src = t * stride[c] + j - 1;
        if (src < 0 || src >= frames) continue;
        for (int i = 0; i < ch; ++i) col[static_cast<size_t>(t) * ch * 3 + i * 3 + j] = h[static_cast<size_t>(src) * ch + i];
      }
    }
    next.resize(static_cast<size_t>(out_t) * out_ch[c]);  // out_ch is a multiple of 16: panel_mm writes whole rows
    for (int t = 0; t < out_t; t += 4) {
      const int m = std::min(4, out_t - t);
      const float* in[4];
      float* out[4];
      for (int j = 0; j < m; ++j) {
        in[j] = col.data() + static_cast<size_t>(t + j) * ch * 3;
        out[j] = next.data() + static_cast<size_t>(t + j) * out_ch[c];
      }
      panel_mm(w.conv_w[c].data(), out_ch[c] / kPanel, static_cast<size_t>(ch) * 3, in, m, out);
    }
    for (size_t i = 0; i < next.size(); ++i) next[i] = std::max(next[i] + w.conv_b[c][i % out_ch[c]], 0.f);
    h.swap(next);
    frames = out_t;
    ch = out_ch[c];
  }
  // One frame of 128 is left: an LSTM cell (gates i, f, g, o).
  float g[512], gh[512];
  {
    const float* in = h.data();
    float* out = g;
    panel_mm(w.w_ih.data(), 512 / kPanel, 128, &in, 1, &out);
    in = st.h;
    out = gh;
    panel_mm(w.w_hh.data(), 512 / kPanel, 128, &in, 1, &out);
  }
  for (int j = 0; j < 512; ++j) g[j] += gh[j] + w.bias[j];
  lstm_cell(g, st.c, st.h, 128);
  float z = w.out_b;
  for (int j = 0; j < 128; ++j) z += std::max(st.h[j], 0.f) * w.out_w[j];
  return sigmoid(z);
}

}  // namespace tinyasr
