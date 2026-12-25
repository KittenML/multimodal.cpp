#include "cpu_encoder.h"

#include "vc/platform.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace mm_gigaam {

#if defined(__x86_64__) || defined(_M_X64)
extern const Kernels kPlain, kAvx2, kAvx512, kAvx512Bf16;
#elif defined(__aarch64__) || defined(_M_ARM64)
extern const Kernels kNeon;
#ifdef __linux__  // and Android
extern const Kernels kNeonBf16;
#endif
#ifdef MM_GIGAAM_ACCELERATE
extern const Kernels kAccelerate;
#endif
#else
extern const Kernels kPlain;
#endif

const Kernels* cpu_kernels(int index) {
#if defined(__x86_64__) || defined(_M_X64)
  const vc::CpuFeatures& cpu = vc::cpu_features();
  if (cpu.avx512bf16 && cpu.avx512bw && index-- == 0) return &kAvx512Bf16;
  if (cpu.avx512f && cpu.avx512bw && index-- == 0) return &kAvx512;
  if (cpu.avx2 && cpu.fma && cpu.f16c && index-- == 0) return &kAvx2;
  return index == 0 ? &kPlain : nullptr;
#elif defined(__aarch64__) || defined(_M_ARM64)
#ifdef MM_GIGAAM_ACCELERATE
  if (index-- == 0) return &kAccelerate;
#endif
#ifdef __linux__
  if (vc::cpu_features().bf16 && index-- == 0) return &kNeonBf16;
#endif
  return index == 0 ? &kNeon : nullptr;
#else
  return index == 0 ? &kPlain : nullptr;
#endif
}

namespace {

constexpr size_t kHuge = size_t{2} << 20;
constexpr size_t kRelease = size_t{1} << 20;

// Rows [16 * panel, + 16) of a pack's matrix in the order Matrix describes. step: the values from one depth of the panel to
// the next, 16 unless the matrix is kept whole. widen: null, or what widens the pack's F16 to the matrix's F32.
void arrange(const uint8_t* from, const Matrix& m, int panel, uint8_t* to, size_t step, decltype(Kernels::widen) widen) {
  const int first = panel * kPanel, rows = std::min(kPanel, m.outputs - first), depth = m.depth;
  if (widen) {
    const uint16_t* rows_at = reinterpret_cast<const uint16_t*>(from) + static_cast<size_t>(first) * depth;
    uint16_t block[kPanel][kPanel] = {};
    for (int k = 0; k < depth; k += kPanel) {
      const int depths = std::min(kPanel, depth - k);
      for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < depths; ++i) block[i][r] = rows_at[static_cast<size_t>(r) * depth + k + i];
      }
      for (int i = 0; i < depths; ++i) {
        widen(reinterpret_cast<const uint8_t*>(block[i]), kPanel, reinterpret_cast<float*>(to) + (k + i) * step);
      }
    }
    return;
  }
  if (rows < kPanel && step == kPanel) std::memset(to, 0, m.panel_bytes());
  if (rows < kPanel && step != kPanel) {
    for (int k = 0; k < depth; ++k) std::memset(to + k * step * sizeof(float), 0, kPanel * sizeof(float));
  }
  if (m.type == WeightType::kQ8) {  // GGUF: {F16 scale, int8[32]} a block
    const size_t row_bytes = static_cast<size_t>(depth) / 32 * 34;
    for (int r = 0; r < rows; ++r) {
      const uint8_t* block = from + (first + r) * row_bytes;
      for (int b = 0; b < depth / 32; ++b, block += 34) {
        uint8_t* target = to + b * 544;
        std::memcpy(target + 2 * r, block, 2);
        for (int k = 0; k < 32; ++k) target[32 + k * 16 + r] = block[2 + k];
      }
    }
    return;
  }
  const auto transpose = [&](auto element, bool pairs) {
    using T = decltype(element);
    const T* rows_at = reinterpret_cast<const T*>(from) + static_cast<size_t>(first) * depth;
    T* out = reinterpret_cast<T*>(to);
    for (int k = 0; k < depth; k += 16) {  // in blocks, so that the rows' cache lines are read once
      const int end = std::min(k + 16, depth);
      for (int r = 0; r < rows; ++r) {
        const T* row = rows_at + static_cast<size_t>(r) * depth;
        if (pairs) {
          for (int i = k; i < end; ++i) out[(i / 2 * 16 + r) * 2 + i % 2] = row[i];
        } else {
          for (int i = k; i < end; ++i) out[i * step + r] = row[i];
        }
      }
    }
  };
  if (m.type == WeightType::kF32) transpose(uint32_t{}, false);
  else transpose(uint16_t{}, m.type == WeightType::kBf16);
}

WeightType weight_type(ggml_type type) {
  switch (type) {
    case GGML_TYPE_F32: return WeightType::kF32;
    case GGML_TYPE_F16: return WeightType::kF16;
    case GGML_TYPE_BF16: return WeightType::kBf16;
    case GGML_TYPE_Q8_0: return WeightType::kQ8;
    default: Pack::fail(std::string("weights of type ") + ggml_type_name(type) + " do not run on this CPU");
  }
}

}  // namespace

void CpuEncoder::FreeHuge::operator()(uint8_t* p) const { ::operator delete(p, std::align_val_t{kHuge}); }
void CpuEncoder::FreeLines::operator()(float* p) const { ::operator delete(p, std::align_val_t{64}); }
CpuEncoder::Buffer CpuEncoder::buffer(size_t floats) {
  return Buffer(static_cast<float*>(::operator new(floats * sizeof(float), std::align_val_t{64})));
}

const float* CpuEncoder::Loader::keep(const float* from, size_t n) {
  encoder_.vectors_.push_back(std::make_unique<float[]>((n + kPanel - 1) / kPanel * kPanel));
  std::copy_n(from, n, encoder_.vectors_.back().get());
  return encoder_.vectors_.back().get();
}

const float* CpuEncoder::Loader::vector(const std::string& name, int n) { return keep(pack_.floats(name, n), n); }

void CpuEncoder::Loader::move(const uint8_t* from, size_t bytes, Matrix* to, bool mapped, bool half) {
  moves_.push_back({from, bytes, to, total_, mapped, half});
  total_ += to->panels() * to->panel_bytes();
}

void CpuEncoder::Loader::matrix(const std::string& name, int in, int out, Matrix* to) {
  const ggml_tensor* t = pack_.find(name, true, in, out);
  *to = {nullptr, nullptr, out, in, weight_type(Pack::type(t))};
  move(pack_.bytes(t), ggml_nbytes(t), to, true, t->type != Pack::type(t));
}

void CpuEncoder::Loader::linear(const std::string& name, int in, int out, Matrix* to) {
  matrix(name + ".weight", in, out, to);
  to->bias = vector(name + ".bias", out);
}

void CpuEncoder::Loader::convolution(const std::string& name, int in, int out, Matrix* to) {
  const float* from = pack_.floats(name + ".weight", 3, 3, in, out);
  std::vector<float> rows(static_cast<size_t>(out) * in * 9);
  for (int o = 0; o < out; ++o) {
    for (int i = 0; i < in; ++i) {
      for (int k = 0; k < 9; ++k) rows[(o * 9 + k) * in + i] = from[(o * in + i) * 9 + k];
    }
  }
  own_.push_back(std::move(rows));
  *to = {nullptr, vector(name + ".bias", out), out, 9 * in, WeightType::kF32};
  move(reinterpret_cast<const uint8_t*>(own_.back().data()), 0, to, false, false);
}

void CpuEncoder::Loader::load() {
  auto& weights = encoder_.weights_;
  weights.reset(static_cast<uint8_t*>(::operator new(total_, std::align_val_t{kHuge})));
#ifdef __linux__
  ::madvise(weights.get(), total_, MADV_HUGEPAGE);
#endif
  std::atomic<size_t> next{0};
  Team::Session(encoder_.team_).run([&](int) {
    for (size_t i; (i = next.fetch_add(1)) < moves_.size();) {
      const Move& move = moves_[i];
      const int panels = move.matrix->panels();
      const bool whole = encoder_.kernels_.whole_f32 && move.matrix->type == WeightType::kF32;
      const size_t step = whole ? static_cast<size_t>(panels) * kPanel : kPanel;
      const size_t apart = whole ? kPanel * sizeof(float) : move.matrix->panel_bytes();  // from one panel to the next
      for (size_t p = 0, released = 0; p < static_cast<size_t>(panels); ++p) {
        arrange(move.from, *move.matrix, static_cast<int>(p), weights.get() + move.at + p * apart, step,
                move.half ? encoder_.kernels_.widen : nullptr);
        // The rows of the file that are done leave memory as soon as there are a few pages of them.
        const size_t done = move.bytes / panels * (p + 1);
        if (move.mapped && done - released >= kRelease) {
          pack_.release(move.from + released, done - released);
          released = done;
        }
      }
      move.matrix->data = weights.get() + move.at;
      move.matrix->whole = whole;
      if (move.mapped) pack_.release(move.from, move.bytes);
    }
  });
}

size_t CpuEncoder::feed_forward_scratch(int width, int hidden) const {
  const int most = share_most(hidden / 32) * 32;
  return kChunk * static_cast<size_t>(most) + product_scratch(std::max(width, most));
}

void CpuEncoder::multiply(Team::Session& session, const Matrix& w, const float* x, size_t x_stride, int rows, float* y,
                          size_t y_stride, Activation activation) {
  session.run([&](int t) {
    const auto [first, count] = share((w.panels() + 1) / 2, t);  // two panels together are the kernels' fastest
    const int panel = 2 * first, panels = std::min(2 * count, w.panels() - panel);
    if (panels <= 0) return;
    float* own = scratch_[t].get();
    in_chunks(rows, [&](size_t from, int n) {
      kernels_.product(w, {panel, panels, 0, w.depth}, x + from * x_stride, x_stride, n, y + from * y_stride + panel * kPanel,
                       y_stride, w.bias != nullptr, activation, own);
    });
  });
}

void CpuEncoder::multiply_add(Team::Session& session, const Matrix& w, const float* x, size_t x_stride, int rows, float* y,
                              size_t y_stride) {
  session.run([&](int t) {
    const auto [first, count] = share((w.panels() + 1) / 2, t);
    const int panel = 2 * first, panels = std::min(2 * count, w.panels() - panel), width = panels * kPanel;
    if (panels <= 0) return;
    float *part = scratch_[t].get(), *own = part + kChunk * static_cast<size_t>(width);
    in_chunks(rows, [&](size_t from, int n) {
      kernels_.product(w, {panel, panels, 0, w.depth}, x + from * x_stride, x_stride, n, part, width, w.bias != nullptr,
                       Activation::kNone, own);
      const float* parts = part;
      kernels_.add(y + from * y_stride + panel * kPanel, y_stride, n, width, &parts, 1, width, nullptr, 1.f);
    });
  });
}

void CpuEncoder::feed_forward(Team::Session& session, const FeedForward& ffn, const float* x, float* y, int rows,
                              Activation activation, float scale) {
  const size_t in = ffn.up.depth, width = ffn.down.outputs;
  for (int block = 0; block < rows; block += kBlock) {
    const int rows_here = std::min(kBlock, rows - block);
    session.run([&](int t) {
      // The thread computes some of the hidden values, and what those add to every output.
      const auto [first, count] = share(ffn.up.outputs / 32, t);
      auto& part = parts_[t];
      if (count == 0) {
        std::fill_n(part.get(), rows_here * width, 0.f);
        return;
      }
      const size_t hidden = static_cast<size_t>(count) * 32;
      float* up = scratch_[t].get();
      float* own = up + kChunk * hidden;
      in_chunks(rows_here, [&](size_t from, int n) {
        kernels_.product(ffn.up, {2 * first, 2 * count, 0, ffn.up.depth}, x + (block + from) * in, in, n, up, hidden, true,
                         activation, own);
        kernels_.product(ffn.down, {0, ffn.down.panels(), 32 * first, 32 * count}, up, hidden, n, part.get() + from * width, width,
                         false, Activation::kNone, own);
      });
    });
    session.run([&](int t) {
      const auto [first, n] = share(rows_here, t);
      std::vector<const float*> parts;
      for (const auto& part : parts_) parts.push_back(part.get() + first * width);
      kernels_.add(y + (block + first) * width, width, n, ffn.down.outputs, parts.data(), static_cast<int>(parts.size()), width,
                   ffn.down.bias, scale);
    });
  }
}

void CpuEncoder::finish(Team::Session& session, const float* x, int width, int frames, float* room, void* const* out) {
  for (size_t h = 0; h < heads_.size(); ++h) {
    if (!out[h]) continue;
    const Head& head = heads_[h];
    if (head.kind == Head::Kind::kJoint) {
      multiply(session, ends_[h], x, width, frames, static_cast<float*>(out[h]), head.outputs, Activation::kNone);
      continue;
    }
    const size_t stride = padded_width(head.outputs);  // smaller than the width
    multiply(session, ends_[h], x, width, frames, room, stride, Activation::kNone);
    for (int t = 0; t < frames; ++t) {
      const float* scores = room + t * stride;
      if (head.kind == Head::Kind::kLabels) {
        static_cast<int32_t*>(out[h])[t] = static_cast<int32_t>(std::max_element(scores, scores + head.outputs) - scores);
      } else {
        static_cast<float*>(out[h])[t] = 1.f / (1.f + std::exp(-scores[0]));
      }
    }
  }
}

}  // namespace mm_gigaam
