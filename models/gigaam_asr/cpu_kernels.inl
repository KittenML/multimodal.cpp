// The kernels of cpu_kernels.h, on the 16-lane vector `V` and the tile sizes that the including file defines for its
// instruction set. Nothing here may use a function template of the standard library: the linker could give another
// file this one's copy, with instructions the CPU lacks.
namespace mm_gigaam {
namespace {

inline int least(int a, int b) { return a < b ? a : b; }

// e^x for x in the range of floats (Cephes' polynomial).
inline V exponential(V x) {
  x = minimum(maximum(x, spread(-87.3f)), spread(88.0f));
  const V n = nearest(multiply(x, spread(1.44269504088896341f)));
  V r = multiply_add(n, spread(-0.693359375f), x);
  r = multiply_add(n, spread(2.12194440e-4f), r);
  V p = spread(1.9875691500e-4f);
  p = multiply_add(p, r, spread(1.3981999507e-3f));
  p = multiply_add(p, r, spread(8.3334519073e-3f));
  p = multiply_add(p, r, spread(4.1665795894e-2f));
  p = multiply_add(p, r, spread(1.6666665459e-1f));
  p = multiply_add(p, r, spread(5.0000001201e-1f));
  p = multiply_add(multiply(p, r), r, plus(r, spread(1.f)));
  return times_two_to(p, n);
}
inline V sigmoid(V x) { return divide(spread(1.f), plus(spread(1.f), exponential(minus(spread(0.f), x)))); }
inline V swish(V x, float a, float b, float c, float d) {
  const V inner = multiply_add(x, spread(a), spread(b));
  return multiply_add(inner, sigmoid(inner), multiply_add(x, spread(c), spread(d)));
}
inline V activate(V x, Activation activation) {
  if (activation == Activation::kRelu) return maximum(x, zero());
  if (activation == Activation::kSilu) return multiply(x, sigmoid(x));
  if (activation == Activation::kSwish) return swish(x, 0.683202862739563f, -0.31602001190185547f, -0.012898006476461887f, 0.133248575988922f);
  if (activation == Activation::kSwishFront) return swish(x, 0.639521598815918f, -2.087040662765503f, -0.021007252857089043f, 0.2303316444158554f);
  return x;
}

// The sums of kRows x kPanels x 16 outputs live in registers. They are named one by one: GCC spills arrays of vectors.
#define MM_ROWS(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11)

template <int R, int P>
inline void tile(const float* w, size_t panel, const float* x, size_t x_stride, int depth, float* y, size_t y_stride, bool more) {
#define MM_DECLARE(r) V a##r = zero(), b##r = zero();
#define MM_LOAD(r) if constexpr (R > r) { a##r = load(y + r * y_stride); if constexpr (P > 1) b##r = load(y + r * y_stride + 16); }
#define MM_STEP(r) if constexpr (R > r) { const V v = spread(x[r * x_stride + k]); \
    a##r = multiply_add(v, w0, a##r); if constexpr (P > 1) b##r = multiply_add(v, w1, b##r); }
#define MM_STORE(r) if constexpr (R > r) { store(y + r * y_stride, a##r); if constexpr (P > 1) store(y + r * y_stride + 16, b##r); }
  MM_ROWS(MM_DECLARE)
  if (more) { MM_ROWS(MM_LOAD) }
  for (int k = 0; k < depth; ++k) {
    const V w0 = load(w + k * 16), w1 = P > 1 ? load(w + panel + k * 16) : w0;
    MM_ROWS(MM_STEP)
    (void)w1;
  }
  MM_ROWS(MM_STORE)
#undef MM_DECLARE
#undef MM_LOAD
#undef MM_STEP
#undef MM_STORE
}

template <int R, int P>
inline void tiles(const float* w, size_t panel, const float* x, size_t x_stride, int rows, int depth, float* y, size_t y_stride,
                  bool more) {
  int r = 0;
  for (; r + R <= rows; r += R) {
#ifdef MM_SIX_ROWS
    if constexpr (R == 6 && P == 1) {
      six_rows(w, x + r * x_stride, x_stride, depth, y + r * y_stride, y_stride, more);
      continue;
    }
#endif
    tile<R, P>(w, panel, x + r * x_stride, x_stride, depth, y + r * y_stride, y_stride, more);
  }
  if constexpr (R > 1) {
    if (r < rows) tiles<(R > 6 ? 6 : R > 4 ? 4 : R - 1), P>(w, panel, x + r * x_stride, x_stride, rows - r, depth, y + r * y_stride, y_stride, more);
  }
}

#if defined(MM_BF16_PRODUCTS) || defined(MM_BF16_MATRICES)
// BF16 has fewer bits than F16: F16 weights, like F32 ones, are multiplied in F32.
inline bool in_bf16(WeightType type) { return type == WeightType::kBf16 || type == WeightType::kQ8; }
#endif

#ifdef MM_BF16_PRODUCTS
template <int R, int P>
inline void pair_tile(const uint8_t* w, size_t panel, const uint16_t* x, size_t x_stride, int depth, float* y, size_t y_stride,
                      bool more) {
#define MM_DECLARE(r) V a##r = zero(), b##r = zero();
#define MM_LOAD(r) if constexpr (R > r) { a##r = load(y + r * y_stride); if constexpr (P > 1) b##r = load(y + r * y_stride + 16); }
#define MM_STEP(r) if constexpr (R > r) { int32_t two; memcpy(&two, x + r * x_stride + k, 4); \
    const auto v = (__m512bh)_mm512_set1_epi32(two); \
    a##r = _mm512_dpbf16_ps(a##r, v, w0); if constexpr (P > 1) b##r = _mm512_dpbf16_ps(b##r, v, w1); }
#define MM_STORE(r) if constexpr (R > r) { store(y + r * y_stride, a##r); if constexpr (P > 1) store(y + r * y_stride + 16, b##r); }
  MM_ROWS(MM_DECLARE)
  if (more) { MM_ROWS(MM_LOAD) }
  for (int k = 0; k < depth; k += 2) {
    const auto w0 = (__m512bh)_mm512_loadu_si512(w + k * 32), w1 = P > 1 ? (__m512bh)_mm512_loadu_si512(w + panel + k * 32) : w0;
    MM_ROWS(MM_STEP)
    (void)w1;
  }
  MM_ROWS(MM_STORE)
#undef MM_DECLARE
#undef MM_LOAD
#undef MM_STEP
#undef MM_STORE
}

template <int R, int P>
inline void pair_tiles(const uint8_t* w, size_t panel, const uint16_t* x, size_t x_stride, int rows, int depth, float* y,
                       size_t y_stride, bool more) {
  int r = 0;
  for (; r + R <= rows; r += R) pair_tile<R, P>(w, panel, x + r * x_stride, x_stride, depth, y + r * y_stride, y_stride, more);
  if constexpr (R > 1) {
    if (r < rows) pair_tiles<(R > 6 ? 6 : R > 4 ? 4 : R - 1), P>(w, panel, x + r * x_stride, x_stride, rows - r, depth, y + r * y_stride, y_stride, more);
  }
}
#endif

// One row: enough panels at once to keep the processor busy while a sum waits for its last addition.
template <int P>
inline void row_tile(const float* w, size_t panel, const float* x, int depth, float* y) {
#define MM_DECLARE(p) V a##p = zero();
#define MM_STEP(p) if constexpr (P > p) a##p = multiply_add(v, load(w + p * panel + k * 16), a##p);
#define MM_STORE(p) if constexpr (P > p) store(y + p * 16, a##p);
  MM_ROWS(MM_DECLARE)
  for (int k = 0; k < depth; ++k) {
    const V v = spread(x[k]);
    MM_ROWS(MM_STEP)
  }
  MM_ROWS(MM_STORE)
#undef MM_DECLARE
#undef MM_STEP
#undef MM_STORE
}

template <int P>
void panels(const Matrix& w, const Slice& slice, int first, const float* x, size_t x_stride, int rows, float* y, size_t y_stride,
            bool bias, Activation activation, const uint16_t* pairs, [[maybe_unused]] size_t pair_stride, float* expanded) {
  const uint8_t* data = w.data + first * w.panel_bytes();
  const int block = kExpanded / (P * 16 * (pairs ? 2 : 4));  // depth of the weights that stay in L1
  for (int done = 0; done < slice.depths; done += block) {
    const int depth = least(block, slice.depths - done), k = slice.depth + done;
    const bool more = done > 0;
    if (!pairs) {
      const float* at = reinterpret_cast<const float*>(data) + k * 16;
      size_t apart = w.panel_bytes() / 4;
      if (w.type != WeightType::kF32) {
        for (int p = 0; p < P; ++p) {
          const uint8_t* from = data + p * w.panel_bytes();
          float* to = expanded + p * depth * 16;
          if (w.type == WeightType::kF16) {
            for (int i = 0; i < depth; ++i) store(to + i * 16, load_f16(from + (k + i) * 32));
          } else if (w.type == WeightType::kBf16) {
            for (int i = 0; i < depth; i += 2) load_bf16_pairs(from + (k + i) * 32, to + i * 16, to + i * 16 + 16);
          } else {
            for (int i = 0; i < depth; i += 32) {
              const uint8_t* values = from + (k + i) / 32 * 544;
              const V scale = load_f16(values);
              for (int j = 0; j < 32; ++j) store(to + (i + j) * 16, multiply(load_i8(values + 32 + j * 16), scale));
            }
          }
        }
        at = expanded;
        apart = static_cast<size_t>(depth) * 16;
      }
      tiles<kTileRows, P>(at, apart, x + done, x_stride, rows, depth, y, y_stride, more);
    }
#ifdef MM_BF16_PRODUCTS
    else {
      const uint8_t* at = data + k * 32;
      size_t apart = w.panel_bytes();
      if (w.type != WeightType::kBf16) {
        auto* to = reinterpret_cast<uint8_t*>(expanded);
        const auto put = [&](V even, V odd) {
          const __m512i low = _mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(even));
          const __m512i high = _mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(odd));
          _mm512_storeu_si512(to, _mm512_or_si512(low, _mm512_slli_epi32(high, 16)));
          to += 64;
        };
        for (int p = 0; p < P; ++p) {
          const uint8_t* from = data + p * w.panel_bytes();
          for (int i = k; i < k + depth; i += 32) {
            const uint8_t* values = from + i / 32 * 544;
            const V scale = load_f16(values);
            for (int j = 32; j < 544; j += 32) put(multiply(load_i8(values + j), scale), multiply(load_i8(values + j + 16), scale));
          }
        }
        at = reinterpret_cast<const uint8_t*>(expanded);
        apart = static_cast<size_t>(depth) * 32;
      }
      pair_tiles<kTileRows, P>(at, apart, pairs + done, pair_stride, rows, depth, y, y_stride, more);
    }
#elif defined(MM_BF16_MATRICES)
    else {
      auto* to = reinterpret_cast<uint8_t*>(expanded);
      expand_fours(w.type, data, k, depth, to);
      multiply_fours(to, pairs + 2 * done, pair_stride, rows, depth, y, y_stride, more);
    }
#endif
  }
  if (!bias) return;
  for (int r = 0; r < rows; ++r) {
    for (int p = 0; p < P; ++p) {
      float* at = y + r * y_stride + p * 16;
      store(at, activate(plus(load(at), load(w.bias + (first + p) * 16)), activation));
    }
  }
}

void product(const Matrix& w, const Slice& slice, const float* x, size_t x_stride, int rows, float* y, size_t y_stride, bool bias,
             Activation activation, void* scratch) {
  auto* expanded = static_cast<float*>(scratch);
  uint16_t* pairs = nullptr;
  size_t pair_stride = 0;
#ifdef MM_BF16_PRODUCTS
  if (in_bf16(w.type)) {
    pairs = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + kExpanded);
    pair_stride = static_cast<size_t>(slice.depths) + 32;
    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < slice.depths; k += 32) {
        const float* from = x + r * x_stride + k;
        _mm512_storeu_si512(pairs + r * pair_stride + k, (__m512i)_mm512_cvtne2ps_pbh(load(from + 16), load(from)));
      }
    }
  }
#elif defined(MM_BF16_MATRICES)
  if (in_bf16(w.type)) {
    pairs = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + kExpanded);
    pair_stride = static_cast<size_t>(slice.depths) + 32;
    lay_fours(x, x_stride, rows, slice.depths, pairs, pair_stride);
  }
#endif
  const int end = slice.panel + slice.panels;
  int p = slice.panel;
  if (rows == 1 && w.type == WeightType::kF32 && activation == Activation::kNone) {
    const size_t panel = w.panel_bytes() / 4;
    for (; p + kTileRows <= end; p += kTileRows, y += kTileRows * 16) {
      row_tile<kTileRows>(reinterpret_cast<const float*>(w.data) + p * panel + slice.depth * 16, panel, x, slice.depths, y);
      for (int i = 0; bias && i < kTileRows * 16; i += 16) store(y + i, plus(load(y + i), load(w.bias + p * 16 + i)));
    }
  }
  for (; p + kTilePanels <= end; p += kTilePanels, y += kTilePanels * 16) {
    panels<kTilePanels>(w, slice, p, x, x_stride, rows, y, y_stride, bias, activation, pairs, pair_stride, expanded);
  }
  for (; p < end; ++p, y += 16) {
    panels<1>(w, slice, p, x, x_stride, rows, y, y_stride, bias, activation, pairs, pair_stride, expanded);
  }
}

// Subtracts the mean of a row and returns what divides it by its standard deviation.
inline float centre(const float* x, int width, V* mean) {
  V sum = zero();
  for (int i = 0; i < width; i += 16) sum = plus(sum, load(x + i));
  const float average = total(sum) / static_cast<float>(width);
  *mean = spread(average);
  V squares = zero();
  for (int i = 0; i < width; i += 16) {
    const V d = minus(load(x + i), *mean);
    squares = multiply_add(d, d, squares);
  }
  return 1.0f / square_root(total(squares) / static_cast<float>(width) + 1e-5f);
}

void norm(const float* x, size_t x_stride, int rows, int width, const float* gain, const float* bias, float* y, size_t y_stride,
          Activation activation) {
  for (int r = 0; r < rows; ++r, x += x_stride, y += y_stride) {
    V mean;
    const V scale = spread(centre(x, width, &mean));
    for (int i = 0; i < width; i += 16) {
      const V v = multiply_add(multiply(minus(load(x + i), mean), scale), load(gain + i), load(bias + i));
      store(y + i, activate(v, activation));
    }
  }
}

void rms(const float* x, size_t x_stride, const float* other, size_t other_stride, float share, int rows, int width, float eps,
         const float* gain, const float* bias, float* y, size_t y_stride) {
  const V part = spread(share);
  for (int r = 0; r < rows; ++r, x += x_stride, y += y_stride) {
    const float* from = x;
    if (other) {
      const float* to = other + r * other_stride;
      for (int i = 0; i < width; i += 16) store(y + i, multiply_add(minus(load(to + i), load(x + i)), part, load(x + i)));
      from = y;
    }
    V squares = zero();
    for (int i = 0; i < width; i += 16) squares = multiply_add(load(from + i), load(from + i), squares);
    const V scale = spread(1.0f / square_root(total(squares) / static_cast<float>(width) + eps));
    for (int i = 0; i < width; i += 16) {
      const V v = multiply(multiply(load(from + i), scale), load(gain + i));
      store(y + i, bias ? plus(v, load(bias + i)) : v);
    }
  }
}

void add(float* x, size_t x_stride, int rows, int width, const float* const* parts, int count, size_t y_stride, const float* bias,
         float scale) {
  const V s = spread(scale);
  for (int r = 0; r < rows; ++r, x += x_stride) {
    for (int i = 0; i < width; i += 16) {
      V sum = bias ? load(bias + i) : zero();
      for (int p = 0; p < count; ++p) sum = plus(sum, load(parts[p] + r * y_stride + i));
      store(x + i, multiply_add(sum, s, load(x + i)));
    }
  }
}

void gate(const float* a, size_t a_stride, const float* b, size_t b_stride, int rows, int width, float* y, size_t y_stride,
          Activation activation) {
  for (int r = 0; r < rows; ++r, a += a_stride, b += b_stride, y += y_stride) {
    for (int i = 0; i < width; i += 16) store(y + i, activate(multiply(load(a + i), sigmoid(load(b + i))), activation));
  }
}

void rotate(const float* x, size_t x_stride, int rows, int heads, int head, const float* table, float* y,
            size_t y_stride) {
  const int half = head / 2;
  for (int r = 0; r < rows; ++r, x += x_stride, y += y_stride, table += head) {
    for (int h = 0; h < heads; ++h) {
      const float *a = x + h * head, *b = a + half, *cosine = table, *sine = table + half;
      float *to_a = y + h * head, *to_b = to_a + half;
      for (int i = 0; i < half; ++i) {
        const float p = a[i] * cosine[i] - b[i] * sine[i], q = b[i] * cosine[i] + a[i] * sine[i];
        to_a[i] = p;
        to_b[i] = q;
      }
    }
  }
}

void depthwise(const float* x, size_t x_stride, int rows, int width, int kernel, const float* w, size_t w_stride,
               const float* bias, float* y, size_t y_stride) {
  for (int r = 0; r < rows; ++r, x += x_stride, y += y_stride) {
    for (int i = 0; i < width; i += 16) {
      V sum = load(bias + i);
      for (int k = 0; k < kernel; ++k) sum = multiply_add(load(x + k * x_stride + i), load(w + k * w_stride + i), sum);
      store(y + i, sum);
    }
  }
}

// Keys as [frames / 16][head][16], scaled; after them the values as [head / 16][frames][16].
void lay_out(const float* k, const float* v, size_t stride, int first, int rows, int frames, int head, float scale, float* laid) {
  const int end = first + rows, wide = padded_width(frames);
  for (int t = first; k && t < (end == frames ? wide : end); ++t) {
    float* to = laid + static_cast<size_t>(t / 16) * 16 * head + t % 16;
    if (t < frames) {
      const float* from = k + (t - first) * stride;
      for (int i = 0; i < head; ++i) to[i * 16] = from[i] * scale;
    } else {
      for (int i = 0; i < head; ++i) to[i * 16] = 0;
    }
  }
  float* values = laid + static_cast<size_t>(wide) * head;
  for (int p = 0; v && p < head / 16; ++p) {
    float* to = values + (static_cast<size_t>(p) * frames + first) * 16;
    for (int t = 0; t < rows; ++t) store(to + t * 16, load(v + t * stride + p * 16));
  }
}

void attend(const float* q, size_t stride, int queries, const float* laid, int frames, const Seen* seen, int head, float* y,
            size_t y_stride, float* scores) {
  const int wide = padded_width(frames), count = wide / 16, value_panels = head / 16;
  const float *keys = laid, *values = laid + static_cast<size_t>(wide) * head;
  for (int first = 0; first < queries; first += kTileRows) {
    const int rows = least(kTileRows, queries - first);
    const float* asking = q + first * stride;
    int p = 0;
    for (; p + kTilePanels <= count; p += kTilePanels) {
      tiles<kTileRows, kTilePanels>(keys + static_cast<size_t>(p) * 16 * head, static_cast<size_t>(16) * head, asking, stride, rows,
                                    head, scores + p * 16, wide, false);
    }
    for (; p < count; ++p) {
      tiles<kTileRows, 1>(keys + static_cast<size_t>(p) * 16 * head, 0, asking, stride, rows, head, scores + p * 16, wide, false);
    }
    for (int r = 0; r < rows; ++r) {
      float* row = scores + static_cast<size_t>(r) * wide;
      const Seen all{0, frames}, here = seen ? seen[first + r] : all;
      for (int t = 0; t < here.first; ++t) row[t] = -1e30f;
      for (int t = here.end; t < wide; ++t) row[t] = -1e30f;
      V most = load(row);
      for (int t = 16; t < wide; t += 16) most = maximum(most, load(row + t));
      const V top = spread(largest(most));
      V sum = zero();
      for (int t = 0; t < wide; t += 16) {
        const V e = exponential(minus(load(row + t), top));
        store(row + t, e);
        sum = plus(sum, e);
      }
      const V share = spread(1.0f / total(sum));
      for (int t = 0; t < wide; t += 16) store(row + t, multiply(load(row + t), share));
    }
    p = 0;
    for (; p + kTilePanels <= value_panels; p += kTilePanels) {
      tiles<kTileRows, kTilePanels>(values + static_cast<size_t>(p) * frames * 16, static_cast<size_t>(frames) * 16, scores, wide,
                                    rows, frames, y + first * y_stride + p * 16, y_stride, false);
    }
    for (; p < value_panels; ++p) {
      tiles<kTileRows, 1>(values + static_cast<size_t>(p) * frames * 16, 0, scores, wide, rows, frames,
                          y + first * y_stride + p * 16, y_stride, false);
    }
  }
}

void lstm(const float* a, const float* b, int width, const float* cell, float* next_cell, float* hidden) {
  const V one = spread(1.f), two = spread(2.f);
  const auto tanh = [&](V x) { return minus(multiply(two, sigmoid(plus(x, x))), one); };
  for (int i = 0; i < width; i += 16) {
    const auto gate = [&](int g) { return plus(load(a + g * width + i), load(b + g * width + i)); };
    const V next = multiply_add(sigmoid(gate(1)), load(cell + i), multiply(sigmoid(gate(0)), tanh(gate(2))));
    store(next_cell + i, next);
    store(hidden + i, multiply(sigmoid(gate(3)), tanh(next)));
  }
}

void shifted_relu(const float* x, size_t x_stride, const float* shift, int rows, int width, float* y, size_t y_stride) {
  for (int r = 0; r < rows; ++r, x += x_stride, y += y_stride) {
    for (int i = 0; i < width; i += 16) store(y + i, maximum(plus(load(x + i), load(shift + i)), zero()));
  }
}

int best(const float* x, const float* shift, int width) {
  V top = plus(load(x), load(shift));
  for (int i = 16; i < width; i += 16) top = maximum(top, plus(load(x + i), load(shift + i)));
  const float most = largest(top);
  for (int i = width - 1; i > 0; --i) {
    if (x[i] + shift[i] == most) return i;
  }
  return 0;
}

void widen(const uint8_t* half, size_t n, float* to) {
  size_t i = 0;
  for (; i + 16 <= n; i += 16) store(to + i, load_f16(half + 2 * i));
  if (i == n) return;
  uint8_t rest[32] = {};
  float wide[16];
  for (size_t k = 0; k < 2 * (n - i); ++k) rest[k] = half[2 * i + k];
  store(wide, load_f16(rest));
  for (size_t k = 0; k < n - i; ++k) to[i + k] = wide[k];
}

constexpr Kernels kKernels{product, norm, rms, add, gate, rotate, depthwise, lay_out, attend, lstm, shifted_relu, best, widen};

}  // namespace
