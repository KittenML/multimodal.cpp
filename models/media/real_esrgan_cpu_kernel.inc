// The CPU kernels, compiled once per instruction set (real_esrgan_cpu.cc). SR_ISA is 512, 256, 128 (NEON) or 0.
//
// A convolution is Winograd F(4x4, 3x3): 36 products per 4x4 output tile instead of the 144 of a direct convolution.
// Each thread takes a batch of tiles, transforms their 6x6 input patches, does the 36 products as one small matrix
// multiplication each, and transforms back. The transformed activations stay in the L1 and L2 caches.

struct V {
#if SR_ISA == 512
  static constexpr int N = 16;
  __m512 v;
  static V load(const float* p) { return {_mm512_loadu_ps(p)}; }
  static V set1(float x) { return {_mm512_set1_ps(x)}; }
  static V zero() { return {_mm512_setzero_ps()}; }
  void store(float* p) const { _mm512_storeu_ps(p, v); }
  friend V operator+(V a, V b) { return {_mm512_add_ps(a.v, b.v)}; }
  friend V operator-(V a, V b) { return {_mm512_sub_ps(a.v, b.v)}; }
  friend V operator*(V a, V b) { return {_mm512_mul_ps(a.v, b.v)}; }
  static V fma(V a, V b, V c) { return {_mm512_fmadd_ps(a.v, b.v, c.v)}; }
  static V max(V a, V b) { return {_mm512_max_ps(a.v, b.v)}; }
  static V min(V a, V b) { return {_mm512_min_ps(a.v, b.v)}; }
#elif SR_ISA == 256
  static constexpr int N = 8;
  __m256 v;
  static V load(const float* p) { return {_mm256_loadu_ps(p)}; }
  static V set1(float x) { return {_mm256_set1_ps(x)}; }
  static V zero() { return {_mm256_setzero_ps()}; }
  void store(float* p) const { _mm256_storeu_ps(p, v); }
  friend V operator+(V a, V b) { return {_mm256_add_ps(a.v, b.v)}; }
  friend V operator-(V a, V b) { return {_mm256_sub_ps(a.v, b.v)}; }
  friend V operator*(V a, V b) { return {_mm256_mul_ps(a.v, b.v)}; }
  static V fma(V a, V b, V c) { return {_mm256_fmadd_ps(a.v, b.v, c.v)}; }
  static V max(V a, V b) { return {_mm256_max_ps(a.v, b.v)}; }
  static V min(V a, V b) { return {_mm256_min_ps(a.v, b.v)}; }
#elif SR_ISA == 128
  static constexpr int N = 4;
  float32x4_t v;
  static V load(const float* p) { return {vld1q_f32(p)}; }
  static V set1(float x) { return {vdupq_n_f32(x)}; }
  static V zero() { return {vdupq_n_f32(0.0f)}; }
  void store(float* p) const { vst1q_f32(p, v); }
  friend V operator+(V a, V b) { return {vaddq_f32(a.v, b.v)}; }
  friend V operator-(V a, V b) { return {vsubq_f32(a.v, b.v)}; }
  friend V operator*(V a, V b) { return {vmulq_f32(a.v, b.v)}; }
  static V fma(V a, V b, V c) { return {vfmaq_f32(c.v, a.v, b.v)}; }
  static V max(V a, V b) { return {vmaxq_f32(a.v, b.v)}; }
  static V min(V a, V b) { return {vminq_f32(a.v, b.v)}; }
#else
  static constexpr int N = 1;
  float v;
  static V load(const float* p) { return {*p}; }
  static V set1(float x) { return {x}; }
  static V zero() { return {0.0f}; }
  void store(float* p) const { *p = v; }
  friend V operator+(V a, V b) { return {a.v + b.v}; }
  friend V operator-(V a, V b) { return {a.v - b.v}; }
  friend V operator*(V a, V b) { return {a.v * b.v}; }
  static V fma(V a, V b, V c) { return {a.v * b.v + c.v}; }
  static V max(V a, V b) { return {a.v > b.v ? a.v : b.v}; }
  static V min(V a, V b) { return {a.v < b.v ? a.v : b.v}; }
#endif
};

constexpr int NV = 16 / V::N;  // vectors in a block of 16 channels

struct Map {  // one activation tensor [16, width, height, blocks]
  const char* data;
  size_t pixel, row, block;  // bytes
  int width, height;
  explicit Map(const ggml_tensor* t)
      : data(static_cast<const char*>(t->data)), pixel(t->nb[1]), row(t->nb[2]), block(t->nb[3]), width(int(t->ne[1])),
        height(int(t->ne[2])) {}
  float* at(int cb, int y, int x) const {
    return reinterpret_cast<float*>(const_cast<char*>(data) + size_t(cb) * block + size_t(y) * row + size_t(x) * pixel);
  }
};

// The input transform B^T of F(4x4, 3x3), with the points 0, 1, -1, 2, -2 and infinity.
static inline void in1d(const V* x, int in_stride, V* t, int out_stride) {
  const V four = V::set1(4), five = V::set1(5), two = V::set1(2);
  const V x0 = x[0], x1 = x[in_stride], x2 = x[2 * in_stride], x3 = x[3 * in_stride], x4 = x[4 * in_stride],
          x5 = x[5 * in_stride];
  t[0] = four * x0 - five * x2 + x4;
  const V a = x4 - four * x2, b = x3 - four * x1;
  t[out_stride] = a + b;
  t[2 * out_stride] = a - b;
  const V c = x4 - x2, d = two * (x3 - x1);
  t[3 * out_stride] = c + d;
  t[4 * out_stride] = c - d;
  t[5 * out_stride] = four * x1 - five * x3 + x5;
}

// The output transform A^T.
static inline void out1d(const V* m, int in_stride, V* y, int out_stride) {
  const V two = V::set1(2), four = V::set1(4), eight = V::set1(8);
  const V m0 = m[0], m1 = m[in_stride], m2 = m[2 * in_stride], m3 = m[3 * in_stride], m4 = m[4 * in_stride],
          m5 = m[5 * in_stride];
  const V s12 = m1 + m2, d12 = m1 - m2, s34 = m3 + m4, d34 = m3 - m4;
  y[0] = m0 + s12 + s34;
  y[out_stride] = V::fma(two, d34, d12);
  y[2 * out_stride] = V::fma(four, s34, s12);
  y[3 * out_stride] = V::fma(eight, d34, d12) + m5;
}

// out[r][o * N] = sum over k of t[r][k] * w[k][o * N], for R rows and OV vectors held in registers. The OV vectors cover
// whole 16-channel blocks, or all of them lie in one block.
template <int R, int OV>
static void gemm(const float* t, size_t t_stride, const float* w, size_t w_block, int inputs, float* out, size_t out_stride) {
  V acc[R][OV];
  for (int r = 0; r < R; ++r)
    for (int o = 0; o < OV; ++o) acc[r][o] = V::zero();
  for (int k = 0; k < inputs; ++k) {
    V wv[OV];
    for (int o = 0; o < OV; ++o) wv[o] = V::load(w + size_t(o / NV) * w_block + size_t(k) * 16 + size_t(o % NV) * V::N);
#pragma GCC unroll 16
    for (int r = 0; r < R; ++r) {
      const V x = V::set1(t[size_t(r) * t_stride + k]);
#pragma GCC unroll 4
      for (int o = 0; o < OV; ++o) acc[r][o] = V::fma(x, wv[o], acc[r][o]);
    }
  }
  for (int r = 0; r < R; ++r)
    for (int o = 0; o < OV; ++o) acc[r][o].store(out + size_t(r) * out_stride + size_t(o) * V::N);
}

#if SR_ISA == 512
constexpr int kRows = 12;
static void products(const float* t, size_t t_stride, const float* w, size_t w_block, int inputs, float* out,
                     size_t out_stride, int blocks) {
  int done = 0;
  for (; blocks - done >= 3; done += std::min(blocks - done, 4)) {
    // 4 (or 3) blocks by 6 rows: 24 accumulators of the 32 registers
    for (int half = 0; half < 2; ++half) {
      const float* rows = t + size_t(half * 6) * t_stride;
      float* to = out + size_t(half * 6) * out_stride + done * 16;
      if (blocks - done >= 4)
        gemm<6, 4>(rows, t_stride, w + size_t(done) * w_block, w_block, inputs, to, out_stride);
      else
        gemm<6, 3>(rows, t_stride, w + size_t(done) * w_block, w_block, inputs, to, out_stride);
    }
  }
  if (blocks - done == 2) gemm<12, 2>(t, t_stride, w + size_t(done) * w_block, w_block, inputs, out + done * 16, out_stride);
  if (blocks - done == 1) gemm<12, 1>(t, t_stride, w + size_t(done) * w_block, w_block, inputs, out + done * 16, out_stride);
}
#else
// 6 rows by one block of 16 channels: 12 (AVX2) or 24 (NEON) accumulators
constexpr int kRows = 6;
static void products(const float* t, size_t t_stride, const float* w, size_t w_block, int inputs, float* out,
                     size_t out_stride, int blocks) {
  for (int b = 0; b < blocks; ++b) gemm<kRows, NV>(t, t_stride, w + size_t(b) * w_block, w_block, inputs, out + b * 16, out_stride);
}
#endif

static void conv(ggml_tensor* dst, CpuConv& op) {
  const Conv& c = op.conv;
  const ggml_tensor* weight = dst->src[0];
  const float* bias = static_cast<const float*>(dst->src[1]->data);
  int at = 2;
  const float* slopes = c.activation == kPrelu ? static_cast<const float*>(dst->src[at++]->data) : nullptr;
  const ggml_tensor* add = c.has_add ? dst->src[at++] : nullptr;

  // the input channels, one block of 16 at a time, over the sources
  struct Channel {
    Map map;
    int cb;
  };
  alignas(Channel) unsigned char storage[sizeof(Channel) * 16];
  Channel* channels = reinterpret_cast<Channel*>(storage);
  int in_blocks = 0;
  for (int s = 0; s < c.sources; ++s) {
    const ggml_tensor* t = dst->src[at + s];
    for (int cb = 0; cb < t->ne[3]; ++cb) new (&channels[in_blocks++]) Channel{Map(t), cb};
  }

  const Map out(dst);
  const int width = out.width, height = out.height;
  const int out_blocks = int(dst->ne[3]), outputs = out_blocks * 16, inputs = in_blocks * 16;
  const int tiles_x = (width + 3) / 4, tiles_y = (height + 3) / 4;
  const int64_t tiles = int64_t(tiles_x) * tiles_y;
  const float* w = static_cast<const float*>(weight->data);
  const size_t w_block = size_t(inputs) * 16;

  // per thread: transformed inputs [rows][36][inputs] and products [rows][36][outputs]
  thread_local std::vector<float> scratch;
  const size_t in_size = size_t(kRows) * 36 * inputs, out_size = size_t(kRows) * 36 * outputs;
  if (scratch.size() < in_size + out_size + 16) scratch.resize(in_size + out_size + 16);
  float* tin = scratch.data() + (16 - (reinterpret_cast<uintptr_t>(scratch.data()) / 4) % 16) % 16;
  float* prod = tin + in_size;
  const float zeros[16] = {};
  const Map residual_add(add ? add : dst);

  const int64_t batches = (tiles + kRows - 1) / kRows;
  for (;;) {
    const int64_t batch = op.next.fetch_add(1, std::memory_order_relaxed);
    if (batch >= batches) break;
    const int64_t first = batch * kRows;
    const int n = int(std::min<int64_t>(kRows, tiles - first));
    for (int r = 0; r < kRows; ++r) {
      if (r >= n) {
        std::memset(tin + size_t(r) * 36 * inputs, 0, size_t(36) * inputs * sizeof(float));
        continue;
      }
      const int ty = int((first + r) / tiles_x), tx = int((first + r) % tiles_x);
      for (int cb = 0; cb < in_blocks; ++cb) {
        const Map& map = channels[cb].map;
        const float* from[36];
        for (int i = 0; i < 6; ++i) {
          for (int j = 0; j < 6; ++j) {
            int y = 4 * ty + i - 1, x = 4 * tx + j - 1;
            const bool inside = y >= 0 && y < height && x >= 0 && x < width;
            if (c.upsample) y >>= 1, x >>= 1;
            from[i * 6 + j] = inside ? map.at(channels[cb].cb, y, x) : zeros;
          }
        }
        for (int v = 0; v < NV; ++v) {
          V s[36], u[36];
          for (int i = 0; i < 36; ++i) s[i] = V::load(from[i] + v * V::N);
          for (int j = 0; j < 6; ++j) in1d(s + j, 6, u + j, 6);
          for (int k = 0; k < 6; ++k) in1d(u + k * 6, 1, s + k * 6, 1);
          for (int q = 0; q < 36; ++q) s[q].store(tin + (size_t(r) * 36 + q) * inputs + cb * 16 + v * V::N);
        }
      }
    }
    for (int q = 0; q < 36; ++q)
      products(tin + size_t(q) * inputs, size_t(36) * inputs, w + size_t(q) * out_blocks * w_block, w_block, inputs,
               prod + size_t(q) * outputs, size_t(36) * outputs, out_blocks);
    for (int r = 0; r < n; ++r) {
      const int ty = int((first + r) / tiles_x), tx = int((first + r) % tiles_x);
      const int rows = std::min(4, height - 4 * ty), cols = std::min(4, width - 4 * tx);
      for (int ob = 0; ob < out_blocks; ++ob) {
        for (int v = 0; v < NV; ++v) {
          V m[36], u[24], y[16];
          for (int q = 0; q < 36; ++q) m[q] = V::load(prod + (size_t(r) * 36 + q) * outputs + ob * 16 + v * V::N);
          for (int j = 0; j < 6; ++j) out1d(m + j, 6, u + j, 6);
          for (int i = 0; i < 4; ++i) out1d(u + i * 6, 1, y + i * 4, 1);
          const int lane = ob * 16 + v * V::N;
          const V b = V::load(bias + lane);
          const V slope = c.activation == kPrelu ? V::load(slopes + lane) : V::set1(0.2f);
          for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
              const int py = 4 * ty + i, px = 4 * tx + j;
              V value = y[i * 4 + j] + b;
              if (c.activation != kNone) value = V::max(value, V::zero()) + slope * V::min(value, V::zero());
              if (c.residual) {
                value = V::set1(c.a) * value;
                if (c.b != 0.0f) value = V::fma(V::set1(c.b), V::load(channels[ob].map.at(channels[ob].cb, py, px) + v * V::N), value);
              }
              if (add) value = value + V::load(residual_add.at(ob, py, px) + v * V::N);
              value.store(out.at(ob, py, px) + v * V::N);
            }
          }
        }
      }
    }
  }
}
