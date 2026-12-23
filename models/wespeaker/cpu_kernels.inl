// Included by one translation unit per instruction set, after it defines V (16 floats) and kTile (positions per
// tile, so the accumulators stay in registers). A unit that defines MM_WESPEAKER_BF16 supplies Stored, kStep, keep()
// and dot() itself.

#ifndef MM_WESPEAKER_BF16
// How winograd() keeps a transformed input value, and multiplies one broadcast to all lanes with weights.
using Stored = float;
constexpr int kStep = 1;  // input channels per multiply-accumulate
inline void keep(Stored* p, V v) { store(p, v); }
inline V dot(V acc, const Stored* x, V weights) { return fma(broadcast(x), weights, acc); }
#endif

// Calls f(0), ..., f(U - 1) as U separate statements. A loop would do, but GCC only unrolls 16 iterations by
// itself, leaving a larger tile's accumulators in memory.
template <int U, class F>
inline void each(F&& f) {
  [&]<int... u>(std::integer_sequence<int, u...>) { (f(u), ...); }(std::make_integer_sequence<int, U>{});
}

// Output positions [n, n + U) of one row: U accumulators of 16 output channels, one broadcast input value each per
// input channel and kernel tap, all sharing one vector of weights.
template <int U, int K>
void tile(const Conv& c, const float* x, ptrdiff_t x_row, ptrdiff_t x_block, ptrdiff_t x_step, const float* w,
          const float* bias, const float* residual, bool relu, float* y) {
  V acc[U];
  each<U>([&](int u) { acc[u] = zero(); });
  for (int ic = 0; ic < c.in; ++ic) {
    const float* channel = x + (ic / kBlock) * x_block + (ic % kBlock);
    for (int kh = 0; kh < K; ++kh) {
      for (int kw = 0; kw < K; ++kw, w += kBlock) {
        const V weights = load(w);
        const float* at = channel + kh * x_row + kw * kBlock;
        each<U>([&](int u) { acc[u] = fma(broadcast(at + u * x_step), weights, acc[u]); });
      }
    }
  }
  const V b = load(bias);
  each<U>([&](int u) {
    V v = add(acc[u], b);
    if (residual) v = add(v, load(residual + u * kBlock));
    if (relu) v = positive(v);
    store(y + u * kBlock, v);
  });
}

// One row in tiles of U; the last tile is moved back to end on the last position, recomputing the same values.
template <int U, int K>
void row(const Conv& c, const Map& x, const Map& y, const Map* residual, bool relu, int block, int r) {
  const int pad = K / 2;
  const float* w = c.weights + static_cast<size_t>(block) * c.in * K * K * kBlock;
  for (int n = 0;; n += U) {
    const bool last = n + U >= y.w;
    if (last) n = y.w - U;
    tile<U, K>(c, x.at(0, r * c.stride - pad, n * c.stride - pad), x.row_step(), x.block_step(),
               static_cast<ptrdiff_t>(c.stride) * kBlock, w, c.bias + block * kBlock,
               residual ? residual->at(block, r, n) : nullptr, relu, y.at(block, r, n));
    if (last) return;
  }
}

template <int K>
void rows(const Conv& c, const Map& x, const Map& y, const Map* residual, bool relu, int block, int first, int last) {
  for (int r = first; r < last; ++r) {
    if (y.w >= kTile) row<kTile, K>(c, x, y, residual, relu, block, r);
    else if (y.w >= 4) row<4, K>(c, x, y, residual, relu, block, r);
    else for (int n = 0; n < y.w; ++n) {
      const int pad = K / 2;
      tile<1, K>(c, x.at(0, r * c.stride - pad, n * c.stride - pad), x.row_step(), x.block_step(), 0,
                 c.weights + static_cast<size_t>(block) * c.in * K * K * kBlock, c.bias + block * kBlock,
                 residual ? residual->at(block, r, n) : nullptr, relu, y.at(block, r, n));
    }
  }
}

void conv(const Conv& c, const Map& x, const Map& y, const Map* residual, bool relu, int block, int first, int last) {
  if (c.k == 3) rows<3>(c, x, y, residual, relu, block, first, last);
  else rows<1>(c, x, y, residual, relu, block, first, last);
}

// F(2, 3)'s input transform of four values.
inline void forward(V d0, V d1, V d2, V d3, V* to) {
  to[0] = sub(d0, d2);
  to[1] = add(d1, d2);
  to[2] = sub(d2, d1);
  to[3] = sub(d1, d3);
}

// U patches of 2x2 outputs, from column 2 * first: each input channel's 4x4 patches are transformed once into
// `t` ([16][input block][U][16]) and used by every output block; the 16 products per patch are accumulated one
// transformed position at a time, then transformed back.
template <int U>
void patches(const Conv& c, const Map& x, const Map& y, const Map* residual, bool relu, int first_block,
             int last_block, int row, int first, Stored* t) {
  const ptrdiff_t block_step = static_cast<ptrdiff_t>(U) * kBlock, value_step = x.blocks * block_step;
  const ptrdiff_t x_row = x.row_step();
  for (int b = 0; b < x.blocks; ++b) {
    for (int u = 0; u < U; ++u) {
      const float* d = x.at(b, 2 * row - 1, 2 * (first + u) - 1);
      V columns[4][4];
      for (int j = 0; j < 4; ++j) {
        const float* p = d + j * kBlock;
        forward(load(p), load(p + x_row), load(p + 2 * x_row), load(p + 3 * x_row), columns[j]);
      }
      for (int k = 0; k < 4; ++k) {
        V to[4];
        forward(columns[0][k], columns[1][k], columns[2][k], columns[3][k], to);
        for (int l = 0; l < 4; ++l) keep(t + (k * 4 + l) * value_step + b * block_step + u * kBlock, to[l]);
      }
    }
  }
  for (int block = first_block; block < last_block; ++block) {
    const float* w = c.weights + static_cast<size_t>(block) * 16 * ((c.in + kStep - 1) / kStep) * kBlock;
    V products[16][U];
    for (int v = 0; v < 16; ++v) {
      V acc[U];
      each<U>([&](int u) { acc[u] = zero(); });
      for (int ic = 0; ic < c.in; ic += kStep, w += kBlock) {
        const V weights = load(w);
        const Stored* at = t + v * value_step + (ic / kBlock) * block_step + (ic % kBlock);
        each<U>([&](int u) { acc[u] = dot(acc[u], at + u * kBlock, weights); });
      }
      each<U>([&](int u) { products[v][u] = acc[u]; });
    }
    const V bias = load(c.bias + block * kBlock);
    for (int u = 0; u < U; ++u) {
      V top[4], bottom[4];
      for (int i = 0; i < 4; ++i) {
        const V m0 = products[i * 4][u], m1 = products[i * 4 + 1][u];
        const V m2 = products[i * 4 + 2][u], m3 = products[i * 4 + 3][u];
        top[i] = add(add(m0, m1), m2);
        bottom[i] = sub(sub(m1, m2), m3);
      }
      const V out[2][2] = {{add(add(top[0], top[1]), top[2]), add(add(bottom[0], bottom[1]), bottom[2])},
                           {sub(sub(top[1], top[2]), top[3]), sub(sub(bottom[1], bottom[2]), bottom[3])}};
      for (int i = 0; i < 2 && 2 * row + i < y.h; ++i) {
        for (int j = 0; j < 2 && 2 * (first + u) + j < y.w; ++j) {  // an odd size drops the last patch's far side
          V v = add(out[i][j], bias);
          if (residual) v = add(v, load(residual->at(block, 2 * row + i, 2 * (first + u) + j)));
          if (relu) v = positive(v);
          store(y.at(block, 2 * row + i, 2 * (first + u) + j), v);
        }
      }
    }
  }
}

void winograd(const Conv& c, const Map& x, const Map& y, const Map* residual, bool relu, int first_block,
              int last_block, int row, int chunk, float* scratch) {
  const int tiles = (y.w + 1) / 2;
  const auto run = [&](auto width, int first) {
    patches<decltype(width)::value>(c, x, y, residual, relu, first_block, last_block, row, first,
                                    reinterpret_cast<Stored*>(scratch));
  };
  if (tiles >= kTile) {
    // The last chunk overlaps the one before on purpose: both tasks write the same values there.
    run(std::integral_constant<int, kTile>{}, std::min(chunk * kTile, tiles - kTile));
  } else if (tiles >= 4) {
    for (int n = 0; n < tiles; n += 4) run(std::integral_constant<int, 4>{}, std::min(n, tiles - 4));
  } else {
    for (int n = 0; n < tiles; ++n) run(std::integral_constant<int, 1>{}, n);
  }
}

void statistics(const Map& y, float* mean, float* deviation) {
  for (int block = 0; block < y.blocks; ++block) {
    for (int r = 0; r < y.h; ++r) {
      V sum = zero();
      for (int n = 0; n < y.w; ++n) sum = add(sum, load(y.at(block, r, n)));
      const V m = mul(sum, set(1.0f / static_cast<float>(y.w)));
      V squares = zero();
      for (int n = 0; n < y.w; ++n) {
        const V d = sub(load(y.at(block, r, n)), m);
        squares = fma(d, d, squares);
      }
      float values[kBlock], spread[kBlock];
      store(values, m);
      store(spread, root(add(mul(squares, set(1.0f / static_cast<float>(y.w - 1))), set(1e-7f))));
      for (int lane = 0; lane < kBlock; ++lane) {
        mean[(block * kBlock + lane) * y.h + r] = values[lane];
        deviation[(block * kBlock + lane) * y.h + r] = spread[lane];
      }
    }
  }
}
