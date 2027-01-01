// SPDX-License-Identifier: Apache-2.0
// Self-check without a model file: the SIMD helpers against plain formulas, and the re-decode's audio compression.
#include "context.h"
#include "extra.h"
#include "host.h"
#include "lid.h"
#include "packs.h"
#include "paragraphs.h"
#include "pieces.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace tinyasr;

namespace {

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
  }
}
void near(float a, float b, const std::string& what, float tol = 2e-4f) {
  check(std::fabs(a - b) <= tol * (1 + std::fabs(b)), (what + ": " + std::to_string(a) + " != " + std::to_string(b)).c_str());
}
std::vector<float> random(size_t n, float scale, unsigned seed) {
  std::vector<float> x(n);
  for (float& v : x) {
    seed = seed * 1103515245u + 12345u;
    v = (static_cast<float>((seed >> 8) & 0xffff) / 32768.f - 1.f) * scale;
  }
  return x;
}
double sig(double x) { return 1 / (1 + std::exp(-x)); }

}  // namespace

int main() {
  constexpr size_t n = 203;  // past every vector width, with a tail
  const std::vector<float> a = random(n, 12.f, 1), b = random(n, 12.f, 2);
  std::vector<float> out(n);
  for (const Swoosh f : {kSwooshL, kSwooshR, kSwash}) {
    swoosh(a.data(), out.data(), n, f);
    for (size_t i = 0; i < n; ++i) near(out[i], swoosh_one(a[i], f), "swoosh");
  }
  for (const float* bias : {static_cast<const float*>(nullptr), b.data()}) {
    double want = 0;
    for (size_t i = 0; i < n; ++i) want += std::pow(a[i] - (bias ? bias[i] : 0.f), 2);
    near(sq_sum(a.data(), bias, n), static_cast<float>(want), "sum of squares", 1e-5f);
  }
  for (const bool tanh : {false, true}) {
    mul_gate(a.data(), b.data(), out.data(), n, tanh);
    for (size_t i = 0; i < n; ++i) near(out[i], static_cast<float>(a[i] * (tanh ? std::tanh(b[i]) : sig(b[i]))), "gate");
  }
  tanh_add(a.data(), b.data(), out.data(), n);
  for (size_t i = 0; i < n; ++i) near(out[i], std::tanh(a[i] + b[i]), "tanh_add");
  {
    float sum = 0;
    for (const float v : a) sum += std::exp(v - 12.f);
    near(exp_sum(a.data(), n, 12.f), sum, "exp_sum");
  }
  {  // the decoder's panel matrices, float and int8, 1-4 rows of x, past a panel block's edge
    const size_t rows = 9 * kPanel - 3, k = 37, pad = panel_rows(rows);
    const std::vector<float> w = random(rows * k, 1.f, 3), x = random(4 * k, 1.f, 4);
    const std::vector<float> wp = panel_pack(w.data(), rows, k);
    std::vector<int8_t> qp(pad * k, 0);
    for (size_t r = 0; r < rows; ++r) {
      for (size_t c = 0; c < k; ++c) qp[r / kPanel * kPanel * k + c * kPanel + r % kPanel] = static_cast<int8_t>(std::lround(w[r * k + c] * 127));
    }
    for (int m = 1; m <= 4; ++m) {
      const float* in[4];
      std::vector<float> y(4 * pad), yq(4 * pad);
      float *out_[4], *outq[4];
      for (int j = 0; j < m; ++j) in[j] = x.data() + j * k, out_[j] = y.data() + j * pad, outq[j] = yq.data() + j * pad;
      panel_mm(wp.data(), pad / kPanel, k, in, m, out_);
      panel_mm(qp.data(), pad / kPanel, k, in, m, outq);
      for (int j = 0; j < m; ++j) {
        for (size_t r = 0; r < rows; ++r) {
          double want = 0, qwant = 0;
          for (size_t c = 0; c < k; ++c) {
            want += static_cast<double>(w[r * k + c]) * in[j][c];
            qwant += static_cast<double>(std::lround(w[r * k + c] * 127)) * in[j][c];
          }
          near(out_[j][r], static_cast<float>(want), "panel");
          near(outq[j][r], static_cast<float>(qwant), "panel int8");
        }
      }
    }
    near(dot(w.data(), x.data(), k), static_cast<float>(std::inner_product(w.begin(), w.begin() + k, x.begin(), 0.0)), "dot");
  }
  {  // softmax, past every vector width
    std::vector<float> x = a;
    softmax(x.data(), n);
    double sum = 0;
    for (size_t i = 0; i < n; ++i) sum += std::exp(static_cast<double>(a[i]));
    for (size_t i = 0; i < n; ++i) near(x[i], static_cast<float>(std::exp(static_cast<double>(a[i])) / sum), "softmax");
  }
  {  // the attention values' matrix: the transpose of rows that are `stride` apart, past a panel's edge
    const size_t n = 21, k = 7, stride = 30;
    const std::vector<float> v = random(k * stride, 1.f, 5), x = random(k, 1.f, 6);
    std::vector<float> columns, y(panel_rows(n));
    panel_pack_columns(v.data(), stride, n, k, columns);
    const float* in = x.data();
    float* out_ = y.data();
    panel_mm(columns.data(), panel_rows(n) / kPanel, k, &in, 1, &out_);
    for (size_t i = 0; i < n; ++i) {
      double want = 0;
      for (size_t c = 0; c < k; ++c) want += static_cast<double>(v[c * stride + i]) * x[c];
      near(y[i], static_cast<float>(want), "values panel");
    }
  }
  if (Wide8::usable(40)) {  // i8mm: int8 rows times 16-bit activations, a subset of the rows, 1-4 rows of x
    const size_t rows = 21, k = 40;
    const std::vector<float> w = random(rows * k, 1.f, 11), x = random(4 * k, 3.f, 12), sc = random(rows, 1.f, 13);
    std::vector<int8_t> q(rows * k);
    for (size_t i = 0; i < q.size(); ++i) q[i] = static_cast<int8_t>(std::lround(w[i] * 127));
    const std::vector<uint32_t> ids = {20, 3, 4, 5, 0, 1, 2, 19, 7, 8, 9};
    const Wide8 wm = Wide8::pack(q.data(), sc.data(), ids.size(), k, ids.data());
    for (int m = 1; m <= 4; ++m) {
      const float* in[4];
      std::vector<float> y(4 * rows);
      float* out_[4];
      for (int j = 0; j < m; ++j) in[j] = x.data() + j * k, out_[j] = y.data() + j * rows;
      wm.mm(in, m, out_);
      for (int j = 0; j < m; ++j) {
        for (size_t i = 0; i < ids.size(); ++i) {
          double want = 0, big = 0;
          for (size_t c = 0; c < k; ++c) {
            const double v = static_cast<double>(q[ids[i] * k + c]) * in[j][c];
            want += v;
            big = std::max(big, std::fabs(v));
          }
          check(std::fabs(out_[j][i] - want * sc[ids[i]]) <= 1e-3 * big * std::fabs(sc[ids[i]]) + 1e-6, "wide int8");
        }
      }
    }
  }
#ifdef TA_NEON
  {  // the front end's direct convolution: 8 points of 8 channels and 2 points of 32, from 3 input channels
    constexpr size_t in = 3;
    const auto conv = [&](auto points, size_t p, size_t out) {
      const std::vector<float> w = random(9 * in * out, 1.f, 21), x = random(p * 9 * in, 1.f, 22);
      std::vector<float> y(p * out);
      std::vector<const float*> at(p * 9);
      for (size_t i = 0; i < p * 9; ++i) at[i] = x.data() + i * in;
      points(w.data(), static_cast<int>(in), reinterpret_cast<const float* const(*)[9]>(at.data()), y.data());
      for (size_t j = 0; j < p; ++j) {
        for (size_t o = 0; o < out; ++o) {
          double want = 0;
          for (size_t t = 0; t < 9; ++t) {
            for (size_t c = 0; c < in; ++c) want += static_cast<double>(w[(t * in + c) * out + o]) * x[(j * 9 + t) * in + c];
          }
          near(y[j * out + o], static_cast<float>(want), "direct convolution");
        }
      }
    };
    conv(conv_points<8, 2>, 8, 8);
    conv(conv_points<2, 8>, 2, 32);
  }
  if (QMat::usable(128, 64, true)) {  // i8mm: int4 and int8 rows times int8 activations, 1-8 rows of x
    const size_t rows = 21, k = 128, group = 64;
    const std::vector<float> w = random(rows * k, 1.f, 23), x = random(8 * k, 3.f, 24), sc = random(rows * 2, 1.f, 25);
    const auto code4 = [&](size_t i, size_t c) { return static_cast<int>(std::lround(w[i * k + c] * 7)); };
    const QMat q4 = QMat::pack(rows, k, group, true, code4, [&](size_t i, size_t g) { return sc[i * 2 + g]; });
    QMat q8;
    qmat_from_floats(w.data(), k, rows, k, group, q8);
    for (const QMat* q : {&q4, static_cast<const QMat*>(&q8)}) {
      for (int m = 1; m <= 8; ++m) {
        const float* in[8];
        std::vector<float> y(8 * rows);
        float* out_[8];
        for (int j = 0; j < m; ++j) in[j] = x.data() + j * k, out_[j] = y.data() + j * rows;
        q->mm(in, m, out_);
        for (int j = 0; j < m; ++j) {
          for (size_t i = 0; i < rows; ++i) {
            double want = 0, big = 0;
            for (size_t g = 0; g < k / group; ++g) {
              float xmax = 0, wmax = 0;
              for (size_t c = g * group; c < (g + 1) * group; ++c) {
                xmax = std::max(xmax, std::fabs(in[j][c]));
                wmax = std::max(wmax, std::fabs(w[i * k + c]));
              }
              for (size_t c = g * group; c < (g + 1) * group; ++c) {
                const double a = std::round(in[j][c] * (127.f / xmax)) * (xmax / 127.f);
                const double b = q->int4 ? code4(i, c) * static_cast<double>(sc[i * 2 + g])
                                         : std::round(w[i * k + c] * (127.f / wmax)) * (wmax / 127.f);
                want += a * b;
                big += std::fabs(a * b);
              }
            }
            check(std::fabs(out_[j][i] - want) <= 1e-6 * big + 1e-6, q->int4 ? "int4 x int8" : "int8 x int8");
          }
        }
      }
    }
  }
#endif
  {  // mix: out[j] = sum_d c[d] rows[d][j], then added a second time
    const std::vector<float> c = random(5, 1.f, 5), rows = random(5 * n, 1.f, 6);
    mix(c.data(), rows.data(), n, 5, out.data(), n, false);
    mix(c.data(), rows.data(), n, 5, out.data(), n, true);
    for (size_t j = 0; j < n; ++j) {
      double want = 0;
      for (size_t d = 0; d < 5; ++d) want += static_cast<double>(c[d]) * rows[d * n + j];
      near(out[j], static_cast<float>(2 * want), "mix");
    }
  }
  {
    const std::vector<float> w = random(5 * n, 1.f, 9), x = random(5 * n, 1.f, 10);
    const float* wp[5];
    const float* xp[5];
    for (size_t i = 0; i < 5; ++i) wp[i] = w.data() + i * n, xp[i] = x.data() + i * n;
    taps_sum(wp, xp, 5, n, out.data());
    for (size_t c = 0; c < n; ++c) {
      float want = 0;
      for (size_t i = 0; i < 5; ++i) want += wp[i][c] * xp[i][c];
      near(out[c], want, "taps_sum");
    }
  }
  {  // one LSTM cell
    const std::vector<float> g = random(4 * n, 4.f, 7), c0 = random(n, 2.f, 8);
    std::vector<float> c = c0, h(n);
    lstm_cell(g.data(), c.data(), h.data(), n);
    for (size_t j = 0; j < n; ++j) {
      const double cell = sig(g[n + j]) * c0[j] + sig(g[j]) * std::tanh(g[2 * n + j]);
      near(c[j], static_cast<float>(cell), "lstm c");
      near(h[j], static_cast<float>(sig(g[3 * n + j]) * std::tanh(cell)), "lstm h");
    }
  }
  {  // 2 s of silence, 1 s of speech, 3 s of silence, 1 s of speech: 1 s lead, 0.8 + 0.8 s of the pause, the map follows
    std::vector<bool> v(175, false);
    for (size_t i = 50; i < 75; ++i) v[i] = true;
    for (size_t i = 150; i < 175; ++i) v[i] = true;
    const std::vector<float> fr(175 * kFrame, 0.f);
    const Compressed c = compress(fr.data(), 175, v, 1000);
    check(c.map.size() == 25 + 25 + 40 + 25, "compress keeps 1 s before speech and 1.6 s of a long pause");
    check(c.map.front() == 1000 + 25 && c.map.back() == 1000 + 174, "compress maps kept frames to their places");
    check(c.audio.size() == c.map.size() * kFrame + kTail, "compress pads 0.8 s");
  }
  {  // context biasing, as the publisher's own tests: a whole phrase keeps its bonus, a part of one gives it back
    const std::vector<std::string> pieces{"<blk>", "\xe2\x96\x81x", "y", "z", "\xe2\x96\x81q"};
    ContextText hot;
    hot.phrases = {"xyz"};
    hot.score = 1.5f;
    const auto g = ContextGraph::make(pieces, {0, 1, 2, 3, 4}, hot);
    check(g.has_value(), "context graph");
    const auto total = [&g](const std::vector<uint32_t>& ids) {
      uint16_t state = 0;
      float sum = 0;
      for (const uint32_t id : ids) {
        const auto [next, delta] = g->step(state, id);
        state = next, sum += delta;
      }
      return sum + g->finalize(state);
    };
    near(total({1, 2, 3, 4}), 4.5f, "a whole phrase");
    near(total({1, 2, 4}), 0.f, "an abandoned phrase");
    near(total({1, 2}), 0.f, "a phrase cut off at the end");
    near(total({1, 2, 1, 2, 3}), 4.5f, "a phrase that starts again inside itself");
    hot.phrases = {"x", "unknown"};
    check(!ContextGraph::make(pieces, {0, 1, 2, 3, 4}, hot), "a single piece and an unknown word give no graph");
  }
  {  // rare words are taken from a text, common words of one piece are not
    const std::vector<std::string> pieces{"<blk>",   "\xe2\x96\x81the", "\xe2\x96\x81" "channel", "\xe2\x96\x81official",
                                          "\xe2\x96\x81hello", "\xe2\x96\x81video", "\xe2\x96\x81t", "iny", "as", "r",
                                          "\xe2\x96\x81z", "ap", "<eou>", "form", "er"};
    std::vector<uint32_t> ids(pieces.size());
    std::iota(ids.begin(), ids.end(), 0);
    ContextText text;
    text.title = "TinyASR";
    text.description = "hello the official channel video about Zapformer https://t.me/test";
    const std::vector<std::string> found = context_phrases(pieces, ids, text);
    check(found == std::vector<std::string>{"TinyASR", "Zapformer"}, "rare words of a text");
  }
  {  // the fewest pieces for a word, not the longest first piece
    const std::vector<std::string> pieces{"<blk>", "\xe2\x96\x81" "Avias", "\xe2\x96\x81" "Avia", "sales", "a", "l", "e", "s"};
    ContextText hot;
    hot.phrases = {"Aviasales"};
    const auto g = ContextGraph::make(pieces, {0, 1, 2, 3, 4, 5, 6, 7}, hot);
    check(g.has_value(), "DP graph");
    const auto [first, a] = g->step(0, 2);
    near(a, kContextScore, "first of two pieces");
    near(g->step(first, 3).second, kContextScore, "second of two pieces");
  }
  {  // the language among the candidates, as the publisher's own tests
    const std::vector<std::string> codes{"en", "ru", "uk", "other"}, sisters{"", "uk", "ru", ""};
    const std::vector<float> uk{0.1f, 0.2f, 0.6f, 0.1f};
    const auto pick = [&](const std::vector<std::string>& c) {
      const auto found = pick_language(codes, sisters, uk, c);
      return found ? found->first : std::string();
    };
    check(pick({"en", "ru", "uk"}) == "uk", "the likeliest candidate");
    check(pick({"en", "ru"}) == "ru", "a close language counts for its sister");
    check(pick({"en"}) == "en", "never \"other\"");
    check(pick({"xx"}).empty(), "no known candidate");
  }
  {  // which file a language code chooses
    check(pack_for("uk") == "en-ru-uk" && pack_for("en") == "en-ru-uk", "English and Ukrainian: the default file");
    check(pack_for("es") == "en-es-it-pt" && pack_for("km") == "en-km" && pack_for("fa") == "fa", "a language's file");
    check(pack_for("ar_eg") == "ar" && pack_for("ZH-hant") == "zh", "case and _ do not matter");
    check(pack_for("xx").empty() && pack_for("").empty() && is_pack("en-fa") && !is_pack("en"), "unknown names");
    check(has_file("fr-de", "q4_k") && !has_file("ja", "q4_k") && !has_file("vi", "q4_k"), "the files without q4_k");
    check(!has_file("hi-mr-ur", "int4") && has_file("hi-mr-ur", "q8_0") && has_file("uz", "int4"), "the files without int4");
    check(file_code("nb") == "no-Bokmål" && file_code("nn") == "no-Nynorsk" && file_code("no") == "no", "Norwegian");
  }
  {  // sentences for paragraphs: a lowercase start does not begin one, breaks are left out
    const std::vector<Word> words{{"See", 0, 1}, {"p.", 1, 2}, {"five.", 2, 3}, {"\n", 3, 3, true}, {"Then", 3, 4}, {"go...", 4, 5},
                                  {"now?", 5, 6}};
    const std::vector<std::string> texts = sentence_texts(words);
    check(texts == std::vector<std::string>{"See p. five.", "Then go... now?"}, "sentences");
  }
  std::puts("tinyasr self-check OK");
  {  // a file that only some requests need: until it is here a request is told what to pull, then it is read, once
    const auto path = std::filesystem::temp_directory_path() /
                      ("tinyasr_extra_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const std::u8string name = path.u8string();
    tinyasr::Extra<int> extra(std::string(name.begin(), name.end()));
    int reads = 0;
    const auto read = [&](const std::string&) {
      ++reads;
      return std::make_unique<const int>(7);
    };
    const auto load = [&](tinyasr::Extra<int>& file) { return file.load(read, "paragraphs", "control", "paragraphs=true"); };
    const vc::Status before = load(extra);
    check(!before.ok() && before.param == "control" &&
              before.message == "paragraphs needs a file that is not downloaded: multimodal pull tinyasr --set paragraphs=true",
          "the pull command for a missing file");
    std::ofstream(path) << "x";  // pulled while the model is loaded
    check(load(extra).ok() && load(extra).ok() && reads == 1 && *extra.loaded() == 7, "a pulled file is read once");
    std::filesystem::remove(path);
    tinyasr::Extra<int> none("");
    check(!load(none).ok() && reads == 1, "a server that was given no file");
  }
  return 0;
}
