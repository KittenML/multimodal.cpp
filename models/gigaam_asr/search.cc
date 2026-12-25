#include "search.h"

#include <algorithm>
#include <limits>

namespace mm_gigaam {
namespace {

constexpr int kGates = 4 * kState;

int share(int n, int thread, int threads) { return static_cast<int>(static_cast<int64_t>(n) * thread / threads); }

}  // namespace

Panels::Panels(const float* rows, const float* bias, int outputs, int inputs)
    : data_(static_cast<size_t>(padded_width(outputs)) * inputs), bias_(bias ? padded_width(outputs) : 0) {
  matrix_ = {reinterpret_cast<const uint8_t*>(data_.data()), bias ? bias_.data() : nullptr, outputs, inputs, WeightType::kF32};
  for (int m = 0; m < outputs; ++m) {
    float* panel = data_.data() + static_cast<size_t>(m / kPanel) * kPanel * inputs + m % kPanel;
    for (int k = 0; k < inputs; ++k) panel[static_cast<size_t>(k) * kPanel] = rows[static_cast<size_t>(m) * inputs + k];
  }
  if (bias) std::copy_n(bias, outputs, bias_.data());
}

void Panels::multiply(const Kernels& kernels, const float* x, int rows, int first, int last, float* y, size_t y_stride) const {
  if (first == last) return;
  kernels.product(matrix_, {first, last - first, 0, matrix_.depth}, x, matrix_.depth, rows, y + first * kPanel, y_stride,
                  matrix_.bias != nullptr, Activation::kNone, nullptr);
}

Transducer::Transducer(const Weights& w, int classes, int max_symbols, const Kernels& kernels, Team& team)
    : kernels_(kernels),
      classes_(classes),
      blank_(classes - 1),
      max_symbols_(max_symbols),
      tokens_(static_cast<size_t>(classes) * kGates),
      out_bias_(padded_width(classes), -std::numeric_limits<float>::infinity()),
      gates_(w.hidden, nullptr, kGates, kState),
      predictor_(w.predictor, w.predictor_bias, kState, kState),
      out_(w.out, nullptr, classes, kState) {
  std::copy_n(w.out_bias, classes, out_bias_.data());
  const Panels input(w.input, w.bias, kGates, kState);
  Team::Session(team).run([&](int t) {
    input.multiply(kernels, w.embedding, classes, share(input.count(), t, team.size()), share(input.count(), t + 1, team.size()),
                   tokens_.data(), kGates);
  });
  std::copy_n(w.bias, kGates, tokens_.end() - kGates);  // before the first token the predictor reads zeros
}

void Transducer::search(Team& team, std::span<const Clip> clips) const {
  struct Beam {
    const Clip* clip;
    State& state;
    int at = 0, symbols = 0;
    int moved = -1;   // its row among those whose predictor ran in this step
    int column = 0;   // its first in this step's scores
  };
  std::vector<Beam> beams;
  std::vector<State> own;
  own.reserve(clips.size());
  for (const Clip& clip : clips) {
    if (clip.count > 0) beams.push_back({&clip, clip.state ? *clip.state : own.emplace_back()});
  }
  if (beams.empty()) return;

  // Blank frames leave the predictor unchanged, so a window of frames is scored at once. The more recordings share a
  // pass over the weights, the less there is to gain from frames that may lie behind the next token.
  const int window = beams.size() == 1 ? 4 : beams.size() < 8 ? 3 : 2;
  const auto many = beams.size();
  const int scores_stride = padded_width(classes_);
  LineVector hidden(many * kState), gates(many * kGates), guesses(many * kState);
  LineVector joint(many * window * kState), scores(many * window * scores_stride);
  std::vector<int> best(many * window);
  std::vector<Beam*> active, moved;
  for (Beam& beam : beams) {
    active.push_back(&beam);
    if (!beam.state.ready) moved.push_back(&beam);
  }

  Team::Session session(team);
  // step(first, last) on every thread's share of n items, or here when there are too few to be worth a meeting.
  const auto split = [&](int n, int few, const auto& step) {
    if (n <= few) return step(0, n);
    session.run([&](int t) { step(share(n, t, team.size()), share(n, t + 1, team.size())); });
  };
  while (!active.empty()) {
    // The predictor, for the recordings whose last frame gave a token.
    if (const int n = static_cast<int>(moved.size()); n > 0) {
      for (int b = 0; b < n; ++b) {
        moved[b]->moved = b;
        moved[b]->state.ready = true;
        std::copy_n(moved[b]->state.hidden.data(), kState, hidden.data() + static_cast<size_t>(b) * kState);
      }
      split(gates_.count(), 0, [&](int first, int last) { gates_.multiply(kernels_, hidden.data(), n, first, last, gates.data(), kGates); });
      split(n, 8, [&](int first, int last) {
        for (int b = first; b < last; ++b) {
          State& state = moved[b]->state;
          const int token = state.token < 0 ? blank_ : state.token;
          kernels_.lstm(gates.data() + static_cast<size_t>(b) * kGates, tokens_.data() + static_cast<size_t>(token) * kGates, kState,
                        state.cell.data(), state.next_cell.data(), state.next_hidden.data());
          std::copy_n(state.next_hidden.data(), kState, hidden.data() + static_cast<size_t>(b) * kState);
        }
      });
      split(predictor_.count(), n == 1 ? predictor_.count() : 0,
            [&](int first, int last) { predictor_.multiply(kernels_, hidden.data(), n, first, last, guesses.data(), kState); });
    }

    // The joint network on the next frames of every recording still running.
    int columns = 0;
    for (Beam* beam : active) {
      beam->column = columns;
      columns += std::min(window, beam->clip->count - beam->at);
    }
    split(static_cast<int>(active.size()), 8, [&](int first, int last) {
      for (int b = first; b < last; ++b) {
        Beam& beam = *active[b];
        LineVector& guess = beam.state.guess;
        if (beam.moved >= 0) std::copy_n(guesses.data() + static_cast<size_t>(beam.moved) * kState, kState, guess.data());
        beam.moved = -1;
        kernels_.shifted_relu(beam.clip->frames + static_cast<size_t>(beam.at) * kState, kState, guess.data(),
                              std::min(window, beam.clip->count - beam.at), kState,
                              joint.data() + static_cast<size_t>(beam.column) * kState, kState);
      }
    });
    split(out_.count(), 0, [&](int first, int last) { out_.multiply(kernels_, joint.data(), columns, first, last, scores.data(), scores_stride); });
    split(columns, 4, [&](int first, int last) {
      for (int c = first; c < last; ++c) best[c] = kernels_.best(scores.data() + static_cast<size_t>(c) * scores_stride, out_bias_.data(), scores_stride);
    });

    moved.clear();
    for (Beam* beam : active) {
      const int end = beam->column + std::min(window, beam->clip->count - beam->at);
      int c = beam->column;
      while (c < end && best[c] == blank_) ++c;
      if (c > beam->column) beam->symbols = 0;
      beam->at += c - beam->column;
      if (c == end) continue;
      State& state = beam->state;
      state.token = best[c];
      state.ready = false;
      beam->clip->tokens->push_back({state.token, beam->at});
      state.cell.swap(state.next_cell);
      state.hidden.swap(state.next_hidden);
      moved.push_back(beam);
      if (++beam->symbols == max_symbols_) {
        ++beam->at;
        beam->symbols = 0;
      }
    }
    const auto over = [](const Beam* beam) { return beam->at >= beam->clip->count; };
    std::erase_if(active, over);
    std::erase_if(moved, over);
  }
}

}  // namespace mm_gigaam
