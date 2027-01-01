// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/model.rs: the two passes; src/file.rs: a finished recording).
#include "pieces.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>

namespace tinyasr {

void append(std::string& text, const Word& w) {
  if (!w.join && !text.empty()) text += ' ';
  text += w.text;
}

int Model::language(std::string_view code) const {
  const auto fold = [](char c) { return c == '_' ? '-' : static_cast<char>(c >= 'A' && c <= 'Z' ? c + 32 : c); };
  const auto same = [&](std::string_view a, std::string_view b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [&](char x, char y) { return fold(x) == fold(y); });
  };
  const auto& langs = weights.langs;
  for (size_t k = 0; k < langs.size(); ++k) {
    if (same(langs[k].code, code)) return static_cast<int>(k);
  }
  for (size_t k = 0; k < langs.size(); ++k) {
    const std::string_view c = langs[k].code;
    if (same(c.substr(0, c.find_first_of("-_")), code)) return static_cast<int>(k);
  }
  return -1;
}

std::string Model::languages() const {
  std::string out;
  for (const Lang& l : weights.langs) out += (out.empty() ? "" : ", ") + l.code;
  return out;
}

Encoded Engine::encode(const float* audio, size_t n, int lang) {
  const size_t t = num_frames(n);
  if (t < 16) return {};
  const std::vector<float> feats = fbank(audio, n, 0, 0, t);
  return encoder.full(feats.data(), static_cast<int>(t), lang);
}

std::vector<Token> Engine::full(const float* audio, size_t n, int lang, int beam, const ContextGraph* context) {
  const Encoded e = encode(audio, n, lang);
  return e.t ? model.decoder.search(e, lang, beam, context) : std::vector<Token>{};
}

std::optional<float> Engine::head(const Encoded& e, int lang) {
  if (!e.t || !model.decoder.has_head()) return std::nullopt;
  DecoderState dec = model.decoder.start(lang);
  const std::vector<Token> tokens = model.decoder.greedy(e, lang, dec, 0);
  return model.decoder.head(e, tokens);
}

std::optional<float> Engine::eou(const float* audio, size_t n, int lang) {
  if (!model.decoder.has_head()) return std::nullopt;
  return head(encode(audio, n, lang), lang);
}

// ------------------------------------------------------------------------------------------------ streaming pass

StreamPass::StreamPass(Engine& engine, int lang)
    : e_(engine), lang_(lang), state_(engine.encoder.start()), dec_(engine.model.decoder.start(lang)) {}

std::vector<Token> StreamPass::accept(const float* x, size_t n) {
  audio_.insert(audio_.end(), x, x + n);
  const size_t total = audio0_ + audio_.size();
  const size_t ready = finished_ ? num_frames(total) : num_ready(total);
  if (ready > nfeat_) {
    const std::vector<float> f = fbank(audio_.data(), audio_.size(), audio0_, nfeat_, ready);
    feats_.insert(feats_.end(), f.begin(), f.end());
    nfeat_ = ready;
  }
  std::vector<Token> out;
  const size_t window = e_.encoder.window(), step = 2 * e_.model.weights.cfg.chunk;
  while (chunks_ * step + window <= nfeat_) {
    int64_t frame0 = 0;
    const Encoded enc = e_.encoder.step(feats_.data() + (chunks_ * step - feat0_) * kBins, lang_, state_, &frame0);
    if (enc.t) {
      const std::vector<Token> t = e_.model.decoder.greedy(enc, lang_, dec_, static_cast<uint32_t>(frame0));
      out.insert(out.end(), t.begin(), t.end());
    }
    ++chunks_;
  }
  // keep only what the next frames and chunks read
  const size_t f0 = chunks_ * step;
  if (f0 > feat0_) {
    feats_.erase(feats_.begin(), feats_.begin() + static_cast<std::ptrdiff_t>((f0 - feat0_) * kBins));
    feat0_ = f0;
  }
  const size_t a0 = std::max(nfeat_ * 160 > 120 ? nfeat_ * 160 - 120 : 0, audio0_);
  if (nfeat_ > 0 && a0 > audio0_) {
    audio_.erase(audio_.begin(), audio_.begin() + static_cast<std::ptrdiff_t>(a0 - audio0_));
    audio0_ = a0;
  }
  return out;
}

std::vector<Token> StreamPass::finish() {
  const std::vector<float> pad(std::max<size_t>(e_.encoder.window() * 160, kRate), 0.f);
  std::vector<Token> out = accept(pad.data(), pad.size());
  finished_ = true;
  const std::vector<Token> more = accept(nullptr, 0);
  out.insert(out.end(), more.begin(), more.end());
  return out;
}

// ------------------------------------------------------------------------------------------------ a finished recording

namespace {
constexpr int kLong = 75;                        // frames of silence that end a sentence
constexpr size_t kMaxContext = 4 * kRate / kFrame;  // left context a later piece may ask for
}  // namespace

// Growing the buffer later frees the old one, and cudaFree waits for every thread's kernels (1-5 s stalls under load).
void Engine::reserve() {
  // feature frames of a 20 s piece, its left context and the silence after it
  constexpr int kFrames = (kCap + static_cast<int>(kMaxContext) * kFrame + kTail) / 160;
  if (encoder.on_cpu()) return;
#if defined(__APPLE__) && TARGET_OS_OSX
  // Let the first Metal INT4 recording size its arena.
  if (model.weights.precision == "int4" && encoder.on_metal()) return;
#endif
  try {
    encoder.full(std::vector<float>(static_cast<size_t>(kFrames) * kBins).data(), kFrames, 0);
  } catch (const std::exception&) {  // no room for it: the buffer grows as the pieces need
  }
}

void transcribe(Engine& engine, const float* audio, size_t n_samples, int lang, int beam,
                const std::function<bool(const std::vector<Word>&)>& piece, const ContextGraph* context) {
  const Weights& w = engine.model.weights;
  const Lang& language = w.langs[lang];
  // Borrow the recording. The VAD and decoder zero-pad the last 40 ms frame as they read it.
  const std::span<const float> x(audio, n_samples);
  const size_t n = (n_samples + kFrame - 1) / kFrame;
  std::vector<bool> flags;  // speech per frame, as far as the VAD has heard
  VadState vad;
  bool speech = false;
  size_t heard_samples = 0;
  const auto vad_at = [&](size_t offset) {
    if (offset + kVadChunk <= x.size()) return engine.vad(vad, x.data() + offset);
    std::array<float, kVadChunk> padded{};
    if (offset < x.size()) std::copy_n(x.data() + offset, x.size() - offset, padded.begin());
    return engine.vad(vad, padded.data());
  };
  const auto hear_to = [&](size_t to) {
    to = std::min(to, n);
    for (size_t f = flags.size(); f < to; ++f) {
      while (heard_samples + kVadChunk <= (f + 1) * kFrame) {
        const float p = vad_at(heard_samples);
        speech = p > w.vad_on || (speech && p > w.vad_off);
        heard_samples += kVadChunk;
      }
      flags.push_back(speech);
    }
  };
  const auto slice = [&](size_t a, size_t b) { return std::vector<bool>(flags.begin() + std::min(a, flags.size()), flags.begin() + std::min(b, flags.size())); };
  const auto frames = [&](size_t a, size_t b) {
    const size_t begin = std::min(a * kFrame, x.size());
    return x.subspan(begin, std::min(b * kFrame, x.size()) - begin);
  };
  const auto score_turn = [&](size_t a, size_t b, size_t pad = 0) {
    const auto raw = frames(a, b);
    const size_t length = (b - a + pad) * kFrame;
    if (raw.size() == length) return engine.eou(raw.data(), raw.size(), lang);
    std::vector<float> turn(raw.begin(), raw.end());
    turn.resize(length, 0.f);
    return engine.eou(turn.data(), turn.size(), lang);
  };

  size_t open0 = 0, ctx = 0, eou_tried = 0;
  bool ended = true;
  double last_end = 0;
  const size_t tail_pad = kRate / kFrame;
  const bool share = engine.model.decoder.has_head();
  while (true) {
    // the first frame of speech from open0 on, heard 10 s at a time
    size_t first = n;
    for (size_t i = open0; i < n && first == n;) {
      hear_to(i + 250);
      for (size_t f = i; f < flags.size(); ++f) {
        if (flags[f]) {
          first = f;
          break;
        }
      }
      i = flags.size();
    }
    if (first == n) return;
    const size_t cap_end = first + kCap / kFrame;
    hear_to(cap_end + 6 + tail_pad);
    size_t b = first;
    int quiet = 0;
    bool eou = false;
    std::optional<std::pair<std::vector<int64_t>, Encoded>> shared;  // the frame map and encoder output the head read
    std::optional<double> heard;                                      // and where its audio stops (s)
    while (b < n && b < cap_end && quiet < kLong) {
      quiet = b < flags.size() && flags[b] ? 0 : quiet + 1;
      ++b;
      // 0.24 s into a pause: has the speaker finished? (ended at 0.48 s of silence)
      if (quiet != 6 || !share) continue;
      const auto next = slice(b, std::min(b + 6, n));
      if (b <= eou_tried || std::any_of(next.begin(), next.end(), [](bool v) { return v; })) continue;
      eou_tried = b;
      std::optional<float> p;
      if (ctx == 0) {
        // the turn as a decoding hears it (long silences cut), up to this point of the pause
        Compressed c = compress(frames(open0, b), slice(open0, b), static_cast<int64_t>(open0));
        c.audio.resize(c.map.size() * kFrame);
        Encoded e = engine.encode(c.audio.data(), c.audio.size(), lang);
        p = engine.head(e, lang);
        if (p && *p > 0.5f) {
          shared = {std::move(c.map), std::move(e)};
          heard = static_cast<double>(b * kFrame) / kRate;
        }
      } else {
        const size_t from = std::max(open0, b >= 750 ? b - 750 : 0);
        p = score_turn(from, b);
      }
      if (p && *p > 0.5f) {
        b = std::min(b + 6, n);
        eou = true;
        break;
      }
    }
    const bool end = eou || quiet >= kLong;  // the sentence is over: a full stop if the model wrote none
    const bool cut_short = !end && b >= cap_end && b < n;
    const bool at_end = !end && b >= n;  // the audio ends inside the sentence
    const size_t a = open0 > ctx ? open0 - ctx : 0;
    std::vector<Token> tokens;
    std::vector<int64_t> map;
    if (shared) {
      tokens = engine.model.decoder.search(shared->second, lang, beam, context);
      map = std::move(shared->first);
    } else {
      Compressed c = compress(frames(a, b), slice(a, b), static_cast<int64_t>(a));
      tokens = engine.full(c.audio.data(), c.audio.size(), lang, beam, context);
      map = std::move(c.map);
    }
    if (map.empty()) tokens.clear();
    for (Token& t : tokens) t.frame = static_cast<uint32_t>(map[std::min<size_t>(t.frame, map.size() - 1)]);
    // the left context's own words are dropped
    const double o0 = static_cast<double>(open0 * kFrame) / kRate - 0.02;
    std::vector<TextWord> ws;
    for (TextWord& t : words(w.pieces, tokens, 0.0)) {
      if (t.t >= o0) ws.push_back(std::move(t));
    }
    if (heard && !ws.empty()) heard_until(ws.back(), *heard);
    size_t keep, next, next_ctx;
    if (!cut_short || ws.size() < 2) {  // a sentence end or the end of the audio
      if (end) {
        if (!ws.empty() && !is_end(ws.back().w, language)) ws.back().w = trim_trail(ws.back().w, language) + to_utf8(language.full_stop);
      } else if (at_end && !ws.empty() && open_end(ws.back().w, language)) {
        // no mark or a plain full stop: the end-of-turn head gives a full stop if the speaker had finished, "..." if not
        const size_t from = std::max(open0, b >= 750 ? b - 750 : 0);
        if (const auto p = score_turn(from, b, kPad - std::min(quiet, kPad))) {
          ws.back().w = close_word(ws.back().w, *p > 0.5f, language);
        }
      }
      keep = ws.size();
      next = b;
      next_ctx = 0;
    } else {
      size_t j = ws.size() - 1;
      while (j > 0 && !is_end(ws[j - 1].w, language)) --j;
      if (j > 0) {  // up to the last sentence end
        keep = j;
        next_ctx = kRate / kFrame;
      } else {
        keep = longest_pause(ws).value_or(ws.size() - 2) + 1;
        next_ctx = 4 * kRate / kFrame;
      }
      next = static_cast<size_t>((ws[keep - 1].te + ws[keep].t) / 2.0 / 0.04 + 0.5);
    }
    next = std::max(next, open0 + 1);
    ws.resize(keep);
    open0 = next;
    ctx = std::min(next_ctx, kMaxContext);
    eou_tried = 0;
    if (ws.empty()) continue;
    const bool sentence_over = is_end(ws.back().w, language);
    if (ended) ws.front().w = cap(ws.front().w);
    const std::vector<TextWord> timed = units(balance_quotes(std::move(ws)), language.units);
    const auto times = spans(timed, last_end, [&](int64_t f) { return f >= 0 && static_cast<size_t>(f) < flags.size() ? static_cast<int>(flags[f]) : -1; });
    if (!times.empty()) last_end = times.back().second;
    std::vector<Word> out;
    for (size_t i = 0; i < timed.size(); ++i) out.push_back({show_quotes(timed[i].w, language), times[i].first, times[i].second, timed[i].join});
    ended = sentence_over;
    if (!piece(out)) return;
  }
}

}  // namespace tinyasr
