// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/session.rs): live recognition.
#include "pieces.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>

namespace tinyasr {
namespace {

constexpr int64_t SR = kRate, FR = kFrame;
constexpr int64_t kContext = 4 * SR;   // left context of every re-decode
constexpr int64_t kPause = 8;          // frames of quiet that count as a pause (0.32 s)
constexpr int64_t kRefresh = 5120;     // re-decode at least this often while there is new audio (0.32 s)
constexpr size_t kOnset = 5;           // frames of speech a re-decode waits for when a sound begins
constexpr size_t kHeard = 10;          // frames of speech behind words that stay when a re-decode writes nothing
constexpr double kSure = 1.5;          // audio a re-decode must have heard after a sentence end to freeze it (s)

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

using Ends = std::vector<std::pair<double, std::string>>;

}  // namespace

struct Session::State {
  Engine& e;
  const int lang;
  const SessionOptions opt;
  const Lang& language;
  std::unique_ptr<StreamPass> stream;
  std::vector<Token> stoks;
  std::vector<float> pending;  // input not making a whole frame yet
  std::vector<float> aud;      // kept audio, whole frames
  std::vector<bool> vf;        // their voiced flags
  double last_end = 0;
  int64_t aud0 = 0, pos = 0, open0 = 0;
  std::vector<TextWord> open, sure;  // the open words; those the re-decode before the last wrote too
  size_t heard = 0;
  int64_t full_at = 0;
  bool full_dirty = false;
  int64_t quiet = 0;
  std::vector<float> vbuf;
  VadState vst;
  bool v_on = false, spoke = false, eou = false;
  int64_t turn0 = 0;
  double gap = 0;
  int64_t ctx_len = 0;
  bool ended = true;
  size_t ntok = 0;
  int64_t dec_len = 0;
  std::string last_shown;
  bool finished = false, unfinished = false, skip_stream = false;
  std::vector<Event> ev;
  double stream_secs = 0;
  int64_t stream_aud = 0;
  Ends open_ends, prev_ends, last_frozen;

  State(Engine& engine, int l, const SessionOptions& o)
      : e(engine), lang(l), opt(o), language(engine.model.weights.langs[l]), stream(std::make_unique<StreamPass>(engine, l)) {}

  const std::vector<std::string>& pieces() const { return e.model.weights.pieces; }
  bool has_head() const { return e.model.decoder.has_head(); }
  std::optional<float> turn_eou(const std::vector<float>& x) { return e.eou(x.data(), x.size(), lang); }

  // Words out with the given texts, timed from `from` (s).
  std::vector<Word> out(const std::vector<TextWord>& ws, const std::vector<std::string>& texts, double from) {
    const int64_t f0 = aud0 / FR;
    std::vector<TextWord> named = ws;
    for (size_t i = 0; i < named.size(); ++i) named[i].w = texts[i];
    named = units(std::move(named), language.units);
    const auto times = spans(named, from, [&](int64_t f) {
      return f >= f0 && static_cast<size_t>(f - f0) < vf.size() ? static_cast<int>(vf[f - f0]) : -1;
    });
    std::vector<Word> result;
    for (size_t i = 0; i < named.size(); ++i) result.push_back({show_quotes(named[i].w, language), times[i].first, times[i].second, named[i].join});
    return result;
  }
  static std::vector<std::string> texts(const std::vector<TextWord>& ws) {
    std::vector<std::string> t;
    for (const TextWord& w : ws) t.push_back(w.w);
    return t;
  }
  std::vector<TextWord> stream_words() const { return words(pieces(), stoks, 0.0); }

  // Frames [a, b) of the kept buffer and their flags; the current frame's flag may not be stored yet (unvoiced).
  Compressed compressed(int64_t a, int64_t b, std::vector<bool>* flags) const {
    const int64_t f0 = aud0 / FR;
    const size_t na = aud.size() / FR, i = static_cast<size_t>(a - f0), j = std::min(static_cast<size_t>(b - f0), na);
    *flags = std::vector<bool>(vf.begin() + std::min(i, vf.size()), vf.begin() + std::min(j, vf.size()));
    return compress(aud.data() + i * FR, j - i, *flags, a);
  }
  std::vector<float> audio(int64_t a, int64_t b) const {
    const size_t lo = static_cast<size_t>(std::clamp<int64_t>(a - aud0, 0, static_cast<int64_t>(aud.size())));
    const size_t hi = static_cast<size_t>(std::clamp<int64_t>(b - aud0, static_cast<int64_t>(lo), static_cast<int64_t>(aud.size())));
    return {aud.begin() + lo, aud.begin() + hi};
  }

  // Keep only the audio a re-decode can still need (open region + left context).
  void trim() {
    const int64_t keep = std::max<int64_t>(open0 - kContext, 0);
    const size_t k = std::min(static_cast<size_t>(std::max<int64_t>((keep - aud0) / FR, 0)), aud.size() / static_cast<size_t>(FR));
    aud.erase(aud.begin(), aud.begin() + k * FR);
    vf.erase(vf.begin(), vf.begin() + std::min(k, vf.size()));
    aud0 += static_cast<int64_t>(k) * FR;
    // stream tokens before that too, up to a word start
    size_t first = 0;
    while (first < stoks.size() && static_cast<int64_t>(stoks[first].frame) * FR < keep) ++first;
    if (first == stoks.size()) return;
    for (size_t j = first; j >= 1; --j) {
      const uint32_t id = stoks[j].id;
      if (id < pieces().size() && pieces()[id].rfind("\xe2\x96\x81", 0) == 0) {
        stoks.erase(stoks.begin(), stoks.begin() + j);
        ntok = ntok > j ? ntok - j : 0;
        break;
      }
    }
  }

  // The frozen words go out once; the open region and the live tail on every change.
  void display() {
    const double o0 = static_cast<double>(open0) / SR;
    const double after = open.empty() ? o0 : open.back().te + 0.04;
    std::vector<TextWord> tw;
    for (TextWord& w : stream_words()) {
      if (w.t >= after && w.t >= o0) tw.push_back(std::move(w));
    }
    // the stream's copy of the re-decode's last words (timed a little later) goes
    std::optional<double> lw_te;
    std::vector<std::string> last;
    if (!open.empty()) {
      lw_te = open.back().te;
      for (size_t i = open.size() > 3 ? open.size() - 3 : 0; i < open.size(); ++i) last.push_back(norm(open[i].w));
    } else if (!last_frozen.empty()) {
      lw_te = last_frozen.back().first;
      for (const auto& [te, w] : last_frozen) last.push_back(w);
    }
    if (lw_te) {
      size_t k = 0, j = 0;
      while (k < tw.size() && tw[k].t < *lw_te + 0.8) {
        const std::string nt = norm(tw[k].w);
        const size_t chars = from_utf8(nt).size();
        size_t i = std::min(j, last.size());
        while (i < last.size() && !(last[i] == nt || (!last[i].empty() && chars >= 2 && (last[i].rfind(nt, 0) == 0 || nt.rfind(last[i], 0) == 0)))) ++i;
        if (i == last.size()) break;
        j = i + 1;
        ++k;
      }
      tw.erase(tw.begin(), tw.begin() + k);
    }
    std::vector<std::string> t = texts(open);
    if (!t.empty() && ended) t[0] = cap(t[0]);
    std::vector<Word> shown = out(open, t, last_end);
    const double from = shown.empty() ? last_end : shown.back().end;
    std::vector<Word> tail = out(tw, texts(tw), from);
    if (open.empty() && ended) {
      for (Word& w : tail) {
        const std::u32string u = from_utf8(w.text);
        if (std::any_of(u.begin(), u.end(), is_alphanumeric)) {
          w.text = cap(w.text);
          break;
        }
      }
    }
    // a pause the end-of-turn head says the speaker goes on after: "..." on the last word shown, not committed
    std::vector<Word>& marked = tail.empty() ? shown : tail;
    if (!marked.empty() && unfinished && open_end(marked.back().text, language)) marked.back().text = close_word(marked.back().text, false, language);
    std::string key;
    for (const Word& w : shown) key += w.text + " ";
    key += std::string(1, '\0') + " ";
    for (const Word& w : tail) key += w.text + " ";
    if (key != last_shown) {
      last_shown = key;
      ev.push_back({Event::kPartial, std::move(shown), std::move(tail)});
    }
  }

  void redecode(bool final_pass) {
    // left context, by how the last sentence was cut: none after an end of utterance, 1 s after a dot inside a
    // re-decode, 4 s after a forced cut mid-sentence
    const int64_t a = std::max(aud0, open0 - ctx_len) / FR, b = pos / FR;
    if (b * FR - open0 < SR / 5) return;
    std::vector<bool> flags;
    const Compressed c = compressed(a, b, &flags);
    dec_len = static_cast<int64_t>(c.map.size()) * FR;
    if (c.map.empty()) return;
    const double t0 = now();
    const int beam = opt.low_cpu && !final_pass ? 1 : opt.beam;
    std::vector<Token> tk = e.full(c.audio.data(), c.audio.size(), lang, beam, opt.context);
    const double secs = now() - t0;
    if (!skip_stream && c.audio.size() >= static_cast<size_t>(SR)) {
      if (secs / (static_cast<double>(c.audio.size()) / SR) > 0.45) {
        skip_stream = true;
        stoks.clear();
      }
    }
    gap = (skip_stream ? 1.5 : opt.low_cpu ? 3.0 : 2.0) * secs * SR;
    for (Token& t : tk) t.frame = static_cast<uint32_t>(c.map[std::min<size_t>(t.frame, c.map.size() - 1)]);
    std::vector<TextWord> prev = std::move(open);
    open.clear();
    const double o0 = static_cast<double>(open0) / SR - 0.02;
    for (TextWord& w : words(pieces(), tk, 0.0)) {
      if (w.t >= o0) open.push_back(std::move(w));
    }
    // a re-decode never takes away words that two in a row wrote; one that writes nothing keeps them if they came
    // from enough speech
    const bool wrote = !open.empty();
    const auto near = [](const TextWord& w, const std::vector<TextWord>& l) {
      return std::any_of(l.begin(), l.end(), [&](const TextWord& o) { return std::fabs(o.te - w.te) < 0.5 && norm(o.w) == norm(w.w); });
    };
    if (open.size() < prev.size()) {
      const double t1 = open.empty() ? INFINITY : open.front().t - 0.1;
      std::vector<TextWord> keep;
      for (const TextWord& w : prev) {
        if (w.te < t1 && (near(w, sure) || (open.empty() && heard >= kHeard))) keep.push_back(w);
      }
      keep.insert(keep.end(), open.begin(), open.end());
      open = std::move(keep);
    }
    if (wrote) {
      compressed(a, b, &flags);
      heard = static_cast<size_t>(std::count(flags.begin(), flags.end(), true));
    }
    std::vector<TextWord> now_sure;
    for (const TextWord& w : open) {
      if (near(w, prev)) now_sure.push_back(w);
    }
    sure = std::move(now_sure);
    Ends ends;
    for (const TextWord& w : open) {
      if (is_end(w.w, language)) ends.emplace_back(w.te, norm(w.w));
    }
    prev_ends = std::move(open_ends);
    open_ends = std::move(ends);
    full_at = b * FR;
    full_dirty = false;
    ntok = stoks.size();
    commit(false);
  }

  // The first n open words are final; the open region restarts at sample `cut`, with `ctx` samples of left context.
  void freeze(size_t n, int64_t cut, int64_t ctx) {
    if (n == 0) return;
    std::vector<TextWord> ws(open.begin(), open.begin() + n);
    if (ended) ws[0].w = cap(ws[0].w);
    ws = balance_quotes(std::move(ws));
    std::vector<Word> done = out(ws, texts(ws), last_end);
    if (!done.empty()) last_end = done.back().end;
    ev.push_back({Event::kCommit, std::move(done)});
    ended = is_end(open[n - 1].w, language);
    last_frozen.clear();
    for (size_t i = n > 3 ? n - 3 : 0; i < n; ++i) last_frozen.emplace_back(open[i].te, norm(open[i].w));
    const int64_t b = std::llround(static_cast<double>(cut) / FR) * FR;
    open.erase(open.begin(), open.begin() + n);
    open0 = b;
    ctx_len = ctx;
    trim();
  }

  void commit(bool all) {
    if (all) {
      freeze(open.size(), pos, 0);
      return;
    }
    const auto at = [&](size_t j) { return static_cast<int64_t>(std::llround((open[j].te + open[j + 1].t) / 2.0 * SR)); };
    // a sentence end that the next sentence has already followed, once the re-decode heard kSure of audio after it
    // and the one before wrote it there too
    for (size_t j = open.size() > 0 ? open.size() - 1 : 0; j-- > 0;) {
      if (!is_end(open[j].w, language)) continue;
      const bool sure_enough = static_cast<double>(full_at) / SR - open[j].te >= kSure;
      const std::string n = norm(open[j].w);
      if (!sure_enough || std::none_of(prev_ends.begin(), prev_ends.end(), [&](const auto& x) { return std::fabs(x.first - open[j].te) < 0.12 && x.second == n; })) return;
      freeze(j + 1, at(j), SR);
      return;
    }
    // no dot: when the re-decoded audio passes kCap, cut at the longest pause between words
    if (dec_len > kCap && open.size() > 1) {
      if (const auto j = longest_pause(open)) freeze(*j + 1, at(*j), kContext);
    }
  }

  // The sentence is over (end of utterance): freeze the open text, words the re-decode did not give taken from the
  // stream; a dot is added if the model wrote none.
  void end_sentence() {
    const int64_t p0 = pos - quiet * FR;  // where the pause began
    if (full_dirty || full_at < pos - FR) redecode(true);
    const double o0 = static_cast<double>(open0) / SR;
    const double after = open.empty() ? o0 : open.back().te + 0.04;
    const double lim = static_cast<double>(p0) / SR + 0.5;
    for (TextWord& w : stream_words()) {
      if (w.t >= after && w.t >= o0 && w.t < lim) open.push_back(std::move(w));
    }
    spoke = false;
    unfinished = false;
    turn0 = pos;
    if (open.empty()) {  // nothing said: done with this audio
      open0 = pos - FR;
      ctx_len = 0;
      trim();
      return;
    }
    TextWord& last = open.back();
    if (!is_end(last.w, language)) last.w = trim_trail(last.w, language) + to_utf8(language.full_stop);
    freeze(open.size(), pos - FR, 0);
  }

  int64_t eou_window() const { return (opt.low_cpu ? 10 : 30) * SR; }

  // End of audio with the last sentence open: the end-of-turn head decides between a full stop and "...".
  void close_last() {
    if (open.empty() || !open_end(open.back().w, language)) return;
    const int64_t from = std::max({aud0, turn0, pos - eou_window()});
    std::vector<float> turn = audio(from, pos);
    turn.resize(turn.size() + static_cast<size_t>((kPad - std::min<int64_t>(quiet, kPad)) * FR), 0.f);
    const auto p = turn_eou(turn);
    if (!p) return;
    ev.push_back({Event::kEou, {}, {}, static_cast<float>(pos) / SR, *p});
    if (!open.empty()) open.back().w = close_word(open.back().w, *p > 0.5f, language);
  }

  // One 40 ms frame (the last may be shorter; it is zero padded).
  void frame(const float* fr, size_t n) {
    std::vector<float> f(FR, 0.f);
    std::copy_n(fr, n, f.begin());
    aud.insert(aud.end(), f.begin(), f.end());
    pos += FR;
    if (!skip_stream) {
      const double t0 = now();
      const std::vector<Token> more = stream->accept(fr, n);
      stoks.insert(stoks.end(), more.begin(), more.end());
      stream_secs += now() - t0;
      stream_aud += FR;
      // the streaming pass alone over 55% of real time: drop it and rely on the second pass
      if (stream_aud >= SR && stream_secs / (static_cast<double>(stream_aud) / SR) > 0.55) {
        skip_stream = true;
        stoks.clear();
      }
    }
    vbuf.insert(vbuf.end(), f.begin(), f.end());
    while (vbuf.size() >= kVadChunk) {
      const float p = e.vad(vst, vbuf.data());
      vbuf.erase(vbuf.begin(), vbuf.begin() + kVadChunk);
      v_on = p > e.model.weights.vad_on || (v_on && p > e.model.weights.vad_off);
    }
    const bool voiced = v_on;
    // end of utterance: the head at 0.24 s of silence (ended at P > 0.5, frozen at 0.48 s); a "no" is asked again at
    // 0.48 s; or after 3 s of silence anyway (without the head 1.6 s)
    if (voiced) {
      spoke = true;
      eou = false;
      unfinished = false;
    } else if (spoke) {
      const int64_t q = quiet + 1;
      quiet = q;
      const bool head = has_head();
      if (head && !opt.low_cpu && q == 6) {
        const int64_t from = std::max({aud0, turn0, pos - eou_window()});
        if (const auto p = turn_eou(audio(from, pos))) {
          ev.push_back({Event::kEou, {}, {}, static_cast<float>(pos) / SR, *p});
          if (*p > 0.5f) eou = true;
          else unfinished = true;
        }
      } else if (head && q == 12) {
        bool end = eou;
        if (!end) {
          const int64_t from = std::max({aud0, turn0, pos - eou_window()});
          const std::vector<float> x = audio(from, pos);
          const double t0 = now();
          if (const auto p = turn_eou(x)) {
            if (opt.low_cpu) gap += 3.0 * (now() - t0) * SR;
            ev.push_back({Event::kEou, {}, {}, static_cast<float>(pos) / SR, *p});
            end = *p > 0.5f;
            unfinished = !end;
          }
        }
        eou = false;
        if (end) end_sentence();
      } else if (q == (head ? 75 : 40)) {
        end_sentence();
      }
      quiet = q - 1;
    }
    quiet = voiced ? 0 : quiet + 1;
    vf.push_back(voiced);
    if (voiced) full_dirty = true;
    if (stoks.size() > ntok) full_dirty = true;
    // at most ~1/3 of real time on re-decodes: the next one waits for twice the audio the last one took
    const int64_t refresh = opt.low_cpu ? kRefresh * 2 : kRefresh;
    // not on the first moments of a sound: the model guesses whole words from 40 ms of it
    bool onset = false;
    if (voiced) {
      for (size_t i = 0; i < kOnset && i < vf.size(); ++i) onset = onset || !vf[vf.size() - 1 - i];
    }
    if (full_dirty && !onset && static_cast<double>(pos - full_at) >= gap && (quiet >= kPause || pos - full_at >= refresh)) {
      redecode(false);
    }
    display();
  }
};

Session::Session(Engine& engine, int lang, const SessionOptions& options) : s_(new State(engine, lang, options)) {}
Session::~Session() { delete s_; }

std::vector<Event> Session::push(const float* x, size_t n) {
  State& s = *s_;
  if (s.finished) return {};
  s.pending.insert(s.pending.end(), x, x + n);
  const size_t whole = s.pending.size() / FR * FR;
  for (size_t i = 0; i < whole; i += FR) s.frame(s.pending.data() + i, FR);
  s.pending.erase(s.pending.begin(), s.pending.begin() + whole);
  return std::exchange(s.ev, {});
}

std::vector<Event> Session::finish() {
  State& s = *s_;
  if (s.finished) return {};
  if (!s.pending.empty()) {
    const std::vector<float> rest = std::move(s.pending);
    s.pending.clear();
    s.frame(rest.data(), rest.size());
  }
  s.finished = true;
  s.redecode(true);
  s.close_last();
  s.commit(true);
  s.stoks.clear();
  s.display();
  return std::exchange(s.ev, {});
}

}  // namespace tinyasr
