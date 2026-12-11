// openai-whisper transcribe() port for the CUDA backend (see transcribe.h). Line references are to
// openai-whisper 20240930 whisper/transcribe.py and whisper/decoding.py (the board pin).
#include "transcribe.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace vcw {
namespace {

constexpr int kFrames = 3000, kMels = 128, kHop = 160, kRate = 16000, kSamples = 480000;
constexpr int kInputStride = 2;                                        // N_FRAMES / n_audio_ctx
constexpr double kTimePrecision = double(kInputStride * kHop) / kRate;  // 0.02 s

// float -> IEEE half, round to nearest even (torch .to(float16)).
uint16_t f2h(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t mant = x & 0x7FFFFFu;
  const int exp = int((x >> 23) & 0xFFu);
  if (exp == 255) return uint16_t(sign | 0x7C00u | (mant ? 0x200u : 0u));
  const int e = exp - 127 + 15;
  if (e >= 31) return uint16_t(sign | 0x7C00u);
  if (e <= 0) {
    if (e < -10) return uint16_t(sign);
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - e;
    uint32_t h = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1u))) ++h;
    return uint16_t(sign | h);
  }
  uint32_t h = sign | (uint32_t(e) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;  // a carry rolls into the exponent, as it should
  return uint16_t(h);
}

std::string strip(const std::string& s) {  // Python str.strip() for the ASCII/Unicode spaces Whisper emits
  auto sp = [](unsigned char c) { return c == ' ' || (c >= 0x09 && c <= 0x0D) || c == 0x1C || c == 0x1D || c == 0x1E || c == 0x1F; };
  size_t a = 0, b = s.size();
  while (a < b && sp((unsigned char)s[a])) ++a;
  while (b > a && sp((unsigned char)s[b - 1])) --b;
  return s.substr(a, b - a);
}

uint64_t mix64(uint64_t z) {  // splitmix64 finaliser
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

}  // namespace

TranscribeJob::TranscribeJob(vcw_engine* engine, const Tokenizer* tok, Post post, TranscribeOptions opt,
                             std::vector<float> pcm, OnSegment on_segment, OnDone on_done)
    : eng_(engine), tok_(tok), post_(std::move(post)), opt_(std::move(opt)), pcm_(std::move(pcm)),
      on_segment_(std::move(on_segment)), on_done_(std::move(on_done)) {}

void TranscribeJob::start() {
  auto self = shared_from_this();
  post_([self] { self->prepare(); });
}

void TranscribeJob::finish(int rc, const std::string& message) {
  if (done_) return;
  done_ = true;
  if (rc == 0) {
    // transcribe(): text = tokenizer.decode(all_tokens[len(initial_prompt_tokens):])
    std::vector<int> t(all_tokens_.begin() + (long)std::min(initial_prompt_.size(), all_tokens_.size()), all_tokens_.end());
    res_.text = tok_->decode(t);
  }
  auto cb = std::move(on_done_);
  pcm_.clear(); pcm_.shrink_to_fit(); mel_.clear(); mel_.shrink_to_fit();
  cb(rc, message, std::move(res_));
}

// log_mel_spectrogram(audio, 128, padding=N_SAMPLES): log10 on the GPU (engine thread), floor and scaling here.
void TranscribeJob::ensure_mel() {
  if (have_mel_) return;
  int content = 0;
  float gmax = -INFINITY;
  std::vector<float> lm;
  int rc = vcw_full_logmel(eng_, pcm_.data(), (long)pcm_.size(), lm, content, gmax);
  if (rc) throw std::runtime_error("log-mel failed (" + std::to_string(rc) + ")");
  const float floor = gmax - 8.0f;
  for (float& v : lm) {
    v = std::max(v, floor);
    v = (v + 4.0f) / 4.0f;
  }
  mel_ = std::move(lm);
  mel_frames_ = (long)(mel_.size() / kMels);
  content_ = content;
  have_mel_ = true;
  // frames past mel_frames_ are log10(1e-10) = -10 before the floor
  pad_value_ = (std::max(-10.0f, floor) + 4.0f) / 4.0f;
}

std::vector<uint16_t> TranscribeJob::window_mel(long seek, long frames, bool padded) const {
  std::vector<uint16_t> w((size_t)kFrames * kMels, 0);  // pad_or_trim pads the log-mel with zeros
  for (long f = 0; f < kFrames; ++f) {
    const long src = seek + f;
    if (f < frames) {
      const float* row = mel_.data() + (size_t)src * kMels;
      for (int m = 0; m < kMels; ++m) w[(size_t)f * kMels + m] = f2h(row[m]);
    } else if (padded) {  // detect_language: pad_or_trim(mel) of the padded signal
      if (src < mel_frames_) {
        const float* row = mel_.data() + (size_t)src * kMels;
        for (int m = 0; m < kMels; ++m) w[(size_t)f * kMels + m] = f2h(row[m]);
      } else {
        const uint16_t pv = f2h(pad_value_);
        for (int m = 0; m < kMels; ++m) w[(size_t)f * kMels + m] = pv;
      }
    }
  }
  return w;
}

void TranscribeJob::prepare() {
  try {
    if (cancel_.load()) return finish(-6, "cancelled");
    const long n = (long)pcm_.size();
    res_.stats.audio_s = double(n) / kRate;
    if (n == 0) return finish(-2, "empty audio");
    content_ = n / kHop;
    // Fast path: <= 30 s of int16-exact samples (WAV s16 input) -> the GPU computes the mel per window.
    bool exact16 = n > 0 && n <= kSamples;
    if (exact16) {
      pcm16_.resize(n);
      for (long i = 0; i < n && exact16; ++i) {
        const float s = pcm_[i] * 32768.0f;
        const float r = std::nearbyint(s);
        if (s != r || r < -32768.0f || r > 32767.0f) exact16 = false;
        else pcm16_[i] = (int16_t)r;
      }
      if (!exact16) { pcm16_.clear(); pcm16_.shrink_to_fit(); }
    }
    res_.stats.fast_path = exact16;
    if (!exact16 || opt_.language.empty()) ensure_mel();
    if (!opt_.initial_prompt.empty()) {
      // initial_prompt_tokens = tokenizer.encode(" " + initial_prompt.strip())
      initial_prompt_ = tok_->encode(" " + strip(opt_.initial_prompt));
      all_tokens_ = initial_prompt_;
    }
    if (opt_.language.empty()) {
      // detect_language(pad_or_trim(mel, N_FRAMES)): one encoder pass + the sot-position logits
      std::vector<uint16_t> w = window_mel(0, std::min<long>(content_, kFrames), true);
      VcwWindowIn in;
      in.mel = w.data();
      in.init = {tok_->sot};
      in.sot_pos = 0;
      in.mode = VCW_MODE_DETECT;
      in.max_sampled = 1;
      in.cancel = &cancel_;
      auto self = shared_from_this();
      int rc = vcw_decode_window_async(eng_, in, [self](int rc2, VcwWindowOut&& out) {
        auto o = std::make_shared<VcwWindowOut>(std::move(out));
        self->post_([self, rc2, o] { self->detect_done(rc2, std::move(*o)); });
      });
      if (rc) finish(rc, "language detection submit failed");
      return;
    }
    lang_token_ = tok_->language_token(opt_.language);
    if (lang_token_ < 0) return finish(-1, "unknown language '" + opt_.language + "'");
    res_.language = tok_->language_code(lang_token_);
    next_window();
  } catch (const std::exception& e) {
    finish(-5, e.what());
  }
}

void TranscribeJob::detect_done(int rc, VcwWindowOut&& out) {
  if (rc) return finish(rc, rc == -6 ? "cancelled" : "language detection failed");
  if (out.lang < 0) return finish(-5, "language detection returned no language");
  lang_token_ = out.lang;
  res_.language = tok_->language_code(lang_token_);
  res_.stats.encode_ms += out.st.encode_ms;
  next_window();
}

void TranscribeJob::next_window() {
  if (cancel_.load()) return finish(-6, "cancelled");
  // while clip_idx < len(seek_clips): one clip (0, content_frames)
  if (seek_ >= content_) return finish(0, {});
  segment_size_ = std::min<long>(kFrames, content_ - seek_);
  res_.stats.windows++;
  attempt(0);
}

void TranscribeJob::attempt(size_t ti) {
  try {
    const double t = opt_.temperatures[ti];
    VcwWindowIn in;
    std::vector<uint16_t> w;
    if (seek_ == 0 && !pcm16_.empty()) {
      in.pcm = pcm16_.data();
      in.n_pcm = (int)pcm16_.size();
    } else {
      ensure_mel();
      w = window_mel(seek_, segment_size_, false);
      in.mel = w.data();
    }
    // DecodingTask._get_initial_tokens: [sot_prev] + prompt[-(n_ctx//2 - 1):] + sot_sequence
    std::vector<int> prompt(all_tokens_.begin() + (long)std::min(prompt_reset_since_, all_tokens_.size()), all_tokens_.end());
    if (!prompt.empty()) {
      const size_t keep = 223;
      if (prompt.size() > keep) prompt.erase(prompt.begin(), prompt.end() - (long)keep);
      in.init.push_back(tok_->sot_prev);
      in.init.insert(in.init.end(), prompt.begin(), prompt.end());
    }
    in.sot_pos = (int)in.init.size();
    in.init.push_back(tok_->sot);
    in.init.push_back(lang_token_);
    in.init.push_back(opt_.translate ? tok_->translate : tok_->transcribe);
    if (!opt_.timestamps) in.init.push_back(tok_->no_timestamps);
    in.mode = (opt_.timestamps ? VCW_MODE_TS : 0) | (opt_.use_no_speech ? VCW_MODE_NOSPEECH : 0);
    if (t > 0) {
      in.mode |= VCW_MODE_SAMPLE;
      in.temp = (float)t;
      in.seed = mix64(opt_.seed ^ mix64((uint64_t)seek_ * 1315423911ull + ti));
    } else if (opt_.beam_size == 1) {
      in.mode |= VCW_MODE_GREEDY;
    }
    in.cancel = &cancel_;
    res_.stats.attempts++;
    auto self = shared_from_this();
    int rc = vcw_decode_window_async(eng_, in, [self, ti](int rc2, VcwWindowOut&& out) {
      auto o = std::make_shared<VcwWindowOut>(std::move(out));
      self->post_([self, ti, rc2, o] { self->on_attempt(ti, rc2, std::move(*o)); });
    });
    if (rc) finish(rc, rc == -4 ? "prompt too long" : "window submit failed");
  } catch (const std::exception& e) {
    finish(-5, e.what());
  }
}

// decode_with_fallback
void TranscribeJob::on_attempt(size_t ti, int rc, VcwWindowOut&& out) {
  if (done_) return;
  if (rc) return finish(rc, rc == -6 ? "cancelled" : "window decode failed");
  res_.stats.encode_ms += out.st.encode_ms;
  res_.stats.decode_ms += out.st.decode_ms;
  res_.stats.queue_ms += out.st.queue_ms;
  res_.stats.steps += out.st.steps;
  // DecodingResult: text = tokenizer.decode(tokens).strip(); avg_logprob = sum_logprob / (len(tokens) + 1)
  const std::string text = strip(tok_->decode(out.tokens));
  const double avg_lp = out.sum_logprob / double(out.tokens.size() + 1);
  const double cr = compression_ratio(text);
  const double nsp = out.no_speech;
  bool needs = false;
  if (opt_.use_compression && cr > opt_.compression_ratio_threshold) needs = true;  // too repetitive
  if (opt_.use_logprob && avg_lp < opt_.logprob_threshold) needs = true;           // average log probability too low
  if (opt_.use_no_speech && nsp > opt_.no_speech_threshold && opt_.use_logprob && avg_lp < opt_.logprob_threshold)
    needs = false;                                                                  // silence
  if (needs && ti + 1 < opt_.temperatures.size()) {
    res_.stats.fallbacks++;
    return attempt(ti + 1);
  }
  accept(ti, out, text, avg_lp, cr);
}

void TranscribeJob::accept(size_t ti, const VcwWindowOut& out, const std::string&, double avg_lp, double cr) {
  const double temperature = opt_.temperatures[ti];
  const double nsp = out.no_speech;
  const double time_offset = double(seek_ * kHop) / kRate;
  const double segment_duration = double(segment_size_ * kHop) / kRate;
  if (opt_.use_no_speech) {  // no voice activity check
    bool skip = nsp > opt_.no_speech_threshold;
    if (opt_.use_logprob && avg_lp > opt_.logprob_threshold) skip = false;
    if (skip) {
      res_.stats.skipped++;
      seek_ += segment_size_;
      return next_window();
    }
  }
  const std::vector<int>& tokens = out.tokens;
  res_.stats.tokens += (int)tokens.size();
  const int tsb = tok_->timestamp_begin;
  auto is_ts = [&](size_t i) { return tokens[i] >= tsb; };
  auto make = [&](double start, double end, std::vector<int> toks) {
    Segment s;
    s.seek = seek_;
    s.start = start;
    s.end = end;
    s.text = tok_->decode_text(toks);
    s.tokens = std::move(toks);
    s.temperature = temperature;
    s.avg_logprob = avg_lp;
    s.compression_ratio = cr;
    s.no_speech_prob = nsp < 0 ? 0.0 : nsp;
    s.language = res_.language;
    return s;
  };
  std::vector<Segment> cur;
  const size_t n = tokens.size();
  const bool single_timestamp_ending = n >= 2 && !is_ts(n - 2) && is_ts(n - 1);
  std::vector<size_t> consecutive;  // i + 1 where tokens[i] and tokens[i + 1] are both timestamps
  for (size_t i = 0; i + 1 < n; ++i)
    if (is_ts(i) && is_ts(i + 1)) consecutive.push_back(i + 1);
  if (!consecutive.empty()) {
    std::vector<size_t> slices = consecutive;
    if (single_timestamp_ending) slices.push_back(n);
    size_t last_slice = 0;
    for (size_t cs : slices) {
      std::vector<int> sl(tokens.begin() + (long)last_slice, tokens.begin() + (long)cs);
      const int start_pos = sl.front() - tsb, end_pos = sl.back() - tsb;
      cur.push_back(make(time_offset + start_pos * kTimePrecision, time_offset + end_pos * kTimePrecision, std::move(sl)));
      last_slice = cs;
    }
    if (single_timestamp_ending) {
      seek_ += segment_size_;  // no speech after the last timestamp
    } else {
      const int last_pos = tokens[last_slice - 1] - tsb;  // ignore the unfinished segment, seek to the last timestamp
      seek_ += (long)last_pos * kInputStride;
    }
  } else {
    double duration = segment_duration;
    int last_ts = -1;
    for (size_t i = 0; i < n; ++i)
      if (is_ts(i)) last_ts = tokens[i];
    if (last_ts >= 0 && last_ts != tsb) duration = (last_ts - tsb) * kTimePrecision;  // use the last timestamp
    cur.push_back(make(time_offset, time_offset + duration, tokens));
    seek_ += segment_size_;
  }
  // if a segment is instantaneous or does not contain text, clear it
  for (auto& s : cur)
    if (s.start == s.end || strip(s.text).empty()) {
      s.text.clear();
      s.tokens.clear();
    }
  for (auto& s : cur) {
    s.id = (int)res_.segments.size();
    all_tokens_.insert(all_tokens_.end(), s.tokens.begin(), s.tokens.end());
    if (on_segment_) on_segment_(s);
    res_.segments.push_back(std::move(s));
  }
  // do not feed the prompt tokens if a high temperature was used
  if (!opt_.condition_on_previous_text || temperature > 0.5) prompt_reset_since_ = all_tokens_.size();
  next_window();
}

}  // namespace vcw
