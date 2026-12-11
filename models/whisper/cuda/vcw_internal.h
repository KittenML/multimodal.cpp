// Internal C++ interface between the CUDA engine (engine.cu) and the host-side decoding layer (transcribe.cc,
// plugin_cuda.cc): one 30-s window per request, full-audio log-mel for the seek loop, and the special-token layout.
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

#include "vcw.h"

// == engine MODE_* flags
enum { VCW_MODE_TS = 1, VCW_MODE_SAMPLE = 2, VCW_MODE_DETECT = 4, VCW_MODE_NOSPEECH = 8, VCW_MODE_GREEDY = 16 };

struct VcwWindowIn {
  const uint16_t* mel = nullptr;   // [3000][128] fp16 log-mel window, or
  const int16_t* pcm = nullptr;    // <= 30 s PCM (the board path computes the mel on the GPU)
  int n_pcm = 0;
  std::vector<int> init;           // forced tokens: [sot_prev, prompt...,] sot, lang, task[, notimestamps]; empty = board
  int sot_pos = 0;                 // index of <|startoftranscript|> in init
  int mode = 0;                    // VCW_MODE_*; 0 = beam search (beam 5), no timestamps rules
  float temp = 0.f;                // VCW_MODE_SAMPLE: temperature (> 0); best_of = 5 rows
  unsigned long long seed = 0;     // VCW_MODE_SAMPLE: Philox key
  int max_sampled = 0;             // 0 = sample_len (224), capped by n_ctx
  const std::atomic<int>* cancel = nullptr;  // != 0: the window stops at the next step boundary (rc -6)
};

struct VcwWindowOut {
  std::vector<int> tokens;         // the selected sequence's sampled tokens (timestamps included), eot excluded
  double sum_logprob = 0;          // its summed log-probability (DecodingResult.avg_logprob = sum / (len + 1))
  float no_speech = -1.f;          // VCW_MODE_NOSPEECH: softmax(logits at sot)[no_speech]
  int lang = -1;                   // VCW_MODE_DETECT: detected language token
  vcw_stats st{};
};

struct VcwTokens {
  int eot, sot, ts_begin, no_timestamps, no_speech, sot_prev, transcribe, translate, lang0, nlang, en;
  int sample_len, n_text_ctx, kv_positions;
};

// Window decode. Return codes: 0, or < 0: -1 bad args, -2 bad input, -4 prompt too long, -5 engine failure,
// -6 cancelled. Windows of all callers are batched together by the engine.
int vcw_decode_window(vcw_engine* e, const VcwWindowIn& in, VcwWindowOut& out);  // blocking
// Async: returns 0 and later calls done(rc, out) exactly once ON THE ENGINE THREAD (keep it short: hand off and
// return; never call back into a blocking vcw_* function from it); or returns < 0 and never calls done.
using VcwDone = std::function<void(int rc, VcwWindowOut&& out)>;
int vcw_decode_window_async(vcw_engine* e, const VcwWindowIn& in, VcwDone done);
// log10(clamp(mel power, 1e-10)) for every content frame of `pcm` (+ the transcribe() 30-s zero pad), and the
// global max over the padded signal (the floor is gmax - 8). Runs on the engine thread; blocking.
int vcw_full_logmel(vcw_engine* e, const float* pcm, long n, std::vector<float>& logmel, int& content, float& gmax);
int vcw_token_info(vcw_engine* e, VcwTokens* t);
// Device memory the engine holds (weights + workspaces), bytes.
long long vcw_device_bytes(vcw_engine* e);
