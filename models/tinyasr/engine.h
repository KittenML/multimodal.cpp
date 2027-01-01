// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/model.rs, src/file.rs, src/session.rs): the second (full-context) pass, the streaming pass,
// a finished recording (engine.cc) and a live session (session.cc).
#pragma once

#include "decode.h"

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tinyasr {

constexpr int kRate = 16000;

// A recognized word: text with punctuation and times (s from the start of the audio). join: written without a space.
struct Word {
  std::string text;
  float start = 0, end = 0;
  bool join = false;
};
void append(std::string& text, const Word& w);

// The loaded file: shared by every thread that runs it.
class Model {
 public:
  Model(const std::string& path, ggml_backend_t backend) : weights(path, backend), decoder(weights) {}
  // The index of a language code (exact, or a plain language the model has variants of); -1 if it has none.
  int language(std::string_view code) const;
  std::string languages() const;

  const Weights weights;
  const Decoder decoder;
};

// One thread's recognizer.
class Engine {
 public:
  Engine(const Model& model, ggml_backend_t backend) : model(model), encoder(model.weights, backend) {}
  // For finished recordings, before the load: GPU graph memory for the longest usual piece.
  void reserve();

  Encoded encode(const float* audio, size_t n, int lang);  // t = 0 if the audio is too short
  std::vector<Token> full(const float* audio, size_t n, int lang, int beam, const ContextGraph* context = nullptr);
  // Greedy tokens of an encoder output and P(the speaker has finished), if the file has the head.
  std::optional<float> head(const Encoded& e, int lang);
  std::optional<float> eou(const float* audio, size_t n, int lang);
  float vad(VadState& state, const float* chunk) const { return vad_chunk(model.weights.vad, state, chunk); }

  const Model& model;
  Encoder encoder;
};

// The streaming pass: audio in, tokens of the chunks it completes out.
class StreamPass {
 public:
  StreamPass(Engine& engine, int lang);
  std::vector<Token> accept(const float* x, size_t n);
  std::vector<Token> finish();  // pads with silence so the last audio goes through

 private:
  Engine& e_;
  int lang_;
  std::vector<float> audio_, feats_;
  size_t audio0_ = 0, feat0_ = 0, nfeat_ = 0, chunks_ = 0;
  EncoderState state_;
  DecoderState dec_;
  bool finished_ = false;
};

// A finished recording: piece by piece, each from the end of the last to the end of its sentence, at most 20 s, decoded
// with full context. `piece` gets each piece's words; returning false stops.
void transcribe(Engine& engine, const float* audio, size_t n, int lang, int beam,
                const std::function<bool(const std::vector<Word>&)>& piece, const ContextGraph* context = nullptr);

struct Event {
  enum Kind { kCommit, kPartial, kEou } kind;
  std::vector<Word> words{}, tail{};  // commit: words; partial: the open words and the streaming tail
  float at = 0, p = 0;            // end-of-turn head reading
};

struct SessionOptions {
  int beam = 4;
  bool low_cpu = false;
  const ContextGraph* context = nullptr;  // biases the re-decodes; outlives the session
};

// Live recognition: one streaming pass gives the live text; the open region (after the last frozen sentence) is
// decoded again with full context at every short pause and as new audio arrives.
class Session {
 public:
  Session(Engine& engine, int lang, const SessionOptions& options);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  std::vector<Event> push(const float* x, size_t n);
  std::vector<Event> finish();

 private:
  struct State;
  State* s_;
};

}  // namespace tinyasr
