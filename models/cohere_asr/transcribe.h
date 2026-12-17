#pragma once

#include "word_timing.h"

#include <ggml-backend.h>

#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mm_cohere_asr {

using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

class Transcriber {
 public:
  // checkpoint is the publisher checkpoint SHA-256 the converter recorded in the pack.
  Transcriber(const std::filesystem::path& path, int threads, Backend accelerator, std::string_view checkpoint);
  ~Transcriber();
  // Receives a chunk's index and its transcript: decoded so far after each of its tokens when partial text is
  // asked for, and whole, with final set, when the chunk ends.
  using ChunkText = std::function<void(size_t chunk, std::string_view text, bool final)>;
  // Transcribes one chunk of 0.02 to 35 seconds. beams is the beam search width, 1 to 8. One beam decodes greedily.
  // `progress`, when set, receives the transcript decoded so far after every generated token; with a wider beam, the
  // part every candidate transcript shares. With `timing`, also returns the timing heads' scores for the chunk.
  std::string run(std::span<const float> pcm, std::string_view language, std::string_view mode, int beams = 1,
                  const std::function<bool()>& cancelled = {},
                  const std::function<void(std::string_view)>& progress = {}, TimingScores* timing = nullptr,
                  double length_penalty = 1.0, int max_tokens = 0);
  // Runs only the encoder blocks the timing heads read, then the heads, on one chunk (forced alignment).
  TimingScores score(std::span<const float> pcm, const std::function<bool()>& cancelled = {}, bool refine = true);
  // Times the words of `text`, the transcript of one chunk, with that chunk's timing scores.
  Alignment time_words(std::string_view text, std::string_view language, const TimingScores& chunk);
  // Prepares forced alignment of `text` to a recording split into `chunks` chunks; each chunk's scores are then
  // added in order.
  std::unique_ptr<TextAligner> aligner(std::string_view text, std::string_view language, int chunks);
  // Transcribes up to kBatchChunks chunks of one recording, each 0.02 to 35 seconds long, and returns one text per
  // chunk. Their decoder steps run together, so each step reads the decoder weights once for all unfinished chunks.
  // When timing scores are requested, one destination per chunk is filled before its first text callback.
  std::vector<std::string> run_chunks(std::span<const std::span<const float>> chunks, std::string_view language,
                                      std::string_view mode, const std::function<bool()>& cancelled = {},
                                      const ChunkText& text = {}, bool partial = false,
                                      std::span<TimingScores> timing = {}, int max_tokens = 0);
  static constexpr int kMaxGeneratedTokens = 4090;
  // How many chunks run_chunks takes at once. Each holds its own decoder memory, at most 50 MB.
  static constexpr size_t kBatchChunks = 8;
  static void validate_options(std::string_view language, std::string_view mode);

 private:
  class Model;
  std::unique_ptr<Model> model_;
};

}  // namespace mm_cohere_asr
