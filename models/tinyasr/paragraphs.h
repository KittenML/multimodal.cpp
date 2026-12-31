// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/tinypar.rs): paragraph and line breaks between sentences, from the publisher's tinypar
// model. A break is a word "\n" or "\n\n" written without spaces around it.
#pragma once

#include "engine.h"

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

namespace tinyasr {

bool is_break(const Word& w);

// Read-only after loading; any number of threads may call it.
class ParagraphModel {
 public:
  explicit ParagraphModel(const std::string& path);
  // For each sentence, the probabilities of no break, a line break and a paragraph break before it. At most 64 at once.
  std::vector<std::array<float, 3>> probabilities(const std::vector<std::string>& sentences, const std::string& lang) const;
  float line_threshold() const { return tau_line_; }
  float paragraph_threshold() const { return tau_paragraph_; }

 private:
  const std::vector<float>& weight(const std::string& name, size_t size) const;
  void embed(const std::u32string& text, float* out) const;

  std::unordered_map<std::string, std::vector<float>> weights_;
  std::vector<std::string> languages_;
  float tau_line_ = 0, tau_paragraph_ = 0;
};

// The sentences of `words`, breaks left out. A word that starts lowercase does not start a sentence.
std::vector<std::vector<Word>> split_sentences(const std::vector<Word>& words);
std::vector<std::string> sentence_texts(const std::vector<Word>& words);

// One recording's breaks, written piece by piece as it is decoded.
class ParagraphState {
 public:
  // `words` with its breaks. `lookahead`: the sentences after it, as far as they are decoded.
  std::vector<Word> format(const ParagraphModel& model, const std::vector<Word>& words,
                           const std::vector<std::string>& lookahead, const std::string& lang);
  // Whether format() would ask the model about a sentence of `words` now: if not, it needs no lookahead.
  bool reads_lookahead(const std::vector<Word>& words) const;

 private:
  std::vector<std::string> history_;
  size_t sentences_ = 0, chars_ = 0, total_ = 0;  // of the paragraph, of the paragraph, of the recording
  bool ended_ = true;                              // the last sentence ended with end punctuation
};

// A whole live session's words with breaks, with every sentence in view.
std::vector<Word> format_all(const ParagraphModel& model, const std::vector<Word>& words, const std::string& lang);

}  // namespace tinyasr
