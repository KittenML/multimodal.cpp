// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/context.rs): context biasing. Rare words of the given text, or given phrases, get a bonus
// in the beam search while their tokens come out; a phrase left unfinished gives its bonus back.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tinyasr {

constexpr float kContextScore = 1.3f;  // the publisher's default bonus per token

// Context of a request: text to take rare words from (a title or names weigh most, then a caption, then other text),
// or phrases used as they are.
struct ContextText {
  std::string title, caption, description;
  std::vector<std::string> phrases;
  float score = kContextScore;
  bool empty() const { return title.empty() && caption.empty() && description.empty() && phrases.empty(); }
};

// An Aho-Corasick automaton over the token ids of one language. State 0 is the start.
class ContextGraph {
 public:
  // Nothing to bias toward (no phrase of 2 to 12 tokens): empty.
  static std::optional<ContextGraph> make(const std::vector<std::string>& pieces, const std::vector<uint32_t>& ids,
                                          const ContextText& text);
  // The next state after the token `id`, and what it adds to the log-probability.
  std::pair<uint16_t, float> step(uint16_t state, uint32_t id) const;
  // At the end: takes back the bonus of a phrase left unfinished.
  float finalize(uint16_t state) const { return -nodes_[state].pending; }

 private:
  struct Node {
    std::vector<std::pair<uint32_t, uint16_t>> edges;  // token -> node
    uint16_t fail = 0;
    float pending = 0;  // the bonus given along the unfinished prefix
    float output = 0;   // the bonus kept on entering the end of a phrase
    bool end = false;
  };
  uint16_t child(size_t node, uint32_t id) const;
  std::vector<Node> nodes_{1};
  std::vector<uint16_t> root_;  // token -> the node after the start, 0: none
};

// The words of `text` (title 2.0, caption 1.3, description 1.0) worth a bonus, best first, at most 32.
std::vector<std::string> context_phrases(const std::vector<std::string>& pieces, const std::vector<uint32_t>& ids,
                                         const ContextText& text);

}  // namespace tinyasr
