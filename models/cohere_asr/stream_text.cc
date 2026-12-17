#include "stream_text.h"

#include <algorithm>
#include <cctype>

namespace mm_cohere_asr {
namespace {

// Length of `text` without a trailing UTF-8 character that still lacks bytes.
size_t whole_characters(std::string_view text) {
  // A character takes at most four bytes, so its lead byte is one of the last four.
  for (size_t back = 1; back <= std::min<size_t>(4, text.size()); ++back) {
    const auto byte = static_cast<unsigned char>(text[text.size() - back]);
    if ((byte & 0xC0) == 0x80) continue;
    const size_t length = byte >= 0xF0 ? 4 : byte >= 0xE0 ? 3 : byte >= 0xC0 ? 2 : 1;
    return back < length ? text.size() - back : text.size();
  }
  return text.size();
}

bool is_space(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }

}  // namespace

void StreamText::next_chunk() {
  chunk_.clear();
  spaced_ = false;
}

std::string StreamText::update(std::string_view decoded, bool final) {
  // More tokens only extend a chunk's transcript. Should that ever fail, text already sent stays as it is.
  if (decoded.substr(0, chunk_.size()) != chunk_) return {};
  const size_t end = final ? decoded.size() : whole_characters(decoded);
  if (end <= chunk_.size()) return {};
  std::string delta;
  if (!spaced_) {
    // The server puts a space between two segments when neither has whitespace at the join.
    spaced_ = true;
    if (started_ && !is_space(last_) && !is_space(decoded.front())) delta = " ";
  }
  const auto added = decoded.substr(chunk_.size(), end - chunk_.size());
  chunk_ += added;
  delta += added;
  started_ = true;
  last_ = delta.back();
  return delta;
}

}  // namespace mm_cohere_asr
