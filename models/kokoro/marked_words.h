// Finds the words of a text that say how they sound: [Kokoro](/kˈOkəɹO/).
#pragma once
#include <optional>
#include <string_view>

namespace mm_kokoro {

struct MarkedWord {
  size_t open, sounds, close, end;  // "[", the first sound, the "/" after the last, and what follows the mark
};

// The next marked word at or after `from`.
inline std::optional<MarkedWord> next_marked_word(std::string_view text, size_t from) {
  constexpr size_t none = std::string_view::npos;
  for (size_t middle = from; (middle = text.find("](/", middle)) != none; middle += 3) {
    const size_t open = text.find_last_of("[]", middle - (middle > 0)), sounds = middle + 3, close = text.find('/', sounds);
    if (open == none || open < from || text[open] != '[' || open + 1 >= middle) continue;
    if (close == none || close == sounds || text.substr(close, 2) != "/)") continue;
    if (text.substr(sounds, close - sounds).find_first_of("0123456789-_&=#%") != none)
      continue;  // a link of Markdown, [Step 1](/step-1/)
    return MarkedWord{open, sounds, close, close + 2};
  }
  return std::nullopt;
}

}  // namespace mm_kokoro
