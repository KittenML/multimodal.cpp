#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kitten_tts08.h"

namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

using TextChunks = kt08_status (*)(const char*, char*, size_t, size_t*);
std::string text_chunks(TextChunks fn, const char* text) {
  size_t size = 0;
  require(fn(text, nullptr, 0, &size) == KT08_OK && size > 0, "chunk size query failed");
  std::vector<char> output(size);
  require(fn(text, output.data(), output.size(), &size) == KT08_OK, "chunk normalization failed");
  require(size == output.size(), "chunk size changed");
  return output.data();
}

using Tokenize = kt08_status (*)(const char*, int32_t*, size_t, size_t*);

std::vector<int32_t> tokenize(Tokenize fn, const char* text) {
  size_t count = 0;
  require(fn(text, nullptr, 0, &count) == KT08_OK, "token size query failed");
  std::vector<int32_t> ids(count);
  require(fn(text, ids.data(), ids.size(), &count) == KT08_OK, "tokenization failed");
  require(count == ids.size(), "token count changed");
  return ids;
}
}

int main() {
  try {
    // Explicit case-preserving hosted option leaves the established phone path intact.
    const char* dialogue = "Welcome back! How can I help you today?";
    require(text_chunks(kt08_text_chunks, dialogue) == "welcome back!\nhow can i help you today?",
            "existing lowercase text semantics changed");
#ifdef KT08_LEGACY_TEXT_PRESERVE_CASE_API
    require(text_chunks(kt08_legacy_text_chunks_preserve_case, dialogue) == "Welcome back!\nHow can I help you today?",
            "hosted legacy text lost case");
    require(text_chunks(kt08_legacy_text_chunks_preserve_case, "No, THANK YOU. I can wait.") == "No, THANK YOU.\nI can wait.",
            "general case preservation or sentence boundary changed");
    size_t text_capacity = 0;
    require(kt08_legacy_text_chunks_preserve_case("\xff", nullptr, 0, &text_capacity) == KT08_ERR_ARGUMENT,
            "malformed UTF-8 accepted");
    const std::string too_long(1001, 'A');
    require(kt08_legacy_text_chunks_preserve_case(too_long.c_str(), nullptr, 0, &text_capacity) == KT08_ERR_TOO_LONG,
            "existing unbroken-run bounds changed");
#endif
    // Pinned original source inserts a pad at both ends. The existing
    // ONNX-style path also inserts its ellipsis token, which remains valid.
    const char* hello = "h\xc9\x99l\xcb\x88o\xca\x8a";
    const std::vector<int32_t> old_ids{0, 50, 83, 54, 156, 57, 135, 10, 0};
    require(tokenize(kt08_phonemes_to_ids, hello) == old_ids, "existing tokenization changed");
#ifdef KT08_LEGACY_NATIVE_PARITY_API
    const std::vector<int32_t> native_ids{0, 50, 83, 54, 156, 57, 135, 0};
    require(tokenize(kt08_legacy_native_phonemes_to_ids, hello) == native_ids, "native pads or tokens differ");
    require(tokenize(kt08_legacy_native_phonemes_to_ids, "") == std::vector<int32_t>{0, 0},
            "empty native phonemes differ");
    const std::string long_phonemes(510, 'a');
    require(tokenize(kt08_legacy_native_phonemes_to_ids, long_phonemes.c_str()).size() == 512,
            "native maximum token boundary differs");
    int32_t small[1] = {123};
    size_t count = 0;
    require(kt08_legacy_native_phonemes_to_ids(hello, small, 1, &count) == KT08_ERR_ARGUMENT &&
            count == native_ids.size() && small[0] == 123, "short buffer contract differs");
    require(kt08_legacy_native_phonemes_to_ids("\xff", small, 1, &count) == KT08_ERR_ARGUMENT,
            "malformed UTF-8 accepted");
    float* audio = nullptr;
    size_t samples = 42;
    require(kt08_synthesize_legacy_raw(nullptr, native_ids.data(), native_ids.size(), nullptr, 0, 0,
                                       1.0f, &audio, &samples) == KT08_ERR_ARGUMENT &&
            !audio && samples == 0, "raw legacy argument validation differs");
#endif
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
