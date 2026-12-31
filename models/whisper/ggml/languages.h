#pragma once

namespace vc::whisper {

// Whether a model of this vocabulary size has whisper.cpp's language `id`. Multilingual models up to large-v2 have 99
// languages; large-v3 and large-v3-turbo also have yue, id 99. In a smaller model that token is the translate task, so
// it must not be sent. English-only models have en, id 0, alone.
inline bool has_language(int id, int n_vocab) {
  return id >= 0 && id < (n_vocab >= 51865 ? n_vocab - 51766 : 1);
}

}  // namespace vc::whisper
