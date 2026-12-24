#pragma once
// Decodes a long recording in parts and joins the results as one. Apart from the engine so that it is tested without
// a model.

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "vc/split_audio.h"
#include "vc/transcript.h"

namespace vc::indic {

// Decoded in one pass, a long recording loses most of its words. A caller that hands over more than the model reports
// as its limit (the server does not, a program on the C ABI can) gets it cut at quiet moments, as the server does.
// `decode(samples, count)` returns a TranscribeResult of 16 kHz audio.
template <class Decode>
auto decode_in_parts(const std::vector<float>& pcm, Decode&& decode) {
  constexpr size_t kPart = 25 * 16000, kFrame = 1280;  // an encoder frame is 80 ms
  if (pcm.size() <= kPart) return decode(pcm.data(), pcm.size());
  decltype(decode(pcm.data(), pcm.size())) all;
  for (const auto& [begin, end] : vc::split_audio(pcm, kPart, 10 * 16000)) {
    auto r = decode(pcm.data() + begin, end - begin);
    // As the server does, report the language of the last part that had words: a silent one tells nothing.
    if (!r.text.empty() || all.language.empty()) all.language = std::move(r.language);
    (all.text += vc::joint(all.text, r.text)) += r.text;
    // A part begins a new word, so that the word list matches the joined text (\xE2\x96\x81 marks one).
    if (!r.tokens.empty() && r.tokens.front().piece.find("\xE2\x96\x81") == std::string::npos)
      r.tokens.front().piece.insert(0, "\xE2\x96\x81");
    const int64_t offset = int64_t((begin + kFrame / 2) / kFrame);  // of the part, to the nearest frame
    for (auto& t : r.tokens) all.tokens.push_back({std::move(t.piece), t.f0 + offset, t.f1 + offset});
    all.frontend_ms += r.frontend_ms;
    all.encoder_ms += r.encoder_ms;
    all.decode_ms += r.decode_ms;
    all.total_ms += r.total_ms;
    all.frames += r.frames;
    all.enc_hash ^= r.enc_hash;
  }
  return all;
}

}  // namespace vc::indic
