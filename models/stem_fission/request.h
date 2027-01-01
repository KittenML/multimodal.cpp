// The request and the song schedule of Stem Fission v1-Small, shared by the command line and an HTTP form. It follows
// stem_fission/pipeline.py and models.py of facebookresearch/stem-fission 68b464ec. No ggml here: the network is the
// ChunkModel a caller hands to separate_song().
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace vc::stem_fission {

constexpr int kSampleRate = 44100;
constexpr int kChannels = 2;
constexpr size_t kChunk = 8 * size_t{kSampleRate};
constexpr size_t kHeads = 4;
// The stems in the publisher's order of return, and in the order of the separator's output heads.
constexpr std::array<std::string_view, kHeads> kStems{"vocals", "drums", "bass", "other"};
constexpr std::array<std::string_view, kHeads> kHeadStems{"drums", "bass", "other", "vocals"};

struct Request {
  std::vector<std::string> stems;  // as asked for; the output keeps this order
  std::string quality = "medium";  // the publisher's default for v1-Small
  int overlap = 2;                 // chunks that cover each sample
};

// Fields by name: "model", "stems" (comma separated) and "quality". A form's "file" is the audio and not one of them.
// Throws std::invalid_argument with a message for the client.
Request parse_request(const std::map<std::string, std::string>& fields);

size_t head_of(std::string_view stem);  // the separator output that holds it

struct Chunk {
  size_t start, length;  // in the song with `padding` samples reflected onto each end
  bool first, last;      // no fade in / no fade out
};
struct Plan {
  size_t samples = 0, padding = 0;
  std::vector<Chunk> chunks;
};
Plan plan_song(size_t samples, int overlap);

// The cross-fade weights of one chunk.
std::vector<float> chunk_window(const Chunk& chunk);

// One chunk of the planar stereo song as the separator takes it: kChunk samples per channel, reflected on the right
// when it holds more than half a chunk, else zero. The encoder takes the chunk as it is.
std::vector<float> pad_chunk(const std::vector<float>& chunk);

// The network: planar stereo [2][length] in, planar [kHeads][2][length] out, heads in kHeadStems order.
using ChunkModel = std::function<std::vector<float>(const std::vector<float>& chunk)>;

// Planar stereo [2][samples] at kSampleRate in; one planar stereo stem of the same length per requested stem.
std::vector<std::vector<float>> separate_song(const std::vector<float>& mixture, const Request& request,
                                              const ChunkModel& model);

}  // namespace vc::stem_fission
