// The request, the song schedule against the publisher's chunk lengths, the STFT and resampler, and the WAV bundle.
// No weights.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "dsp.h"
#include "request.h"
#include "wav.h"

using namespace vc::stem_fission;

#define CHECK(x) \
  do { \
    if (!(x)) { \
      std::fprintf(stderr, "failed at line %d: %s\n", __LINE__, #x); \
      std::exit(1); \
    } \
  } while (0)

template <class F>
bool refused(F f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

std::vector<size_t> lengths(size_t samples) {
  std::vector<size_t> out;
  for (const Chunk& c : plan_song(samples, 2).chunks) out.push_back(c.length);
  return out;
}

int main() {
  CHECK(parse_request({}).stems.size() == 4 && parse_request({}).overlap == 2);
  CHECK(parse_request({{"stems", "other,vocals"}, {"quality", "highest"}}).overlap == 4);
  CHECK(refused([] { parse_request({{"stems", "piano"}}); }));
  CHECK(refused([] { parse_request({{"stems", "bass,bass"}}); }));
  CHECK(refused([] { parse_request({{"stems", "bass,"}}); }));
  CHECK(refused([] { parse_request({{"model", "v1-Large"}}); }));
  CHECK(head_of("vocals") == 3 && head_of("drums") == 0);

  CHECK(lengths(176400) == (std::vector<size_t>{176400}));
  CHECK(lengths(176401) == (std::vector<size_t>{176401, 1}));
  CHECK(lengths(352800) == (std::vector<size_t>{352800, 176400}));
  CHECK(lengths(352801) == (std::vector<size_t>{352800, 352800, 352800, 176401}));
  CHECK(plan_song(352801, 2).padding == 176400);

  // A model that gives head h the input times h + 1 must come back unchanged by the cross-fade.
  const ChunkModel scale = [](const std::vector<float>& chunk) {
    std::vector<float> out;
    for (size_t h = 0; h < kHeads; ++h)
      for (float x : chunk) out.push_back(x * static_cast<float>(h + 1));
    return out;
  };
  for (const size_t samples : {size_t{1000}, size_t{352801}, size_t{600000}})
    for (const char* quality : {"medium", "highest"}) {
      std::vector<float> song(2 * samples);
      for (size_t i = 0; i < song.size(); ++i) song[i] = std::sin(0.001f * static_cast<float>(i));
      const auto stems = separate_song(song, parse_request({{"stems", "vocals,drums"}, {"quality", quality}}), scale);
      for (size_t i = 0; i < song.size(); ++i) {
        CHECK(std::fabs(stems[0][i] - 4 * song[i]) < 1e-5f);
        CHECK(std::fabs(stems[1][i] - song[i]) < 1e-5f);
      }
    }

  std::vector<float> tone(44100);
  for (size_t i = 0; i < tone.size(); ++i) tone[i] = std::sin(0.05f * static_cast<float>(i));
  const auto spectrum = stft(tone.data(), tone.size(), 2048, 441, true);
  const auto again = istft(spectrum.data(), spectrum.size() / 1025, 2048, 441, tone.size());
  CHECK(again.size() == tone.size());
  for (size_t i = 0; i < tone.size(); ++i) CHECK(std::fabs(again[i] - tone[i]) < 1e-4f);
  CHECK(resample(tone, 44100, 44100, kSongSinc) == tone);
  const auto low = resample(tone, 44100, 24000, kEncoderSinc);
  CHECK(low.size() == 24000);
  for (size_t i = 100; i < 23900; ++i)  // the same tone on the coarser grid, away from the ends
    CHECK(std::fabs(low[i] - std::sin(0.05f * 44100.0f / 24000.0f * static_cast<float>(i))) < 1e-2f);

  const auto dir = std::filesystem::temp_directory_path() /
                   ("mm-stem-test-" + std::to_string(std::filesystem::file_time_type::clock::now()
                                                         .time_since_epoch().count()));
  const std::vector<float> planar{0.25f, -0.5f, 0.75f, 1.0f};
  write_bundle(dir / "new" / "song", 44100, {"vocals"}, {planar});  // makes the folders above it
  CHECK(std::filesystem::exists(dir / "new" / "song" / "vocals.wav"));
  std::filesystem::remove_all(dir);
  write_bundle(dir, 44100, {"vocals"}, {planar});
  std::ifstream file(dir / "vocals.wav", std::ios::binary);
  const Audio back = read_wav({std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()});
  file.close();
  CHECK(back.rate == 44100 && back.planar == planar);
  bool kept = false;
  try {
    write_bundle(dir, 44100, {"vocals"}, {planar});
  } catch (const std::runtime_error&) {
    kept = true;
  }
  CHECK(kept);
  std::filesystem::remove_all(dir);
  return 0;
}
