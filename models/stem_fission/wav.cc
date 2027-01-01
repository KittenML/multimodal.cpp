#include "wav.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <system_error>

#include "vc/wav_scan.h"

namespace fs = std::filesystem;

namespace vc::stem_fission {
namespace {

void put(std::string& out, uint32_t value, int bytes) {
  for (int i = 0; i < bytes; ++i) out.push_back(static_cast<char>(value >> (8 * i)));
}

// The layout of the publisher's save_wav (stem_fission/audio.py): an 18-byte "fmt ", "fact", "data".
void write_wav(const fs::path& path, int rate, const std::vector<float>& planar) {
  const size_t frames = planar.size() / 2;
  const uint64_t data = uint64_t{frames} * 8;
  const uint64_t riff = 4 + (8 + 18) + (8 + 4) + 8 + data;
  if (frames == 0 || riff > 0xFFFFFFFFu) throw std::runtime_error("the song does not fit a WAV file");
  std::string header = "RIFF";
  put(header, static_cast<uint32_t>(riff), 4);
  header += "WAVEfmt ";
  put(header, 18, 4);
  put(header, 3, 2);  // IEEE float
  put(header, 2, 2);  // channels
  put(header, static_cast<uint32_t>(rate), 4);
  put(header, static_cast<uint32_t>(rate) * 8, 4);
  put(header, 8, 2);
  put(header, 32, 2);
  put(header, 0, 2);
  header += "fact";
  put(header, 4, 4);
  put(header, static_cast<uint32_t>(frames), 4);
  header += "data";
  put(header, static_cast<uint32_t>(data), 4);

  std::ofstream file(path, std::ios::binary);
  file.write(header.data(), static_cast<std::streamsize>(header.size()));
  std::vector<float> block;
  for (size_t at = 0; at < frames;) {
    const size_t n = std::min<size_t>(8192, frames - at);
    block.resize(2 * n);
    for (size_t i = 0; i < n; ++i)
      for (size_t c = 0; c < 2; ++c) {
        const float x = planar[c * frames + at + i];
        if (!std::isfinite(x)) throw std::runtime_error("the output has a value that is not finite");
        block[2 * i + c] = x;
      }
    // Every target of this project is little-endian, as the file is.
    file.write(reinterpret_cast<const char*>(block.data()), static_cast<std::streamsize>(8 * n));
    at += n;
  }
  file.close();
  if (!file) throw std::runtime_error("cannot write " + path.string());
}

}  // namespace

Audio read_wav(const std::string& bytes) {
  const auto* d = reinterpret_cast<const unsigned char*>(bytes.data());
  vc_wav w;
  if (vc_wav_scan(d, bytes.size(), &w) != VC_WAV_OK || w.data_truncated)
    throw std::invalid_argument("the input is not a complete PCM or float WAV file");
  if (w.channels != 1 && w.channels != 2) throw std::invalid_argument("the input must be mono or stereo");
  const size_t frames = vc_wav_frames(&w);
  if (frames == 0) throw std::invalid_argument("the input has no audio");
  Audio audio;
  audio.rate = w.rate;
  audio.planar.resize(2 * frames);
  for (size_t i = 0, at = 0; i < frames; ++i) {
    const unsigned char* frame = vc_wav_next(d, &w, &at);
    for (int c = 0; c < 2; ++c) {
      const auto x = static_cast<float>(vc_wav_sample(frame, &w, c % w.channels));
      if (!std::isfinite(x)) throw std::invalid_argument("the input has a value that is not finite");
      audio.planar[c * frames + i] = x;
    }
  }
  return audio;
}

void write_bundle(const fs::path& dir, int rate, const std::vector<std::string>& stems,
                  const std::vector<std::vector<float>>& planar) {
  if (stems.empty() || stems.size() != planar.size()) throw std::invalid_argument("one signal per stem");
  if (fs::exists(dir)) throw std::runtime_error("the output folder exists: " + dir.string());
  fs::path partial = dir;
  partial += ".partial";
  if (partial.has_parent_path()) fs::create_directories(partial.parent_path());
  // Fails when another writer, or a killed one, left the folder; what is in it is not ours to remove.
  if (!fs::create_directory(partial)) throw std::runtime_error("the folder exists: " + partial.string());
  try {
    // Stem names come from the fixed list of request.h, so the JSON needs no escaping.
    std::string manifest = "{\"model\":\"stem-fission-v1-small\",\"format\":\"wav-f32le\",\"channels\":2,"
                           "\"sample_rate\":" + std::to_string(rate) +
                           ",\"frames\":" + std::to_string(planar[0].size() / 2) + ",\"outputs\":[";
    for (size_t s = 0; s < stems.size(); ++s) {
      if (planar[s].size() != planar[0].size()) throw std::runtime_error("the stems differ in length");
      write_wav(partial / (stems[s] + ".wav"), rate, planar[s]);
      manifest += std::string(s ? "," : "") + "{\"name\":\"" + stems[s] + "\",\"filename\":\"" + stems[s] + ".wav\"}";
    }
    std::ofstream file(partial / "manifest.json", std::ios::binary);
    file << manifest << "]}\n";
    file.close();
    if (!file) throw std::runtime_error("cannot write the manifest");
    fs::rename(partial, dir);
  } catch (...) {
    std::error_code ignored;
    fs::remove_all(partial, ignored);
    throw;
  }
}

}  // namespace vc::stem_fission
