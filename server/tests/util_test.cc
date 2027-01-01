// Unit tests for server helpers and request validation (no GPU, no network). Exit 0 = pass.
#include <array>
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "host.h"
#include "realtime.h"
#include "subtitles.h"
#include "upload_resample.h"
#include "util.h"
#include "voice_detector.h"
#include "ltx_weights.h"
#include "offload_option.h"

#ifdef MM_GGML_MEDIA
#include "latent_preview.h"
#include "png_encode.h"
#endif

static int fails = 0;
#define CHECK(c)                                                    \
  do {                                                              \
    if (!(c)) {                                                     \
      std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n"; \
      ++fails;                                                      \
    }                                                               \
  } while (0)

// Different builds can run server_util at the same time under the same temporary directory.
static const std::filesystem::path& test_directory() {
  static const auto directory = [] {
    const auto root = std::filesystem::temp_directory_path();
    std::random_device random;
    for (int attempt = 0; attempt < 32; ++attempt) {
      auto path = root / ("mm-server-util-" + std::to_string(random()));
      if (std::filesystem::create_directory(path)) return path;
    }
    throw std::runtime_error("could not create a directory for server_util");
  }();
  return directory;
}

#ifdef MM_TEST_EDGE_MP4
#include <edge-dit.h>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <future>
#include "vc/h264.h"
#include "video_input.h"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/base64.h>
}

namespace vc {
std::string encode_edge_mp4(ed_video_t video, int width, int height, int fps, bool include_audio,
                            std::shared_future<ed_video_t> complete = {});
}

// Lets a test run out of memory: larger allocations of this thread throw, as they do on a full machine.
static thread_local size_t largest_allocation = SIZE_MAX;
void* operator new(std::size_t size) {
  if (size > largest_allocation) throw std::bad_alloc();
  if (void* memory = std::malloc(size ? size : 1)) return memory;
  throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

// Chrome guesses the colours unless all four tags are set, so the file must say BT.709 and hold BT.709 values.
static void edge_mp4_colour_test() {
  constexpr int side = 64;
  std::vector<uint8_t> red(side * side * 3);
  for (size_t i = 0; i < red.size(); i += 3) red[i] = 200, red[i + 1] = 30, red[i + 2] = 20;
  ed_image_t image{side, side, 3, red.data()};
  const auto encoded = vc::encode_edge_mp4({&image, 1, nullptr, 0, 0, 0}, side, side, 24, false);
  std::vector<uint8_t> bytes(encoded.size());
  const int size = av_base64_decode(bytes.data(), encoded.c_str(), static_cast<int>(bytes.size()));
  const auto path = test_directory() / "mm_edge_mp4_colour_test.mp4";
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), size);
  AVFormatContext* file = nullptr;
  CHECK(avformat_open_input(&file, path.string().c_str(), nullptr, nullptr) == 0);
  if (!file) return;
  const auto* video = file->streams[0]->codecpar;
  CHECK(video->color_space == AVCOL_SPC_BT709 && video->color_range == AVCOL_RANGE_MPEG);
  CHECK(video->color_primaries == AVCOL_PRI_BT709 && video->color_trc == AVCOL_TRC_BT709);
  auto* decoder = avcodec_alloc_context3(avcodec_find_decoder(video->codec_id));
  auto* packet = av_packet_alloc();
  auto* frame = av_frame_alloc();
  avcodec_parameters_to_context(decoder, video);
  CHECK(avcodec_open2(decoder, nullptr, nullptr) == 0 && av_read_frame(file, packet) == 0);
  avcodec_send_packet(decoder, packet);
  avcodec_send_packet(decoder, nullptr);
  const bool decoded = avcodec_receive_frame(decoder, frame) == 0;
  CHECK(decoded);
  // BT.709 gives Y 72, Cb 107, Cr 203 for this red; BT.601 gives Y 84, Cb 98.
  constexpr int expected[] = {72, 107, 203};
  for (int plane = 0; decoded && plane < 3; ++plane) CHECK(std::abs(frame->data[plane][0] - expected[plane]) <= 3);
  av_frame_free(&frame);
  av_packet_free(&packet);
  avcodec_free_context(&decoder);
  avformat_close_input(&file);
  std::filesystem::remove(path);
}

static void edge_mp4_test() {
  constexpr int side = 32, fps = 24;
  uint8_t pixels[side * side * 3]{};
  ed_image_t frame{side, side, 3, pixels};
  float stereo[48000 / fps * 2]{};
  ed_video_t video{&frame, 1, stereo, 48000 / fps, 2, 48000};
  for (const bool include_audio : {false, true}) {
    const auto encoded = vc::encode_edge_mp4(video, side, side, fps, include_audio);
    // The sound arrives after the frames: the same file.
    std::promise<ed_video_t> complete;
    auto early = std::async(std::launch::async, vc::encode_edge_mp4, ed_video_t{&frame, 1}, side, side, fps, include_audio,
                            complete.get_future().share());
    complete.set_value(video);
    CHECK(early.get() == encoded);
    std::vector<uint8_t> bytes(encoded.size());
    const int size = av_base64_decode(bytes.data(), encoded.c_str(), static_cast<int>(bytes.size()));
    CHECK(size > 8);
    if (size <= 8) continue;
    const auto mp4 = std::string_view(reinterpret_cast<const char*>(bytes.data()), size);
    CHECK(mp4.substr(4, 4) == "ftyp");
    CHECK(mp4.find("avc1") != mp4.npos || mp4.find("mp4v") != mp4.npos);
    CHECK((mp4.find("mp4a") != mp4.npos) == include_audio);
  }
  // White noise is larger than the raw picture at OpenH264's fixed quantiser; the clip must still be written.
  constexpr int noise_side = 128;
  std::vector<uint8_t> noise(noise_side * noise_side * 3);
  std::mt19937 random;
  for (auto& value : noise) value = static_cast<uint8_t>(random());
  ed_image_t noisy{noise_side, noise_side, 3, noise.data()};
  ed_video_t clip{&noisy, 1, nullptr, 0, 0, 0};
  CHECK(!vc::encode_edge_mp4(clip, noise_side, noise_side, fps, false).empty());
  // The largest picture that OpenH264 takes, and a larger one: never MPEG-4 Part 2 instead, which no browser plays.
  if (!avcodec_find_encoder_by_name("libopenh264") && !avcodec_find_encoder_by_name("libx264")) return;
  for (const int height : {2304, 4096}) {
    std::vector<uint8_t> large(size_t(4096) * height * 3);
    ed_image_t picture{4096, uint32_t(height), 3, large.data()};
    CHECK(vc::h264_size_error(4096, height, 32).empty() == (height == 2304));
    try {
      const auto encoded = vc::encode_edge_mp4({&picture, 1, nullptr, 0, 0, 0}, 4096, height, fps, false);
      std::vector<uint8_t> bytes(encoded.size());
      const int size = av_base64_decode(bytes.data(), encoded.c_str(), static_cast<int>(bytes.size()));
      CHECK(std::string_view(reinterpret_cast<const char*>(bytes.data()), std::max(size, 0)).find("avc1") != std::string_view::npos);
    } catch (const std::runtime_error&) {
      CHECK(height == 4096);
    }
  }
}

// A clip from the engine's encoder: a red that brightens frame by frame, and a tone of `samples` stereo samples.
static std::string clip_mp4(int width, int height, int fps, int count, int samples, bool textured = false) {
  std::vector<std::vector<uint8_t>> pictures(count, std::vector<uint8_t>(width * height * 3));
  std::vector<ed_image_t> frames;
  for (int i = 0; i < count; ++i) {
    for (size_t p = 0; p < pictures[i].size(); p += 3) {
      pictures[i][p] = uint8_t(60 + 8 * i);
      pictures[i][p + 1] = uint8_t(textured ? 2 * (p / 3 % width) : 120);
      pictures[i][p + 2] = uint8_t(textured ? 2 * (p / 3 / width) : 40);
    }
    frames.push_back({uint32_t(width), uint32_t(height), 3, pictures[i].data()});
  }
  std::vector<float> stereo(samples * 2);
  for (size_t s = 0; s < stereo.size(); ++s) stereo[s] = 0.25f * std::sin(float(s / 2) * 0.0576f);
  const ed_video_t video{frames.data(), count, stereo.data(), samples, 2, 48000};
  const auto encoded = vc::encode_edge_mp4(video, width, height, fps, true);
  std::vector<uint8_t> bytes(encoded.size());
  const int size = av_base64_decode(bytes.data(), encoded.c_str(), static_cast<int>(bytes.size()));
  CHECK(size > 12);
  return std::string(reinterpret_cast<const char*>(bytes.data()), std::max(size, 0));
}

// The same packets in a new MP4: with another pixel shape, frame rate or comment, or with its video packets after the
// first `damage_after` overwritten.
struct Remux {
  AVRational shape{0, 1}, rate{0, 1};
  const char* comment = nullptr;
  int damage_after = 0;
  const char* movflags = nullptr;
};

static std::string remux(const std::string& mp4, const Remux& change) {
  const auto from = test_directory() / "mm_video_input_from.mp4";
  const auto to = test_directory() / "mm_video_input_to.mp4";
  std::ofstream(from, std::ios::binary).write(mp4.data(), mp4.size());
  AVFormatContext* in = nullptr;
  AVFormatContext* out = nullptr;
  CHECK(avformat_open_input(&in, from.string().c_str(), nullptr, nullptr) == 0 && avformat_find_stream_info(in, nullptr) >= 0);
  CHECK(avformat_alloc_output_context2(&out, nullptr, "mp4", to.string().c_str()) >= 0);
  if (!in || !out) return {};
  for (unsigned i = 0; i < in->nb_streams; ++i) {
    AVStream* stream = avformat_new_stream(out, nullptr);
    avcodec_parameters_copy(stream->codecpar, in->streams[i]->codecpar);
    stream->codecpar->codec_tag = 0;
    if (change.shape.num && stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO)
      stream->codecpar->sample_aspect_ratio = stream->sample_aspect_ratio = change.shape;
  }
  if (change.comment) av_dict_set(&out->metadata, "comment", change.comment, 0);
  AVDictionary* options = nullptr;
  if (change.movflags) av_dict_set(&options, "movflags", change.movflags, 0);
  CHECK(avio_open(&out->pb, to.string().c_str(), AVIO_FLAG_WRITE) >= 0 && avformat_write_header(out, &options) >= 0);
  av_dict_free(&options);
  AVPacket* packet = av_packet_alloc();
  int pictures = 0;
  while (av_read_frame(in, packet) == 0) {
    const AVStream* source = in->streams[packet->stream_index];
    AVRational base = source->time_base;
    if (source->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
      if (change.rate.num) {
        base = av_inv_q(change.rate);
        packet->pts = packet->dts = pictures;
        packet->duration = 1;
      }
      if (++pictures > change.damage_after && change.damage_after) {
        CHECK(av_packet_make_writable(packet) == 0);
        std::memset(packet->data, 0xff, packet->size);
      }
    }
    av_packet_rescale_ts(packet, base, out->streams[packet->stream_index]->time_base);
    CHECK(av_interleaved_write_frame(out, packet) == 0);
  }
  av_write_trailer(out);
  av_packet_free(&packet);
  avio_closep(&out->pb);
  avformat_free_context(out);
  avformat_close_input(&in);
  std::ifstream file(to, std::ios::binary);
  std::string bytes{std::istreambuf_iterator<char>(file), {}};
  std::filesystem::remove(from);
  std::filesystem::remove(to);
  return bytes;
}

// A clip from the engine's encoder comes back with its size, frame rate, frames and sound; other input is refused.
static void video_input_test() {
  constexpr int width = 128, height = 96, fps = 25, count = 21;
  const std::string mp4 = clip_mp4(width, height, fps, count, 48000 * count / fps);
  if (mp4.size() <= 12) return;
  const auto near = [](const uint8_t* rgb, int red) {
    return std::abs(rgb[0] - red) <= 6 && std::abs(rgb[1] - 120) <= 6 && std::abs(rgb[2] - 40) <= 6;
  };

  vc::SourceVideo source;
  CHECK(vc::decode_source_video(mp4, {}, source).empty());
  CHECK(source.width == width && source.height == height && source.fps == fps);
  CHECK(source.frames == count && source.padded_frames() == 25);
  CHECK(source.rate == 48000 && source.channels == 2 && source.pcm.size() == size_t(48000) * 25 / fps * 2);
  const size_t frame = size_t(width) * height * 3;
  if (source.padded_frames() == 25) {
    CHECK(near(&source.rgb[0], 60) && near(&source.rgb[20 * frame], 220));
    CHECK(std::memcmp(&source.rgb[20 * frame], &source.rgb[24 * frame], frame) == 0);  // padded with the last frame
  }
  vc::VideoRequest request;
  request.frames = 9;
  CHECK(vc::decode_source_video(mp4, request, source).empty() && source.frames == 9 && source.padded_frames() == 9);
  request.frames = 33;
  CHECK(!vc::decode_source_video(mp4, request, source).empty());
  request = {};
  request.width = request.height = 64;
  CHECK(vc::decode_source_video(mp4, request, source).empty() && source.width == 64 && source.height == 64);
  request = {};
  request.max_pixels = int64_t{width} * height * 9;
  CHECK(!vc::decode_source_video(mp4, request, source).empty());

  CHECK(!vc::decode_source_video(mp4.substr(0, mp4.size() / 2), {}, source).empty());
  CHECK(!vc::decode_source_video("", {}, source).empty());
  CHECK(!vc::decode_source_video("not a video at all", {}, source).empty());
  CHECK(!vc::decode_source_video("#EXTM3U\n#EXTINF:1,\nfile:///etc/hostname\n", {}, source).empty());
  CHECK(!vc::decode_source_video(mp4.substr(0, 32) + std::string(4000, '\x5a'), {}, source).empty());
  // Damaged bytes anywhere: an error or a clip, never a crash.
  std::mt19937 random(7);
  for (int trial = 0; trial < 200; ++trial) {
    auto broken = mp4;
    for (int i = 0; i < 16; ++i) broken[random() % broken.size()] = char(random());
    vc::decode_source_video(broken, {}, source);
  }
}

// Once the frames asked for are in, the rest of the picture is not decoded, however short the sound is. The later
// packets are damaged, so decoding them would fail. And no file is decoded for longer than it is given.
static void video_input_time_test() {
  const std::string quiet = clip_mp4(128, 96, 25, 61, 1024);  // 20 ms of sound
  Remux tail;
  tail.damage_after = 30;
  const std::string damaged = remux(quiet, tail);
  vc::SourceVideo source;
  vc::VideoRequest nine;
  nine.frames = 9;
  CHECK(vc::decode_source_video(damaged, nine, source).empty() && source.frames == 9);
  CHECK(!vc::decode_source_video(damaged, {}, source).empty());  // the damage is real
  vc::VideoRequest hurried;
  hurried.max_decode_seconds = 0;
  CHECK(vc::decode_source_video(quiet, hurried, source).find("too long") != std::string::npos);
}

// Non-square pixels are stretched to square ones; a frame rate that is not a whole number is rounded to one, and the
// sound is cut to match.
static void video_input_shape_test() {
  const std::string mp4 = clip_mp4(128, 96, 25, 21, 48000);
  vc::SourceVideo source;
  Remux wide;
  wide.shape = {2, 1};
  CHECK(vc::decode_source_video(remux(mp4, wide), {}, source).empty() && source.width == 256 && source.height == 96);
  Remux ntsc;
  ntsc.rate = {30000, 1001};
  CHECK(vc::decode_source_video(remux(mp4, ntsc), {}, source).empty() && source.fps == 30);
  CHECK(source.frames == 21 && source.pcm.size() == size_t(std::llround(25.0 / 30 * 48000)) * 2);

  // At input scale the centre crop must copy exact RGB bytes, even with padding after each decoded row.
  const auto textured = clip_mp4(96, 96, 25, 9, 1024, true);
  CHECK(vc::decode_source_video(textured, {}, source).empty());
  const bool full = source.width == 96 && source.height == 96 && source.frames == 9 && source.rgb.size() == 9 * 96 * 96 * 3;
  CHECK(full);
  if (!full) return;
  for (const auto& crop : {vc::VideoRequest{64, 96}, vc::VideoRequest{96, 64}}) {
    vc::SourceVideo part;
    CHECK(vc::decode_source_video(textured, crop, part).empty());
    CHECK(part.width == crop.width && part.height == crop.height && part.frames == 9);
    const int left = (96 - crop.width) / 2, top = (96 - crop.height) / 2;
    std::vector<uint8_t> expected;
    for (int frame = 0; frame < 9; ++frame)
      for (int y = 0; y < crop.height; ++y) {
        const auto row = source.rgb.begin() + ((frame * 96 + top + y) * 96 + left) * 3;
        expected.insert(expected.end(), row, row + crop.width * 3);
      }
    CHECK(part.rgb == expected);
  }
}

// Uploads that would take far more memory or sound than a clip needs, and running out of memory, are refused.
static void video_input_memory_test() {
  const std::string mp4 = clip_mp4(128, 96, 25, 21, 48000);
  vc::SourceVideo source;
  // A sample table that names 90 million samples: FFmpeg would take 2 GB for its index before reading one.
  for (const auto& [name, at] : {std::pair{"stsz", 12}, std::pair{"stco", 8}}) {
    auto claim = mp4;
    const auto found = claim.find(name);
    CHECK(found != std::string::npos);
    if (found == std::string::npos) continue;
    if (at == 12) claim.replace(found + 8, 4, std::string_view("\0\0\0\1", 4));  // every sample one byte
    claim.replace(found + at, 4, std::string_view("\x05\x5d\x4a\x80", 4));       // 90,000,000
    CHECK(vc::decode_source_video(claim, {}, source).find("declares more samples") != std::string::npos);
  }
  // Text that only spells the names of the tables is not one.
  Remux words;
  words.comment = "truncated firstscene stco elst stsz, and enough words after each of these names";
  CHECK(vc::decode_source_video(remux(mp4, words), {}, source).empty());

  // 120 seconds of sound at most, also when num_frames asks for more frames than that at a low frame rate.
  Remux slow;
  slow.rate = {1, 1};
  const std::string minutes = remux(clip_mp4(64, 64, 25, 129, 1024), slow);
  vc::VideoRequest many;
  many.frames = 129;
  CHECK(vc::decode_source_video(minutes, many, source).find("at most 120 frames") != std::string::npos);
  many.frames = 113;
  CHECK(vc::decode_source_video(minutes, many, source).empty() && source.frames == 113);

  largest_allocation = 100'000;  // less than three of its frames
  const auto why = vc::decode_source_video(mp4, {}, source);
  largest_allocation = SIZE_MAX;
  CHECK(why.find("not enough memory") != std::string::npos && source.rgb.empty());
}

// An MP4's big-endian numbers and boxes.
static std::string be(uint64_t value, int bytes) {
  std::string out(size_t(bytes), '\0');
  for (int i = 0; i < bytes; ++i) out[size_t(bytes - 1 - i)] = char(value >> (8 * i));
  return out;
}

static uint32_t read_be32(const std::string& file, size_t at) {
  uint32_t value = 0;
  for (int i = 0; i < 4; ++i) value = value << 8 | uint8_t(file[at + i]);
  return value;
}

static std::string box(const char* name, const std::string& body) { return be(8 + body.size(), 4) + name + body; }

// `child` as the last box of the header, which the engine's muxer writes at the end of the file.
static std::string in_header(std::string mp4, const std::string& child) {
  const size_t moov = mp4.rfind("moov") - 4;
  CHECK(moov + read_be32(mp4, moov) == mp4.size());
  mp4.replace(moov, 4, be(read_be32(mp4, moov) + child.size(), 4));
  return mp4 + child;
}

// What FFmpeg would size from a header's numbers is read the way FFmpeg reads them, in whatever shape the box has.
static void video_input_header_test() {
  const std::string mp4 = clip_mp4(128, 96, 25, 21, 48000);
  if (mp4.size() <= 12) return;
  vc::SourceVideo source;
  const auto refused = [&](const std::string& file) {
    return vc::decode_source_video(file, {}, source).find("declares more samples") != std::string::npos;
  };
  const size_t table = mp4.find("stsz") - 4;  // the picture's
  const size_t room = read_be32(mp4, table);

  // A 64-bit box header puts every field 8 bytes further on: 90 million samples where the plain form reads zero.
  for (const bool compressed : {false, true}) {
    std::string wide = be(1, 4) + (compressed ? "cmov" : "stsz") + be(room, 8) +
                       (compressed ? be(12, 4) + "dcomzlib" : be(0, 4) + be(1, 4) + be(89'000'000, 4));
    wide.resize(room);
    auto claim = mp4;
    claim.replace(table, room, wide);
    CHECK(refused(claim));
  }
  // A table in the header's last 8 bytes: FFmpeg reads its numbers from whatever follows.
  CHECK(refused(in_header(mp4, box("stsz", "")) + box("free", be(90'000'000, 4))));
  // An edit list that says it has one edit and holds 400,000: FFmpeg counts them by its size.
  CHECK(refused(in_header(mp4, box("elst", be(0, 4) + be(1, 4) + std::string(400'000 * 12, '\0')))));
  // A chunk table that names 2^30 chunks and holds 300,000, which FFmpeg reads. Each of 100 edits walks them.
  CHECK(refused(in_header(in_header(mp4, box("stco", be(0, 4) + be(1 << 30, 4) + std::string(300'000 * 4, '\0'))),
                          box("elst", be(0, 4) + be(100, 4) + std::string(100 * 12, '\0')))));
  // HEVC lists every sample the composition and sample group counts name, however few the file has.
  for (const bool composition : {true, false})
    CHECK(refused(in_header(mp4, box(composition ? "ctts" : "sbgp", be(0, 4) + (composition ? "" : "sync") + be(1, 4) +
                                                                        be(1'000'000'000, 4) + be(1, 4)))));

  // Chapters are not read, however often a track is listed for them: here the sound, which would become their titles.
  std::string listed = mp4;
  const size_t header = listed.rfind("moov") - 4, picture = listed.find("trak", header) - 4;
  const std::string chapters = box("tref", box("chap", be(2, 4) + be(2, 4)));
  listed.insert(picture + read_be32(listed, picture), chapters);
  for (const size_t at : {header, picture}) listed.replace(at, 4, be(read_be32(listed, at) + chapters.size(), 4));
  CHECK(vc::decode_source_video(listed, {}, source).empty() && !source.pcm.empty());

  // A fragmented file reads the same with a segment index as without one.
  Remux fragmented;
  fragmented.movflags = "frag_keyframe+empty_moov+default_base_moof";
  vc::SourceVideo plain;
  CHECK(vc::decode_source_video(remux(mp4, fragmented), {}, plain).empty() && plain.frames == 21);
  fragmented.movflags = "frag_keyframe+empty_moov+default_base_moof+global_sidx";
  const std::string pieces = remux(mp4, fragmented);
  CHECK(pieces.find("sidx") != std::string::npos);
  CHECK(vc::decode_source_video(pieces, {}, source).empty() && source.frames == 21);
  CHECK(source.fps == plain.fps && source.rgb == plain.rgb && source.pcm == plain.pcm);

  // A segment index can send FFmpeg on to a place inside the media data, which the check does not read. Here that is
  // a fragment FFmpeg would fail on, past a box that ends its walk from the end of the media data.
  Remux front;
  front.movflags = "faststart";
  std::string fast = remux(mp4, front);
  const size_t media = fast.find("mdat") - 4;
  CHECK(media + read_be32(fast, media) == fast.size());
  const std::string fragment = box("moof", box("traf", box("trun", be(0, 4) + be(1, 4))));
  std::string references;
  for (const size_t length : {size_t(read_be32(fast, media)), size_t(16), fragment.size()})
    references += be(length, 4) + be(0, 8);
  const std::string index = box("sidx", be(0, 4) + be(1, 4) + be(1000, 4) + be(0, 8) + be(3, 4) + references);
  for (size_t at = fast.find("stco"); at < media; at = fast.find("stco", at + 4))  // the media data moves by the index
    for (uint32_t i = 0; i < read_be32(fast, at + 8); ++i)
      fast.replace(at + 12 + i * 4, 4, be(read_be32(fast, at + 12 + i * 4) + index.size(), 4));
  const std::string led =
      fast.substr(0, media) + index + fast.substr(media) + box("free", "") + be(4, 4) + "mdat" + fragment;
  CHECK(vc::decode_source_video(led, {}, source).empty() && source.frames == 21);
}

#endif

#ifdef MM_TEST_CPU_GEMM
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "cpu_gemm.h"
#include "ggml_cpu_backend.h"

static ggml_backend_t test_cpu() {
  auto* cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  if (!cpu) throw std::runtime_error("no CPU backend");
  return cpu;
}

// Every CPU GEMM this machine can run, against a double-precision reference: a partial output panel (37 = 32 + 5), a depth
// tail (523 = 2x256 + 11), token tails for the 6, 8 and 32 row tiles, and two batches, for F32, BF16 and F16 weights.
// The FMA kernels must also give the bytes of one FMA per depth step in order, whatever the thread count.
static void cpu_gemm_test(vc::media::CpuGemm kernel, ggml_type type, int64_t tokens) {
  using vc::media::CpuGemm;
  const int64_t depth = ggml_is_quantized(type) ? 768 : 523, outputs = 37, batch = 2;  // quantised rows: whole blocks
  ggml_backend_t cpu = test_cpu();
  vc::media::set_cpu_threads(cpu, 3);
  ggml_context* inputs = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
  auto* w = ggml_new_tensor_3d(inputs, type, depth, outputs, batch);
  auto* x = ggml_new_tensor_3d(inputs, GGML_TYPE_F32, depth, tokens, batch);
  auto* buffer = ggml_backend_alloc_ctx_tensors(inputs, cpu);
  std::vector<float> wv(depth * outputs * batch), xv(depth * tokens * batch);
  for (size_t i = 0; i < wv.size(); ++i) wv[i] = std::sin(0.37f * float(i));
  for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::cos(0.11f * float(i));
  if (type == GGML_TYPE_BF16) {
    std::vector<ggml_bf16_t> narrow(wv.size());
    ggml_fp32_to_bf16_row(wv.data(), narrow.data(), int64_t(narrow.size()));
    ggml_bf16_to_fp32_row(narrow.data(), wv.data(), int64_t(wv.size()));
    ggml_backend_tensor_set(w, narrow.data(), 0, ggml_nbytes(w));
  } else if (type == GGML_TYPE_F16) {
    std::vector<ggml_fp16_t> narrow(wv.size());
    ggml_fp32_to_fp16_row(wv.data(), narrow.data(), int64_t(narrow.size()));
    ggml_fp16_to_fp32_row(narrow.data(), wv.data(), int64_t(wv.size()));
    ggml_backend_tensor_set(w, narrow.data(), 0, ggml_nbytes(w));
  } else if (ggml_is_quantized(type)) {  // the kernels must read the values of ggml's own dequantisation
    ggml_quantize_chunk(type, wv.data(), w->data, 0, outputs * batch, depth, nullptr);
    for (int64_t row = 0; row < outputs * batch; ++row)
      ggml_get_type_traits(type)->to_float(static_cast<const char*>(w->data) + row * w->nb[1], &wv[size_t(row * depth)], depth);
  } else {
    ggml_backend_tensor_set(w, wv.data(), 0, ggml_nbytes(w));
  }
  ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
  ggml_context* ops = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
  auto* y = vc::media::cpu_gemm(ops, kernel, w, x);
  auto* graph = ggml_new_graph(ops);
  ggml_build_forward_expand(graph, y);
  auto* workspace = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
  CHECK(ggml_gallocr_alloc_graph(workspace, graph) && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
  std::vector<float> yv(outputs * tokens * batch);
  ggml_backend_tensor_get(y, yv.data(), 0, ggml_nbytes(y));
  double worst = 0;
  bool same_bytes = true;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t n = 0; n < tokens; ++n) {
      for (int64_t m = 0; m < outputs; ++m) {
        double expected = 0;
        float ordered = 0;
        for (int64_t k = 0; k < depth; ++k) {
          const float a = xv[(b * tokens + n) * depth + k], c = wv[(b * outputs + m) * depth + k];
          expected += double(a) * c;
          ordered = std::fma(a, c, ordered);
        }
        const float actual = yv[(b * tokens + n) * outputs + m];
        worst = std::max(worst, std::fabs(expected - actual));
        same_bytes &= std::memcmp(&ordered, &actual, sizeof(float)) == 0;
      }
    }
  }
  CHECK(worst < 2e-3);
  if (kernel != CpuGemm::amx) CHECK(same_bytes);
  ggml_gallocr_free(workspace);
  ggml_free(ops);
  ggml_backend_buffer_free(buffer);
  ggml_free(inputs);
  ggml_backend_free(cpu);
}

// A weight rearranged into panel order at load gives the same bytes as one packed inside every product.
static void cpu_gemm_packed_weight_test(vc::media::CpuGemm kernel) {
  const int64_t depth = 544, outputs = 64, tokens = 21;
  ggml_backend_t cpu = test_cpu();
  ggml_context* inputs = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
  auto* w = ggml_new_tensor_2d(inputs, GGML_TYPE_BF16, depth, outputs);
  auto* x = ggml_new_tensor_2d(inputs, GGML_TYPE_F32, depth, tokens);
  auto* buffer = ggml_backend_alloc_ctx_tensors(inputs, cpu);
  std::vector<float> wv(depth * outputs), xv(depth * tokens);
  for (size_t i = 0; i < wv.size(); ++i) wv[i] = std::sin(0.37f * float(i));
  for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::cos(0.11f * float(i));
  ggml_fp32_to_bf16_row(wv.data(), static_cast<ggml_bf16_t*>(w->data), int64_t(wv.size()));
  ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
  std::vector<float> results[2];
  for (auto& result : results) {
    ggml_context* ops = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    auto* y = vc::media::cpu_gemm(ops, kernel, w, x);
    auto* graph = ggml_new_graph(ops);
    ggml_build_forward_expand(graph, y);
    auto* workspace = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    CHECK(ggml_gallocr_alloc_graph(workspace, graph) && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    result.resize(outputs * tokens);
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
    ggml_gallocr_free(workspace);
    ggml_free(ops);
    vc::media::cpu_gemm_pack_weight(kernel, w);  // for the second round
  }
  CHECK(vc::media::cpu_gemm_packed_weight(w));
  CHECK(std::memcmp(results[0].data(), results[1].data(), results[0].size() * sizeof(float)) == 0);
  ggml_backend_buffer_free(buffer);
  ggml_free(inputs);
  ggml_backend_free(cpu);
}

// The cache-blocked convolution against ggml's im2col followed by the same GEMM.
static void cpu_conv_test(vc::media::CpuGemm kernel, ggml_type type, int side, int stride, int padding) {
  const int64_t width = 37, height = 21, channels = 40, outputs = 35;
  ggml_backend_t cpu = test_cpu();
  ggml_context* inputs = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
  auto* w = ggml_new_tensor_4d(inputs, type, side, side, channels, outputs);
  auto* b = ggml_new_tensor_1d(inputs, GGML_TYPE_F32, outputs);
  auto* x = ggml_new_tensor_3d(inputs, GGML_TYPE_F32, width, height, channels);
  auto* buffer = ggml_backend_alloc_ctx_tensors(inputs, cpu);
  int seed = 0;
  for (auto* tensor : {b, x})
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) static_cast<float*>(tensor->data)[i] = std::sin(0.37f * float(++seed));
  std::vector<float> wv(ggml_nelements(w));
  for (auto& value : wv) value = std::sin(0.37f * float(++seed));
  if (type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(wv.data(), static_cast<ggml_bf16_t*>(w->data), int64_t(wv.size()));
  else if (type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(wv.data(), static_cast<ggml_fp16_t*>(w->data), int64_t(wv.size()));
  else std::memcpy(w->data, wv.data(), ggml_nbytes(w));
  ggml_context* ops = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
  auto* y = vc::media::cpu_conv_2d(ops, kernel, w, b, x, stride, padding);
  auto* columns = ggml_im2col(ops, w, x, stride, stride, padding, padding, 1, 1, true, GGML_TYPE_F32);
  auto* rows = vc::media::cpu_gemm(ops, kernel, ggml_reshape_2d(ops, w, side * side * channels, outputs),
                                   ggml_reshape_2d(ops, columns, columns->ne[0], columns->ne[1] * columns->ne[2]));
  auto* expected = ggml_cont(ops, ggml_transpose(ops, ggml_add(ops, rows, b)));
  auto* graph = ggml_new_graph(ops);
  ggml_build_forward_expand(graph, y);
  ggml_build_forward_expand(graph, expected);
  auto* workspace = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
  CHECK(y->ne[0] == columns->ne[1] && y->ne[1] == columns->ne[2] && y->ne[2] == outputs);
  CHECK(ggml_gallocr_alloc_graph(workspace, graph) && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
  CHECK(std::memcmp(y->data, expected->data, ggml_nbytes(y)) == 0);
  ggml_gallocr_free(workspace);
  ggml_free(ops);
  ggml_backend_buffer_free(buffer);
  ggml_free(inputs);
  ggml_backend_free(cpu);
}

static double as_bf16(double value) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(float(value))); }

// BF16 activations: the product of the rounded input, to FP32 accuracy. Quantised weights are rounded too.
static void cpu_gemm_rounded_test(vc::media::CpuGemm kernel, ggml_type type, int64_t tokens) {
  const int64_t depth = ggml_is_quantized(type) ? 2560 : 2592, outputs = 64;  // quantised rows: whole blocks
  ggml_backend_t cpu = test_cpu();
  ggml_context* inputs = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
  auto* w = ggml_new_tensor_2d(inputs, type, depth, outputs);
  auto* x = ggml_new_tensor_2d(inputs, GGML_TYPE_F32, depth, tokens);
  auto* buffer = ggml_backend_alloc_ctx_tensors(inputs, cpu);
  std::vector<float> wv(depth * outputs), xv(depth * tokens);
  std::vector<ggml_bf16_t> rounded(xv.size());
  for (size_t i = 0; i < wv.size(); ++i) wv[i] = std::sin(0.37f * float(i));
  for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::cos(0.11f * float(i));
  if (type == GGML_TYPE_BF16) {
    ggml_fp32_to_bf16_row(wv.data(), static_cast<ggml_bf16_t*>(w->data), int64_t(wv.size()));
    ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(w->data), wv.data(), int64_t(wv.size()));
  } else {
    ggml_quantize_chunk(type, wv.data(), w->data, 0, outputs, depth, nullptr);
    for (int64_t row = 0; row < outputs; ++row)
      ggml_get_type_traits(type)->to_float(static_cast<const char*>(w->data) + row * w->nb[1], &wv[size_t(row * depth)], depth);
    for (auto& value : wv) value = float(as_bf16(value));
  }
  ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
  ggml_fp32_to_bf16_row(xv.data(), rounded.data(), int64_t(xv.size()));
  ggml_bf16_to_fp32_row(rounded.data(), xv.data(), int64_t(xv.size()));
  vc::media::cpu_gemm_pack_weight(kernel, w);
  ggml_context* ops = ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
  auto* y = vc::media::cpu_gemm(ops, kernel, w, vc::media::cpu_gemm_pack_input(ops, kernel, x, true));
  auto* graph = ggml_new_graph(ops);
  ggml_build_forward_expand(graph, y);
  auto* workspace = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
  CHECK(ggml_gallocr_alloc_graph(workspace, graph) && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
  double worst = 0;
  for (int64_t n = 0; n < tokens; ++n) {
    for (int64_t m = 0; m < outputs; ++m) {
      double expected = 0;
      for (int64_t k = 0; k < depth; ++k) expected += double(xv[n * depth + k]) * wv[m * depth + k];
      worst = std::max(worst, std::fabs(expected - static_cast<const float*>(y->data)[n * outputs + m]));
    }
  }
  CHECK(worst < 2e-3);
  ggml_gallocr_free(workspace);
  ggml_free(ops);
  ggml_backend_buffer_free(buffer);
  ggml_free(inputs);
  ggml_backend_free(cpu);
}

// Attention against a double reference, with an optional cached prefix and an additive mask. In BF16 arithmetic the inputs
// and the probabilities are rounded; a probability next to a rounding boundary can go either way.
static void cpu_attention_test(vc::media::CpuGemm kernel, int64_t queries, int64_t prefix, ggml_type mask_type, bool bfloat) {
  const int64_t width = 128, heads = 3, keys = prefix + queries;
  ggml_backend_t cpu = test_cpu();
  ggml_context* inputs = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
  auto* q = ggml_new_tensor_3d(inputs, GGML_TYPE_F32, width, heads, queries);
  auto* k = ggml_new_tensor_3d(inputs, GGML_TYPE_F32, width, heads, queries);
  auto* v = ggml_new_tensor_3d(inputs, GGML_TYPE_F32, width, heads, queries);
  auto* prefix_k = prefix ? ggml_new_tensor_3d(inputs, GGML_TYPE_F32, width, prefix, heads) : nullptr;
  auto* prefix_v = prefix ? ggml_new_tensor_3d(inputs, GGML_TYPE_F32, prefix, width, heads) : nullptr;
  auto* mask = mask_type == GGML_TYPE_COUNT ? nullptr : ggml_new_tensor_2d(inputs, mask_type, keys, queries);
  auto* buffer = ggml_backend_alloc_ctx_tensors(inputs, cpu);
  int seed = 0;
  for (auto* tensor : {q, k, v, prefix_k, prefix_v})
    for (int64_t i = 0; tensor && i < ggml_nelements(tensor); ++i)
      static_cast<float*>(tensor->data)[i] = 2 * std::sin(0.37f * float(++seed));
  for (int64_t i = 0; bfloat && i < ggml_nelements(q); ++i)
    static_cast<float*>(q->data)[i] = float(as_bf16(static_cast<float*>(q->data)[i]));
  const auto blocked = [&](int64_t n, int64_t key) { return mask && key > n + 2; };
  std::vector<float> mask_row(keys);
  for (int64_t n = 0; mask && n < queries; ++n) {
    for (int64_t key = 0; key < keys; ++key) mask_row[key] = blocked(n, key) ? -INFINITY : 0.0f;
    char* row = static_cast<char*>(mask->data) + n * mask->nb[1];
    if (mask_type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(mask_row.data(), reinterpret_cast<ggml_fp16_t*>(row), keys);
    else std::memcpy(row, mask_row.data(), keys * sizeof(float));
  }
  ggml_context* ops = ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
  auto* y = vc::media::cpu_attention(ops, kernel, q, k, v, prefix_k, prefix_v, mask, bfloat);
  auto* graph = ggml_new_graph(ops);
  ggml_build_forward_expand(graph, y);
  auto* workspace = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
  CHECK(y->ne[0] == width * heads && y->ne[1] == queries);
  CHECK(ggml_gallocr_alloc_graph(workspace, graph) && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
  const auto element = [&](const ggml_tensor* tensor, int64_t i0, int64_t i1, int64_t i2) {
    const double value = static_cast<const float*>(tensor->data)[(i2 * tensor->ne[1] + i1) * tensor->ne[0] + i0];
    return bfloat ? as_bf16(value) : value;
  };
  std::vector<double> weights(keys);
  double worst = 0;
  for (int64_t h = 0; h < heads; ++h) {
    for (int64_t n = 0; n < queries; ++n) {
      double top = -INFINITY, total = 0;
      for (int64_t key = 0; key < keys; ++key) {
        double score = 0;
        for (int64_t d = 0; d < width; ++d)
          score += element(q, d, h, n) * (key < prefix ? element(prefix_k, d, key, h) : element(k, d, h, key - prefix));
        weights[key] = blocked(n, key) ? -INFINITY : score / std::sqrt(double(width));
        top = std::max(top, weights[key]);
      }
      for (auto& weight : weights) total += weight = std::exp(weight - top);
      // PyTorch rounds exponentials against the highest score up to the end of each slice of 512 keys.
      double highest = -INFINITY;
      for (int64_t key = 0; key < keys; ++key) {
        if (key % 512 == 0)
          for (int64_t i = key; i < std::min(keys, key + 512); ++i) highest = std::max(highest, std::log(weights[i]));
        if (bfloat && weights[key] > 0) weights[key] = as_bf16(weights[key] / std::exp(highest)) * std::exp(highest);
        weights[key] /= total;
      }
      for (int64_t d = 0; d < width; ++d) {
        double expected = 0;
        for (int64_t key = 0; key < keys; ++key)
          expected += weights[key] * (key < prefix ? element(prefix_v, key, d, h) : element(v, d, h, key - prefix));
        worst = std::max(worst, std::fabs(expected - double(static_cast<const float*>(y->data)[(n * heads + h) * width + d])));
      }
    }
  }
  CHECK(worst < (bfloat ? 5e-3 : 1e-4));  // an exponential next to a rounding boundary can go either way
  ggml_gallocr_free(workspace);
  ggml_free(ops);
  ggml_backend_buffer_free(buffer);
  ggml_free(inputs);
  ggml_backend_free(cpu);
}

// The fused norm and rotary embedding against the same steps in ggml.
static void cpu_rotary_test(vc::media::CpuHeadRounding rounding) {
  using vc::media::CpuHeadRounding;
  const int64_t width = 128, heads = 3, tokens = 11;
  static constexpr vc::media::CpuRotaryAxes axes{{16, 56, 56}};
  ggml_backend_t cpu = test_cpu();
  ggml_context* inputs = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
  auto* x = ggml_new_tensor_2d(inputs, GGML_TYPE_F32, width * heads, tokens);
  auto* scale = ggml_new_tensor_1d(inputs, GGML_TYPE_F32, width);
  std::array<ggml_tensor*, 3> positions{};
  for (auto*& axis : positions) axis = ggml_new_tensor_1d(inputs, GGML_TYPE_I32, tokens);
  auto* buffer = ggml_backend_alloc_ctx_tensors(inputs, cpu);
  int seed = 0;
  for (auto* tensor : {x, scale})
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) static_cast<float*>(tensor->data)[i] = 1 + std::sin(0.37f * float(++seed));
  for (int axis = 0; axis < 3; ++axis)
    for (int n = 0; n < tokens; ++n) static_cast<int32_t*>(positions[axis]->data)[n] = axis * 20 - n * 7;
  ggml_context* ops = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
  auto* y = vc::media::cpu_rotary_heads(ops, x, scale, vc::media::cpu_rotary_table(ops, positions, axes), rounding);
  const auto round = [&](ggml_tensor* value, bool on) {
    return on ? ggml_cast(ops, ggml_cast(ops, value, GGML_TYPE_BF16), GGML_TYPE_F32) : value;
  };
  const bool ends = rounding != CpuHeadRounding::none, steps = rounding == CpuHeadRounding::steps;
  auto* normalized = round(ggml_rms_norm(ops, ggml_reshape_3d(ops, round(x, ends), width, heads, tokens), 1e-6f), steps);
  normalized = round(ggml_mul(ops, normalized, scale), steps);
  ggml_tensor* expected = nullptr;
  int64_t offset = 0;
  for (size_t axis = 0; axis < 3; ++axis) {
    const int size = axis ? 56 : 16;
    auto* part = ggml_cont(ops, ggml_view_3d(ops, normalized, size, heads, tokens, normalized->nb[1], normalized->nb[2], offset * sizeof(float)));
    part = ggml_rope_ext(ops, part, positions[axis], nullptr, size, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    expected = expected ? ggml_concat(ops, expected, part, 0) : part;
    offset += size;
  }
  expected = round(expected, ends);
  auto* graph = ggml_new_graph(ops);
  ggml_build_forward_expand(graph, y);
  ggml_build_forward_expand(graph, expected);
  auto* workspace = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
  CHECK(ggml_gallocr_alloc_graph(workspace, graph) && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
  float worst = 0;
  int64_t apart = 0;  // values next to a rounding boundary can go either way
  for (int64_t i = 0; i < ggml_nelements(y); ++i) {
    const float error = std::fabs(static_cast<const float*>(y->data)[i] - static_cast<const float*>(expected->data)[i]);
    worst = std::max(worst, error);
    apart += error > 1e-4f;
  }
  CHECK(worst < (ends ? 0.07f : 1e-4f) && apart <= ggml_nelements(y) / 50);
  ggml_gallocr_free(workspace);
  ggml_free(ops);
  ggml_backend_buffer_free(buffer);
  ggml_free(inputs);
  ggml_backend_free(cpu);
}

// A transformer block's fused operations against the same block in double precision: the modulated norm, a product with
// quantised or float weights, a SwiGLU layer and the gated residual. BF16 arithmetic takes BF16 and quantised weights.
static void cpu_fused_test(vc::media::CpuGemm kernel, ggml_type type, bool bfloat) {
  const int64_t width = 768, inner = 320, tokens = 45;
  ggml_backend_t cpu = test_cpu();
  vc::media::set_cpu_threads(cpu, 3);
  ggml_context* inputs = ggml_init({12 * ggml_tensor_overhead(), nullptr, true});
  auto* hidden = ggml_new_tensor_2d(inputs, GGML_TYPE_F32, width, tokens);
  auto* table = ggml_new_tensor_2d(inputs, GGML_TYPE_F32, 3 * width, 2);
  auto* rows = ggml_new_tensor_1d(inputs, GGML_TYPE_I32, tokens);
  auto* halves = ggml_new_tensor_2d(inputs, type, width, 2 * inner);
  auto* square = ggml_new_tensor_2d(inputs, type, width, width);
  auto* down = ggml_new_tensor_2d(inputs, bfloat ? GGML_TYPE_BF16 : GGML_TYPE_F32, inner, width);
  auto* buffer = ggml_backend_alloc_ctx_tensors(inputs, cpu);
  uint32_t state = 1;
  const auto noise = [&](ggml_tensor* tensor, float size) {
    std::vector<float> values(ggml_nelements(tensor));
    for (auto& value : values) value = size * (float((state = state * 1664525u + 1013904223u) >> 8) / float(1 << 23) - 1.0f);
    if (tensor->type == GGML_TYPE_F32) {
      std::memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
    } else {
      ggml_quantize_chunk(tensor->type, values.data(), tensor->data, 0, tensor->ne[1], tensor->ne[0], nullptr);
      ggml_get_type_traits(tensor->type)->to_float(tensor->data, values.data(), int64_t(values.size()));
    }
    // Quantised weights are rounded too in BF16 arithmetic.
    if (bfloat && tensor != table) for (auto& value : values) value = float(as_bf16(value));
    return values;
  };
  auto h = noise(hidden, 1.0f), t = noise(table, 0.4f);
  if (bfloat) std::memcpy(hidden->data, h.data(), ggml_nbytes(hidden));
  if (bfloat) for (int64_t i = 0; i < ggml_nelements(table); ++i) static_cast<float*>(table->data)[i] = t[i] = float(as_bf16(t[i]));
  const auto up_gate = noise(halves, 0.06f), a = noise(square, 0.06f), d = noise(down, 0.06f);
  for (int64_t n = 0; n < tokens; ++n) static_cast<int32_t*>(rows->data)[n] = n >= 20;
  ggml_context* ops = ggml_init({24 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
  auto* features = vc::media::cpu_gemm_pack_modulated(ops, kernel, hidden, table, rows, bfloat);
  const auto half = [&](int64_t part) {
    return ggml_view_2d(ops, halves, width, inner, halves->nb[1], part * inner * halves->nb[1]);
  };
  auto* first = vc::media::cpu_gemm(ops, kernel, square, features);
  auto* second = vc::media::cpu_gemm(ops, kernel, down, vc::media::cpu_gemm_gated(ops, kernel, half(0), half(1), features, bfloat));
  auto* both = vc::media::cpu_gated_sum(ops, hidden, first, second, table, rows, bfloat);
  auto* only = vc::media::cpu_gated_sum(ops, hidden, first, nullptr, table, rows, bfloat);
  auto* graph = ggml_new_graph(ops);
  ggml_build_forward_expand(graph, both);
  ggml_build_forward_expand(graph, only);
  auto* workspace = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
  CHECK(ggml_gallocr_alloc_graph(workspace, graph) && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
  const auto round = [&](double value) { return bfloat ? as_bf16(value) : value; };
  const auto product = [&](const float* weight, const std::vector<double>& x) {
    double sum = 0;
    for (size_t k = 0; k < x.size(); ++k) sum += weight[k] * x[k];
    return round(sum);
  };
  double worst = 0;
  int64_t apart = 0;
  std::vector<double> x(width), z(inner);
  for (int64_t n = 0; n < tokens; ++n) {
    const float *row = h.data() + n * width, *shift = t.data() + (n >= 20) * 3 * width, *scale = shift + width, *gate = scale + width;
    double mean = 0, variance = 0;
    for (int64_t k = 0; k < width; ++k) mean += row[k] / double(width);
    for (int64_t k = 0; k < width; ++k) variance += (row[k] - mean) * (row[k] - mean) / double(width);
    for (int64_t k = 0; k < width; ++k)
      x[k] = round(round(round((row[k] - mean) / std::sqrt(variance + 1e-6)) * round(1.0 + scale[k])) + shift[k]);
    for (int64_t m = 0; m < inner; ++m) {
      const double g = product(up_gate.data() + m * width, x);
      z[m] = round(round(g / (1 + std::exp(-g))) * product(up_gate.data() + (inner + m) * width, x));
    }
    for (int64_t k = 0; k < width; ++k) {
      const double one = product(a.data() + k * width, x), two = product(d.data() + k * inner, z);
      const auto at = [&](const ggml_tensor* tensor) { return double(static_cast<const float*>(tensor->data)[n * width + k]); };
      const auto compare = [&](double expected, double actual) {
        const double error = std::fabs(expected - actual) / std::max(1.0, std::fabs(expected));
        worst = std::max(worst, error);
        apart += error > 1e-4;
      };
      compare(round(row[k] + round(gate[k] * round(one + two))), at(both));
      compare(round(row[k] + round(gate[k] * one)), at(only));
    }
  }
  // A value next to a rounding boundary can go either way.
  if (bfloat) CHECK(worst < 0.1 && apart <= tokens * width / 500);
  else CHECK(worst < 1e-4);
  ggml_gallocr_free(workspace);
  ggml_free(ops);
  ggml_backend_buffer_free(buffer);
  ggml_free(inputs);
  ggml_backend_free(cpu);
}

// The fused group norm against the same steps in ggml, for a pixel count that is not a whole number of vectors.
// The fused norms of the image decoders against ggml's operations.
static void cpu_image_norm_test(bool group, bool silu) {
  const int64_t width = 45, height = 27, channels = 64;
  ggml_backend_t cpu = test_cpu();
  vc::media::set_cpu_threads(cpu, 3);
  ggml_context* inputs = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
  auto* x = ggml_new_tensor_3d(inputs, GGML_TYPE_F32, width, height, channels);
  auto* w = ggml_new_tensor_3d(inputs, GGML_TYPE_F32, 1, 1, channels);
  auto* b = ggml_new_tensor_3d(inputs, GGML_TYPE_F32, 1, 1, channels);
  auto* buffer = ggml_backend_alloc_ctx_tensors(inputs, cpu);
  int seed = 0;
  for (auto* tensor : {x, w, b})
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) static_cast<float*>(tensor->data)[i] = 0.5f + std::sin(0.37f * float(++seed));
  ggml_context* ops = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
  auto* y = group ? vc::media::cpu_group_norm(ops, x, 32, w, b, silu) : vc::media::cpu_pixel_norm(ops, x, w, silu);
  auto* pixels = ggml_rms_norm(ops, ggml_cont(ops, ggml_permute(ops, x, 1, 2, 0, 3)), 1e-24f);
  auto* expected = group ? ggml_add(ops, ggml_mul(ops, ggml_group_norm(ops, x, 32, 1e-6f), w), b)
                         : ggml_mul(ops, ggml_cont(ops, ggml_permute(ops, pixels, 2, 0, 1, 3)), w);
  if (silu) expected = ggml_silu(ops, expected);
  auto* graph = ggml_new_graph(ops);
  ggml_build_forward_expand(graph, y);
  ggml_build_forward_expand(graph, expected);
  auto* workspace = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
  CHECK(ggml_gallocr_alloc_graph(workspace, graph) && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
  float worst = 0;
  for (int64_t i = 0; i < ggml_nelements(y); ++i)
    worst = std::max(worst, std::fabs(static_cast<const float*>(y->data)[i] - static_cast<const float*>(expected->data)[i]));
  CHECK(worst < 1e-5f);
  ggml_gallocr_free(workspace);
  ggml_free(ops);
  ggml_backend_buffer_free(buffer);
  ggml_free(inputs);
  ggml_backend_free(cpu);
}

static void cpu_gemm_tests() {
  using vc::media::CpuHeadRounding;
  if (vc::media::cpu_gemm_kernels().empty()) return;
  ggml_backend_load_all();
  for (const bool group : {false, true})
    for (const bool silu : {false, true}) cpu_image_norm_test(group, silu);
  for (const auto rounding : {CpuHeadRounding::none, CpuHeadRounding::ends, CpuHeadRounding::steps}) cpu_rotary_test(rounding);
  for (const auto kernel : vc::media::cpu_gemm_kernels()) {
    for (const auto type : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_K})
      for (const int64_t tokens : {2, 13, 45}) cpu_gemm_test(kernel, type, tokens);
    cpu_gemm_packed_weight_test(kernel);
    for (const auto type : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_F16}) {
      cpu_conv_test(kernel, type, 3, 1, 1);
      cpu_conv_test(kernel, type, 3, 2, 0);
      cpu_conv_test(kernel, type, 1, 1, 0);
    }
    for (const bool bfloat : {false, true}) {
      cpu_attention_test(kernel, 301, 23, GGML_TYPE_COUNT, bfloat);
      cpu_attention_test(kernel, 45, 1100, GGML_TYPE_F32, bfloat);
      cpu_attention_test(kernel, 101, 0, GGML_TYPE_F16, bfloat);
      for (const auto type : {GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) cpu_fused_test(kernel, type, bfloat);
    }
    for (const auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) cpu_fused_test(kernel, type, false);
    for (const int64_t tokens : {2, 45}) cpu_gemm_rounded_test(kernel, GGML_TYPE_BF16, tokens);
    if (vc::media::cpu_gemm_rounds(kernel))
      for (const auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_K})
        for (const int64_t tokens : {2, 45}) cpu_gemm_rounded_test(kernel, type, tokens);
  }
}
#endif

// A dev file under the distilled model id (or the reverse) loads and makes bad clips, so the weights must be told apart.
static void ltx_weights_test() {
  using namespace vc;
  using ltx_weights_detail::Row;
  const auto path = (test_directory() / "mm_ltx_weights_test.gguf").string();
  const auto identify = [&](const Row& row, uint32_t type, const std::string& prefix, bool cut = false) {
    std::string file = "GGUF";
    const auto put = [&](auto value) { file.append(reinterpret_cast<const char*>(&value), sizeof(value)); };
    const auto text = [&](const std::string& value) { put(uint64_t(value.size())), file += value; };
    put(uint32_t{3}), put(uint64_t{2}), put(uint64_t{3});
    text("general.architecture"), put(uint32_t{8}), text("ltxv");
    text("general.alignment"), put(uint32_t{4}), put(uint32_t{64});
    text("list"), put(uint32_t{9}), put(uint32_t{8}), put(uint64_t{2}), text("a"), text("bc");
    text("other"), put(uint32_t{1}), put(uint64_t{16}), put(uint32_t{0}), put(uint64_t{0});
    text(prefix + ltx_weights_detail::kTensor), put(uint32_t{2}), put(uint64_t{16}), put(uint64_t{1}), put(type), put(uint64_t{64});
    file.resize((file.size() + 63) / 64 * 64 + 64, 'x');
    for (const float value : row) {
      uint32_t bits;
      std::memcpy(&bits, &value, 4);
      if (type == 30) put(uint16_t(bits >> 16));
      else put(value);
    }
    if (cut) file.resize(file.size() - 8);
    std::ofstream(path, std::ios::binary) << file;
    return identify_ltx_weights(path);
  };
  const auto &dev = ltx_weights_detail::kDev, &distilled = ltx_weights_detail::kDistilled;
  CHECK(identify(dev, 0, "") == LtxWeights::dev && identify(distilled, 0, "") == LtxWeights::distilled);
  CHECK(identify(distilled, 30, "model.diffusion_model.") == LtxWeights::distilled);
  CHECK(identify(dev, 8, "") == LtxWeights::unknown && identify(dev, 0, "", true) == LtxWeights::unknown);
  Row mixed;
  for (size_t i = 0; i < mixed.size(); ++i) mixed[i] = (dev[i] + distilled[i]) / 2;
  CHECK(identify(mixed, 0, "") == LtxWeights::unknown);
  std::filesystem::remove(path);
  CHECK(identify_ltx_weights(path) == LtxWeights::unknown);
  CHECK(ltx_weights_detail::widen(0x3c00, false) == 1.f && ltx_weights_detail::widen(0xc200, false) == -3.f &&
        ltx_weights_detail::widen(0x0001, false) == std::ldexp(1.f, -24));
}

#ifdef MM_GGML_MEDIA
// The red and green planes are two frames apart. Smooth each channel separately, repeating edge pixels.
static void preview_test() {
  const float latent[] = {64, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 128};
  const float weights[] = {1, 0, 0, 0, 1, 0, 0, 0, 9};
  const uint8_t rgb[] = {49, 2, 9, 7, 14, 9, 7, 14, 9, 1, 98, 9};
  CHECK(vc::preview_png(latent, 8, 2, 2, {2, 1, weights, 0}) == vc::base64(vc::encode_png(rgb, 2, 2, 3)));
}

// Pick the upper left, centre (second channel) and lower right cells as we slide across and start a new row.
static void preview_neighbours_test() {
  const float latent[] = {1, 2, 3, 4, 5, 6, 99, 99, 11, 12, 13, 14, 15, 16};
  float weights[3 * 19] = {};  // nine cells, two channels and a bias
  weights[0] = weights[19 + 9] = weights[38 + 16] = 1;
  const uint8_t rgb[] = {1, 11, 5, 1, 12, 6, 2, 13, 6, 1, 14, 5, 1, 15, 6, 2, 16, 6};
  CHECK(vc::preview_png(latent, 8, 3, 2, {2, 1, weights}) == vc::base64(vc::encode_png(rgb, 3, 2, 3)));
}

// libpng reads back the pixels of pictures with one strip and with several.
static void png_test() {
  std::mt19937 random(1);
  for (const int channels : {3, 4}) {
    for (const unsigned height : {1u, 63u, 130u, 517u}) {
      const unsigned width = height == 1 ? 1 : 67;
      std::vector<uint8_t> pixels(size_t(width) * height * channels), read(pixels.size());
      for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i / 50 + random() % (i / width % 40 + 1));
      const auto packed = vc::encode_png(pixels.data(), width, height, channels);
      png_image image{};
      image.version = PNG_IMAGE_VERSION;
      CHECK(png_image_begin_read_from_memory(&image, packed.data(), packed.size()));
      CHECK(image.width == width && image.height == height);
      image.format = channels == 4 ? PNG_FORMAT_RGBA : PNG_FORMAT_RGB;
      CHECK(png_image_finish_read(&image, nullptr, read.data(), 0, nullptr) && read == pixels);
    }
  }
}

// A text chunk joins a picture in base64 without changing a byte of it, at any text length.
static void png_text_test() {
  const uint8_t dot[3] = {1, 2, 3};
  const auto packed = vc::encode_png(dot, 1, 1, 3), before = vc::base64(packed);
  for (const std::string text : {"{}", "{ }", "{  }", "{\"prompt\":\"\xc3\xa9\"}"}) {
    auto after = before;
    vc::add_png_text(after, "multimodal", text);
    CHECK(after.size() > before.size() && after.substr(0, 44) == before.substr(0, 44));
    const auto joined = after.substr(44, after.size() - before.size());
    CHECK(after.substr(44 + joined.size()) == before.substr(44) && joined.find('=') == std::string::npos);
    std::string data = "iTXtmultimodal";
    data.append(5, '\0') += text;
    while ((data.size() + 8) % 3) data += ' ';
    CHECK(joined == vc::base64(vc::png_chunk(data)));
  }
  std::string other = vc::base64("not a picture, though long enough to look at the start of it");
  const auto same = other;
  vc::add_png_text(other, "multimodal", "{}");
  CHECK(other == same);
}
#endif

static void model_text_json_test() {
  // Model text that is not UTF-8 must give an answer, not an exception.
  const nlohmann::json cut = {{"text", "a\xe0\xa4"}}, fine = {{"text", " \xe0\xa4\x95 \"b\""}};
  CHECK(nlohmann::json::parse(vc::dump_text(cut))["text"] == "a\xef\xbf\xbd");
  CHECK(vc::dump_text(fine) == fine.dump());
}

static void client_json_test() {
  const auto nested = [](int levels) { return std::string(levels, '[') + std::string(levels, ']'); };
  CHECK(vc::parse_client_json(nested(64)).is_array());
  for (const int levels : {65, 1000000}) CHECK(vc::parse_client_json(nested(levels)).is_discarded());
  std::string wide = "[";
  for (int i = 0; i < 1000; ++i) wide += "[{}],";
  CHECK(vc::parse_client_json(wide + "1]").size() == 1001);  // side by side is not deeper
  // Brackets in a string are text; a quote ends it only after an even number of backslashes.
  const std::string many(100, '{');
  CHECK(vc::parse_client_json("[\"\", \"" + many + "\", \"\\\"" + many + "\", \"\\\\\"]").size() == 4);
  CHECK(vc::parse_client_json("[\"\\\\\"," + nested(64) + "]").is_discarded());
  for (const char* broken : {"", "[", "\"", "\"\\\"", "]]", "{\"a\"}"}) CHECK(vc::parse_client_json(broken).is_discarded());
}

static void subtitle_test() {
  const auto lines = [](std::vector<std::tuple<double, double, std::string>> spoken, std::vector<std::pair<double, double>> quiet = {}) {
    nlohmann::json segments = nlohmann::json::array();
    for (const auto& [start, end, text] : spoken) segments.push_back({{"start", start}, {"end", end}, {"text", text}});
    std::vector<vc::AudioPiece> pauses;
    for (const auto& [begin, end] : quiet) pauses.push_back({size_t(begin * 16000), size_t(end * 16000)});
    std::string out;
    for (const auto& line : vc::subtitle_lines(segments, pauses))
      out += vc::fmt_ts(line.start, '.').substr(6) + " " + vc::fmt_ts(line.end, '.').substr(6) + " " + line.text + "|";
    return out;
  };
  // What fits stays as it is, without the space that some models put first. A lone "Mr." joins what follows.
  CHECK(lines({{0, 2, " Good morning."}, {3, 5, " How are you?"}, {6, 7, " "}}, {{0, 1}, {4, 5}}) ==
        "00.000 02.000 Good morning.|03.000 05.000 How are you?|");
  CHECK(lines({{0, 0.4, "Mr."}, {0.5, 3, " Fox is here."}}) == "00.000 03.000 Mr. Fox is here.|");
  // Without a pause, a line takes its share of the time. With one that fits, it starts there and the last one ends there.
  const std::string a(40, 'a'), b(40, 'b'), c = "Mr. " + std::string(35, 'c') + ".", d(40, 'd');
  const std::string text = a + " " + b + ". " + c + " " + d + ".";
  CHECK(lines({{0, 16.2, text}}) == "00.000 08.100 " + a + "\n" + b + ".|08.100 16.200 " + c + "\n" + d + ".|");
  CHECK(lines({{0, 16.2, text}}, {{0, 0.5}, {2, 2.2}, {8.5, 9}, {15, 16.2}}) ==
        "00.500 08.500 " + a + "\n" + b + ".|09.000 15.000 " + c + "\n" + d + ".|");
  // Without any voice in the recording, the lines share the segment. No line ends before it starts.
  const auto sung = lines({{0, 16.2, text}}, {{0, 16.2}});
  CHECK(sung.find("00.000 0") == 0 && sung.find(" 16.200 ") != std::string::npos);
  CHECK(sung == lines({{0, 16.2, text}}, {{0, 8}, {8, 16.2}}));
  // Segments that overlap keep the later end.
  CHECK(lines({{0, 0.9, "Mr."}, {0.4, 0.6, "Fox."}}) == "00.000 00.900 Mr. Fox.|");
  // Chinese has no spaces, its letters are twice as wide, and a line does not begin with a comma.
  std::string han, row;
  for (int i = 0; i < 21; ++i) row += "\xe4\xb8\x80";
  for (int i = 0; i < 41; ++i) han += "\xe4\xb8\x80";
  CHECK(lines({{0, 9, han + "\xef\xbc\x8c" + row}}).find("|") != std::string::npos);
  CHECK(lines({{0, 9, han + "\xef\xbc\x8c" + row}}).find("|\xef\xbc\x8c") == std::string::npos);
  // Hours without a break, a word that is longer than a line, and bytes that are no text end well too.
  std::string words;
  std::vector<std::pair<double, double>> many;
  for (int i = 0; i < 30000; ++i) words += "word ";
  for (int i = 0; i < 6000; ++i) many.push_back({2 * i + 1.5, 2 * i + 1.9});
  CHECK(lines({{0, 12000, words}}, many).size() > words.size());
  CHECK(lines({{0, 9, std::string(200, 'a')}}).find(std::string(84, 'a') + "|") != std::string::npos);
  CHECK(!lines({{0, 9, std::string(200, '\xe4')}}).empty());
}

static void speech_finder_limits_test() {
  const auto normal = vc::SpeechFinder::limits();
  const auto explicit_default = vc::SpeechFinder::limits(0.5f);
  CHECK(normal.start == 0.5f && normal.end == 0.35f);
  CHECK(explicit_default.start == normal.start && explicit_default.end == normal.end);
  const auto changed = vc::SpeechFinder::limits(0.7f);
  CHECK(changed.start == 0.7f && changed.end == 0.7f - 0.15f);
  CHECK(vc::SpeechFinder::valid_threshold(0));
  CHECK(!vc::SpeechFinder::valid_threshold(-0.01));
  CHECK(vc::SpeechFinder::limits(0.1f).end == 0.05f);
  CHECK(vc::SpeechFinder::limits(0.f).end == 0.f);
  CHECK(vc::SpeechFinder::valid_threshold(1));
  CHECK(!vc::SpeechFinder::valid_threshold(1.01));
  CHECK(!vc::SpeechFinder::valid_threshold(std::numeric_limits<double>::infinity()));
  CHECK(!vc::SpeechFinder::valid_threshold(std::numeric_limits<double>::quiet_NaN()));
  vc::VoiceDetector detector;
  vc::SpeechFinder base(detector, 512), explicit_base(detector, 512, 0.5f), high(detector, 512, 0.7f);
  for (int i = 0; i < 8; ++i) {
    CHECK(base.next_probability(0.6f) == explicit_base.next_probability(0.6f));
    CHECK(high.next_probability(0.6f) == vc::SpeechFinder::Change::kNone);
  }
  CHECK(base.speaking() && explicit_base.speaking() && !high.speaking());
  CHECK(base.next_probability(0.4f) == vc::SpeechFinder::Change::kNone);  // hysteresis holds
  CHECK(base.next_probability(0.2f) == vc::SpeechFinder::Change::kNone);
  CHECK(base.next_probability(0.2f) == vc::SpeechFinder::Change::kEnded);
  vc::SpeechFinder low(detector, 512, 0.1f);
  for (int i = 0; i < 8; ++i) low.next_probability(0.12f);
  CHECK(low.speaking());
  CHECK(low.next_probability(0.08f) == vc::SpeechFinder::Change::kNone);
  CHECK(low.next_probability(0.04f) == vc::SpeechFinder::Change::kNone);
  CHECK(low.next_probability(0.04f) == vc::SpeechFinder::Change::kEnded);
}

// The expected times are silero-vad's get_speech_timestamps_from_probs(..., return_seconds=True) on the same values.
static void speech_timestamps_test() {
  const auto times = [](const std::vector<std::pair<int, float>>& runs) {
    std::vector<float> probabilities;
    for (const auto& [count, value] : runs) probabilities.insert(probabilities.end(), static_cast<size_t>(count), value);
    return vc::speech_timestamps(probabilities, probabilities.size() * vc::VoiceDetector::kWindow - 100);
  };
  using Times = std::vector<std::pair<double, double>>;
  // A gap too short to end a stretch, a long one, a burst too short to keep, and speech up to the end.
  CHECK((times({{10, .1f}, {20, .9f}, {3, .2f}, {10, .8f}, {12, .1f}, {7, .9f}, {9, 0}, {30, .6f}, {5, .4f}, {8, .2f}}) ==
         Times{{0.3, 1.4}, {2.2, 3.4}}));
  CHECK((times({{1, .9f}, {7, .9f}, {4, .4f}, {4, .9f}, {4, .3f}, {20, .9f}}) == Times{{0.0, 1.27375}}));
  CHECK((times({{25, .05f}, {8, .5f}, {50, .34f}, {100, .7f}}) == Times{{0.8, 1.1}, {2.6, 5.8}}));
  CHECK((times({{15, .1f}, {20, .9f}, {10, .1f}}) == Times{{0.5, 1.1}}));  // 0.45 and 1.15 s, rounded as Python does
  CHECK(times({{50, .1f}}).empty());
}

static void joint_test() {
  const auto join = [](const std::string& text, const std::string& next) { return text + vc::joint(text, next) + next; };
  CHECK(join("One.", "Two") == "One. Two");
  CHECK(join("One.", " Two") == "One. Two");
  CHECK(join("", "a") == "a");
  CHECK(join("\xe3\x81\xaf", "\xe4\xb8\x80") == "\xe3\x81\xaf\xe4\xb8\x80");  // kana, then a Chinese character
  CHECK(join("ok", "\xe4\xb8\x80") == "ok\xe4\xb8\x80");
  CHECK(join("\xe3\x80\x82", "2006") == "\xe3\x80\x82"
                                        "2006");
  CHECK(join("\xef\xbc\x8c", "a") == "\xef\xbc\x8c"
                                     "a");                                          // full-width comma
  CHECK(join("\xed\x95\x9c", "\xea\xb8\x80") == "\xed\x95\x9c \xea\xb8\x80");  // Korean keeps its spaces
}

// A WAV of `frames` frames of a fixed noise-like signal.
static std::string upload_wav(uint32_t rate, uint16_t channels, bool float32, size_t frames) {
  std::string data;
  for (size_t i = 0; i < frames; ++i)
    for (size_t c = 0; c < channels; ++c) {
      const int v = int((i * i * 31 + i * 7 + c * 12345) % 65536) - 32768;
      const float f = float(v) / 32768;
      const int16_t s = int16_t(v);
      data.append(float32 ? reinterpret_cast<const char*>(&f) : reinterpret_cast<const char*>(&s), float32 ? 4 : 2);
    }
  std::string wav = vc::wav_header(int(rate), uint32_t(data.size()));
  const auto put = [&](size_t at, uint32_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) wav[at + i] = char(v >> (8 * i));
  };
  const uint32_t frame = channels * (float32 ? 4u : 2u);
  put(20, float32 ? 3 : 1, 2);
  put(22, channels, 2);
  put(28, rate * frame, 4);
  put(32, frame, 2);
  put(34, float32 ? 32 : 16, 2);
  return wav + data;
}

static void upload_resample_test() {
  // What `ffmpeg -i pipe:0 -f f32le -ac 1 -ar 16000` gives for 1000 frames: the samples, three of them, their energy.
  struct Expected {
    uint32_t rate;
    uint16_t channels;
    size_t samples;
    float first, middle, last;
    double energy;
  };
  const Expected expected[] = {
      {8000, 1, 2000, -1, -0.381958008f, -0.653223991f, 661.330797},
      {8000, 2, 2000, -1.14781845f, -0.273775131f, -0.653015971f, 712.04786},
      {22050, 1, 726, -0.999971032f, 0.100446641f, -0.644507051f, 166.550795},
      {22050, 2, 726, -1.14777744f, 0.239980161f, -0.647930682f, 182.480256},
      {24000, 1, 667, -0.999963522f, 0.128774971f, -0.623723507f, 141.398902},
      {24000, 2, 667, -1.14776683f, -0.176493317f, -0.609549105f, 153.396818},
      {32000, 1, 500, -0.999935031f, 0.167682514f, -0.554896951f, 78.3692481},
      {32000, 2, 500, -1.14772654f, 0.118839718f, -0.511700273f, 84.4462233},
      {44100, 1, 363, -0.999918938f, 0.138795763f, -0.53659308f, 40.5662791},
      {44100, 2, 363, -1.14767909f, -0.123317353f, -0.456406057f, 43.5683981},
      {48000, 1, 333, -0.999806046f, 0.303354621f, -0.287693202f, 33.7203941},
      {48000, 2, 333, -1.14733613f, -0.107116029f, -0.142688617f, 36.2774326},
  };
  for (const auto& e : expected) {
    std::vector<float> out, from_float;
    CHECK(vc::resample_upload(upload_wav(e.rate, e.channels, false, 1000), &out));
    CHECK(vc::resample_upload(upload_wav(e.rate, e.channels, true, 1000), &from_float));
    CHECK(out == from_float && out.size() == e.samples);
    if (out.size() != e.samples) continue;
    CHECK(std::abs(out.front() - e.first) < 1e-6f && std::abs(out[out.size() / 2] - e.middle) < 1e-6f &&
          std::abs(out.back() - e.last) < 1e-6f);
    double energy = 0;
    for (float v : out) energy += double(v) * v;
    CHECK(std::abs(energy - e.energy) < 1e-5 * e.energy);
  }
  // Everything else is left to ffmpeg.
  std::vector<float> out{1.5f};
  const std::string wav = upload_wav(48000, 1, false, 1000);
  const auto changed = [&](size_t at, std::string_view bytes) {
    std::string w = wav;
    w.replace(at, bytes.size(), bytes);
    return w;
  };
  for (const std::string& other :
       {upload_wav(16000, 1, false, 1000), upload_wav(11025, 1, false, 1000), upload_wav(48000, 6, false, 1000),
        upload_wav(48000, 1, false, 255), changed(20, "\xfe\xff"), changed(34, "\x18"), changed(32, "\x04"),
        changed(36, "dat_"), changed(40, std::string_view("\xd2\x07\0\0", 4)),
        changed(40, std::string_view("\xcf\x07\0\0", 4)), wav + std::string("data\2\0\0\0ab", 10),
        wav + std::string("what\0\0\0\0", 8), std::string("ID3 not a WAV file")})
    CHECK(!vc::resample_upload(other, &out));
  std::string nonfinite = upload_wav(48000, 1, true, 1000);
  for (float sample : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    std::memcpy(nonfinite.data() + 44, &sample, sizeof(sample));
    CHECK(!vc::resample_upload(nonfinite, &out));
  }
  CHECK(out == std::vector<float>{1.5f});
  CHECK(vc::resample_upload(wav + std::string("LIST\4\0\0\0INFO", 12), &out));
}

// A model that revises its guesses: the deltas of the Realtime API only ever add, between whole characters.
static void realtime_test() {
  using json = vc::json;
  vc::Realtime session("a", "");
  const auto update = [](json turns, const char* language = "en") {
    return json{{"audio", {{"input", {{"transcription", {{"language", language}}}, {"turn_detection", std::move(turns)}}}}}};
  };
  const auto turn = [&] { return session.session()["audio"]["input"]["turn_detection"]; };
  CHECK(!session.config().contains("vad_threshold") && !turn().contains("threshold"));
  CHECK(!session.update(update({{"type", "server_vad"}, {"threshold", 0.25}})));
  CHECK(turn()["threshold"] == 0.25 && session.config()["vad_threshold"] == 0.25);
  const auto before = session.session();
  for (const json& invalid : {json("bad"), json(nullptr), json(-0.01), json(1.01),
                             json(std::numeric_limits<double>::infinity()), json(std::numeric_limits<double>::quiet_NaN())}) {
    const auto error = session.update(update({{"threshold", invalid}}, "fr"));
    CHECK(error.param == "session.audio.input.turn_detection.threshold");
    CHECK(session.session() == before && session.config()["vad_threshold"] == 0.25);
  }
  CHECK(!session.update({{"audio", {{"input", {{"transcription", {{"prompt", "kept"}}}}}}}}));
  CHECK(turn()["threshold"] == 0.25 && session.config()["vad_threshold"] == 0.25);
  CHECK(!session.update(update(nullptr)) && turn().is_null() && !session.config().contains("vad_threshold"));
  CHECK(!session.update(update({{"type", "server_vad"}})));
  CHECK(!turn().contains("threshold") && !session.config().contains("vad_threshold"));
  CHECK(!session.update(update({{"threshold", 0}})));
  CHECK(turn()["threshold"] == 0 && session.config()["vad_threshold"] == 0);
  CHECK(!session.update(update({{"threshold", 1}})));
  CHECK(turn()["threshold"] == 1 && session.config()["vad_threshold"] == 1);
  CHECK(!session.update(update({{"type", "server_vad"}})) && !session.config().contains("vad_threshold"));
  const auto told = [&](const std::string& text) {
    std::string deltas;
    for (const auto& event : session.events({{"type", "transcript.text.snapshot"}, {"text", text}, {"snapshot", 1}}))
      deltas += event["delta"].get<std::string>() + "|";
    return deltas;
  };
  CHECK(told("The fox.") == "");
  CHECK(told("The fox jumps") == "The fox|");
  CHECK(told("The fox jumps over \xc3\xa9") == " jumps|");
  CHECK(told("The fox jumps over \xc3\xa8") == " over |");  // the two letters share their first byte
  CHECK(told("A dog") == "" && told("A dog ran") == "");     // what was sent cannot be taken back
}

#if defined(MM_TEST_EDGE_MP4) && defined(__linux__) && !defined(__ANDROID__)
static size_t open_files() {
  size_t count = 0;
  for ([[maybe_unused]] const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) ++count;
  return count;
}

// A program that stands in for a decoder that hangs, fails or crashes.
static std::string stand_in(const char* name, const char* script) {
  const auto path = test_directory() / name;
  std::ofstream(path) << "#!/bin/sh\n" << script << "\n";
  std::filesystem::permissions(path, std::filesystem::perms::owner_all);
  return path.string();
}

// Decoding in the child gives the frames and sound of decoding here. A child that runs out of memory or time, is
// cancelled, fails or crashes is an error, and leaves no process or open file behind.
static void video_input_child_test() {
  const std::string mp4 = clip_mp4(128, 96, 25, 21, 48000 * 21 / 25);
  const std::string large = clip_mp4(1280, 704, 25, 61, 1024);
  if (mp4.size() <= 12 || large.size() <= 12) return;
  const size_t files = open_files();
  const auto nothing_left = [&] { return waitpid(-1, nullptr, WNOHANG) == -1 && errno == ECHILD && open_files() == files; };

  vc::VideoRequest nine, small;
  nine.frames = 9;
  small.width = small.height = 64;
  for (const auto& request : {vc::VideoRequest{}, nine, small}) {
    vc::SourceVideo here, child;
    CHECK(vc::decode_source_video(mp4, request, here).empty() && vc::decode_source_video_isolated(mp4, request, child).empty());
    CHECK(child.width == here.width && child.height == here.height && child.fps == here.fps && child.frames == here.frames);
    CHECK(child.rate == here.rate && child.channels == here.channels && child.rgb == here.rgb && child.pcm == here.pcm);
  }
  vc::SourceVideo source;
  CHECK(vc::decode_source_video_isolated("not a video at all", {}, source) == "provide an MP4, MOV, MKV or WebM video");
  CHECK(nothing_left());

  // A stop signals the server's whole process group, the decoding child with it, at any time from its first moment on.
  // The decode goes on: the server decides when it ends.
  int signalled = 0;
  const auto stop_signals = [&] {
    std::ifstream children("/proc/thread-self/children");
    for (pid_t child = 0; children >> child; ++signalled)
      for (const int stop : {SIGINT, SIGTERM, SIGHUP}) kill(child, stop);
    return false;
  };
  CHECK(vc::decode_source_video_isolated(mp4, {}, source, stop_signals).empty() && source.frames == 21);
  CHECK(signalled > 0 && nothing_left());

  vc::VideoRequest tight;  // 165 MB of frames: none of these is enough, whether it runs out at the start or partway
  for (const int mib : {1, 16, 32, 64, 96}) {
    tight.max_decode_memory = uint64_t(mib) << 20;
    CHECK(vc::decode_source_video_isolated(large, tight, source).find("memory") != std::string::npos && source.rgb.empty());
  }
  CHECK(vc::decode_source_video_isolated(large, {}, source).empty() && source.frames == 61);

  const std::string stalls = stand_in("mm_decoder_stalls", "exec sleep 60");
  const std::string quits = stand_in("mm_decoder_quits", "exit 7");
  const std::string crashes = stand_in("mm_decoder_crashes", "kill -SEGV $$");
  vc::VideoRequest hurried;
  hurried.max_decode_seconds = 0;
  auto start = std::chrono::steady_clock::now();
  CHECK(vc::decode_source_video_isolated(mp4, hurried, source, {}, stalls.c_str()).find("too long") != std::string::npos);
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(20) && nothing_left());
  // Cancelled while the upload is still going in: more than the socket holds, and nothing reads it.
  start = std::chrono::steady_clock::now();
  const auto soon = [&] { return std::chrono::steady_clock::now() - start > std::chrono::milliseconds(100); };
  CHECK(vc::decode_source_video_isolated(std::string(4 << 20, 'x'), {}, source, soon, stalls.c_str()) == "cancelled");
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(5) && nothing_left());
  for (const auto& program : {quits, std::string("/no/such/decoder")}) {
    bool threw = false;
    try {
      vc::decode_source_video_isolated(mp4, {}, source, {}, program.c_str());
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw && source.rgb.empty() && nothing_left());
  }
  CHECK(vc::decode_source_video_isolated(mp4, {}, source, {}, crashes.c_str()).find("decoding the video failed") == 0);
  CHECK(nothing_left());
  CHECK(vc::decode_source_video_isolated(mp4, {}, source).empty() && source.frames == 21 && nothing_left());
  for (const auto& path : {stalls, quits, crashes}) std::filesystem::remove(path);
}
#endif

// A picture or clip reply is written without walking its base64, and reads the same as before.
static void media_reply_test() {
  using json = nlohmann::json;
  const std::string picture = vc::base64(std::string(100000, '\xfb') + "\x3e\x3f\x01");  // the base64 holds + and /
  const json replies[] = {
      {{"image_b64", picture}, {"format", "png"}, {"cache", json::array()}, {"created", 1},
       {"data", json::array({{{"b64_json", picture}}})}, {"effective", {{"seed", 7}, {"prompt", "a \"quoted\"\nline"}}}},
      {{"data", json::array({{{"b64_json", picture}, {"seed", 1}}, {{"b64_json", picture}, {"seed", 2}}})}},
      {{"video_b64", picture}, {"text", "not UTF-8: \xff"}},
      {{"image_b64", ""}, {"data", json::array()}, {"empty", json::object()}},
      {{"data", json::array({1, "two\t", nullptr, json::array(), json::object()})}, {"image_b64", nullptr}},
      {{"data", "not a list"}, {"b64_json", 3}},
      json::object(),
      "not an object",
  };
  for (const auto& reply : replies) CHECK(vc::dump_media(reply) == vc::dump_text(reply));
}

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
#ifdef MM_TEST_EDGE_MP4
  if (argc == 2 && std::string_view(argv[1]) == vc::video_decoder_flag) return vc::video_decoder_child();
#if defined(__linux__)
  std::signal(SIGPIPE, SIG_IGN);  // as the server does
#endif
#endif
  realtime_test();
  ltx_weights_test();
#ifdef MM_GGML_MEDIA
  preview_test();
  preview_neighbours_test();
  png_test();
  png_text_test();
#endif
  model_text_json_test();
  media_reply_test();
  client_json_test();
  joint_test();
  upload_resample_test();
  speech_finder_limits_test();
  speech_timestamps_test();
  subtitle_test();
#ifdef MM_TEST_EDGE_MP4
  edge_mp4_test();
  edge_mp4_colour_test();
  video_input_test();
  video_input_time_test();
  video_input_shape_test();
  video_input_memory_test();
  video_input_header_test();
#if defined(__linux__) && !defined(__ANDROID__)
  video_input_child_test();
#endif
#endif
  // shared "offload" model option
  {
    using M = vc::Offload::Mode;
    using J = nlohmann::json;
    CHECK(vc::parse_offload(J::object()).mode == M::unset && vc::parse_offload(J::object()).runtime_budget_mib() == -1);
    CHECK(vc::parse_offload(J{{"offload", "none"}}).mode == M::none && !vc::parse_offload(J{{"offload", "none"}}).streams());
    CHECK(vc::parse_offload(J{{"offload", "auto"}}).streams() && vc::parse_offload(J{{"offload", "auto"}}).runtime_budget_mib() == 0);
    const auto budget = vc::parse_offload(J{{"offload", {{"device_budget_mib", 8192}}}});
    CHECK(budget.mode == M::budget && budget.runtime_budget_mib() == 8192);
    for (const auto& bad : {J("on"), J(true), J{{"device_budget_mib", 0}}, J{{"device_budget_mib", 1.5}}, J{{"budget", 1}}}) {
      bool threw = false;
      try { vc::parse_offload(J{{"offload", bad}}); } catch (const std::invalid_argument&) { threw = true; }
      CHECK(threw);
    }
    // "auto" never takes more than the model's own settings: LTX-2.5 went from 21 to 41 GiB on a large card.
    const auto with = [](J options, J offload) { options["offload"] = std::move(offload); return options; };
    const auto without = [](J options) { options.erase("offload"); return options; };
    const J ltx{{"max_vram_gb", 23.3}, {"dit_offload", true}, {"vae_offload", true}}, size{{"device_budget_mib", 8192}};
    CHECK(vc::video_offload(ltx) == ltx && without(vc::video_offload(with(ltx, "auto"))) == ltx);
    const auto capped = vc::video_offload(with(ltx, size));
    CHECK(capped.at("max_vram_gb") == 8.0 && capped.at("dit_offload") == false && capped.at("text_encoder_offload") == false);
    CHECK(vc::video_offload(with(ltx, "none")).at("max_vram_gb") == 0.0);
    const J klein{{"device", "CUDA0"}};
    CHECK(without(vc::flux2_offload(with(klein, "auto"), false)) == klein);  // it fits: the text encoder stays on the card
    CHECK(without(vc::flux2_offload(with(klein, "auto"), true)) == vc::flux2_offload(klein, true));
    CHECK(vc::flux2_offload(klein, true).at("stream_text") == true && vc::flux2_offload(with(klein, size), false).at("stream_text") == true);
    CHECK(vc::flux2_offload(with(klein, "none"), true).at("stream_text") == false);
  }
  // base64 (RFC 4648 vectors)
  CHECK(vc::base64("") == "");
  CHECK(vc::base64("f") == "Zg==");
  CHECK(vc::base64("fo") == "Zm8=");
  CHECK(vc::base64("foo") == "Zm9v");
  CHECK(vc::base64("foobar") == "Zm9vYmFy");
  // constant-time compare
  CHECK(vc::ct_equal("abc", "abc"));
  CHECK(!vc::ct_equal("abc", "abd"));
  CHECK(!vc::ct_equal("abc", "abcd"));
  // request ids
  CHECK(vc::valid_request_id("req_1-a.b"));
  CHECK(!vc::valid_request_id("bad id"));
  CHECK(!vc::valid_request_id(std::string(65, 'a')));
  // multipart
  std::string body =
      "--XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper\r\n"
      "--XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
      "RIFF\r\n--not-a-boundary\r\n\r\n--XyZ--\r\n";
  std::vector<vc::Part> parts;
  std::string err;
  CHECK(vc::parse_multipart("multipart/form-data; boundary=XyZ", body, &parts, &err));
  CHECK(parts.size() == 2);
  if (parts.size() == 2) {
    CHECK(parts[0].name == "model" && parts[0].data == "whisper");
    CHECK(parts[1].filename == "a.wav" && parts[1].content_type == "audio/wav");
    CHECK(parts[1].data == "RIFF\r\n--not-a-boundary\r\n");
  }
  parts.clear();
  CHECK(!vc::parse_multipart("multipart/form-data", body, &parts, &err));
  CHECK(!vc::parse_multipart("multipart/form-data; boundary=XyZ", "--XyZ\r\nno headers end", &parts, &err));
  // WAV: 16-bit stereo 8 kHz, 2 frames -> mono floats
  std::string wav(44 + 8, '\0');
  auto p32 = [&](size_t o, uint32_t v) { std::memcpy(&wav[o], &v, 4); };
  std::function<void(size_t, uint16_t)> p16 = [&](size_t o, uint16_t v) { std::memcpy(&wav[o], &v, 2); };
  std::memcpy(&wav[0], "RIFF", 4);
  p32(4, 44);
  std::memcpy(&wav[8], "WAVEfmt ", 8);
  p32(16, 16);
  p16(20, 1);
  p16(22, 2);
  p32(24, 8000);
  p32(28, 32000);
  p16(32, 4);
  p16(34, 16);
  std::memcpy(&wav[36], "data", 4);
  p32(40, 8);
  int16_t s[4] = {16384, -16384, 32767, 32767};
  std::memcpy(&wav[44], s, 8);
  std::vector<float> pcm;
  int rate = 0;
  CHECK(vc::decode_wav(wav, &pcm, &rate, &err) && err.empty());
  CHECK(rate == 8000 && pcm.size() == 2);
  if (pcm.size() == 2) {
    CHECK(std::abs(pcm[0]) < 1e-6);
    CHECK(std::abs(pcm[1] - 32767 / 32768.0f) < 1e-4);
  }
  int channels = 0;  // stereo kept interleaved for LTX audio_reference
  CHECK(vc::decode_wav(wav, &pcm, &rate, &err, &channels) && err.empty());
  CHECK(channels == 2 && pcm.size() == 4);
  if (pcm.size() == 4) CHECK(std::abs(pcm[0] - 0.5f) < 1e-6 && std::abs(pcm[1] + 0.5f) < 1e-6);
  CHECK(!vc::decode_wav("not a wav file at all", &pcm, &rate, &err));
  // libFuzzer regression: 12-bit PCM must be refused, not read through the 32-bit branch
  std::string w12 = wav;
  p16 = [&](size_t o, uint16_t v) { std::memcpy(&w12[o], &v, 2); };
  p16(34, 12);
  CHECK(vc::decode_wav(w12, &pcm, &rate, &err) && err == "unsupported WAV sample size");
  // resampler keeps a DC level
  std::vector<float> dc(8000, 0.5f);
  auto r = vc::resample(dc, 8000, 16000);
  CHECK(r.size() == 16000);
  CHECK(std::abs(r[8000] - 0.5f) < 1e-3);
  // the weight table gives what evaluating the filter for every sample gives, ends included
  std::vector<float> noise(4411);
  for (size_t i = 0; i < noise.size(); ++i) noise[i] = float(std::sin(double(i) * i * 0.37));
  const std::pair<int, int> pairs[] = {{16000, 24000}, {44100, 16000}, {48000, 24000}, {22050, 24000}, {24001, 16000}};
  for (const auto& [from, to] : pairs) {
    const auto got = vc::resample(noise, from, to);
    const double ratio = double(to) / double(from);
    float worst = 0;
    for (size_t i = 0; i < got.size(); ++i)
      worst = std::max(worst, std::abs(got[i] - vc::resample_at(noise, double(i) / ratio, std::min(1.0, ratio))));
    CHECK(got.size() == size_t(std::floor(double(noise.size()) * ratio)) && worst < 1e-6f);
  }
  // resample_hq keeps what the new rate can carry and removes what it cannot, also where its weights are interpolated
  const auto level = [](int from, int to, double hz) {  // of a tone after resampling, against the tone, in dB
    std::vector<float> tone(static_cast<size_t>(from));
    for (size_t i = 0; i < tone.size(); ++i) tone[i] = float(0.5 * std::sin(2 * std::numbers::pi * hz * double(i) / from));
    const auto got = vc::resample_hq(tone, from, to);
    double power = 0;
    for (size_t i = got.size() / 4; i < got.size() * 3 / 4; ++i) power += double(got[i]) * got[i];
    return 10 * std::log10(power / double(got.size() / 2) / 0.125 + 1e-30);
  };
  for (const int from : {48000, 44100, 24000, 47999}) {
    CHECK(std::abs(level(from, 16000, 1000)) < 0.01 && std::abs(level(from, 16000, 6800)) < 0.01);
    CHECK(level(from, 16000, 9000) < -90 && level(from, 16000, 11000) < -90);
  }
  CHECK(std::abs(level(8000, 16000, 3000)) < 0.01);
  CHECK(vc::resample_hq(noise, 48000, 16000).size() == noise.size() / 3 && vc::resample_hq(noise, 16000, 16000) == noise);
  CHECK(std::abs(vc::resample_hq(dc, 8000, 16000)[8000] - 0.5f) < 1e-4);
  // a request's own "stream" is told apart from the default
  {
    vc::TtsParams unasked, asked;
    CHECK(!vc::TtsParams::parse({{"model", "m"}, {"input", "x"}}, &unasked, 100) && unasked.stream && !unasked.stream_asked);
    CHECK(!vc::TtsParams::parse({{"model", "m"}, {"input", "x"}, {"stream", true}}, &asked, 100) && asked.stream_asked);
  }
  // timestamps
  CHECK(vc::fmt_ts(3661.5, ',') == "01:01:01,500");
  // TtsParams validation
  vc::TtsParams tp;
  CHECK(!vc::TtsParams::parse(vc::json{{"model", "m"}, {"input", "hi"}}, &tp, 100));
  CHECK(tp.response_format == "mp3" && tp.stream && tp.speed == 1.0);
  CHECK(vc::TtsParams::parse(vc::json{{"model", "m"}, {"input", "  "}}, &tp, 100).code == "invalid_input");
  CHECK(vc::TtsParams::parse(vc::json{{"model", "m"}, {"input", std::string(101, 'a')}}, &tp, 100).http == 413);
  CHECK(vc::TtsParams::parse(vc::json{{"model", "m"}, {"input", "hi"}, {"response_format", "ogg"}}, &tp, 100).code ==
        "invalid_response_format");
  CHECK(vc::TtsParams::parse(vc::json{{"model", "m"}, {"input", "hi"}, {"speed", 5}}, &tp, 100).param == "speed");
  for (double speed : {0.25, 4.0}) {
    vc::TtsParams paced;
    CHECK(!vc::TtsParams::parse(vc::json{{"model", "m"}, {"input", "hi"}, {"speed", speed}}, &paced, 100));
    CHECK(paced.speed == speed);
  }
  CHECK(vc::TtsParams::parse(vc::json{{"model", "m"}, {"input", "hi"}, {"seed", -1}}, &tp, 100).param == "seed");
  CHECK(!vc::TtsParams::parse(vc::json{{"model", "m"}, {"input", "hi"}, {"seed", 3}, {"top_k", 20}}, &tp, 100));
  CHECK(tp.seed && *tp.seed == 3 && tp.sampler["top_k"] == 20);
  const vc::json speech{{"model", "m"}, {"input", "hi"}};
  vc::TtsParams styled;
  auto style = speech;
  style["instructions"] = "Speak quietly.";
  CHECK(!vc::TtsParams::parse(style, &styled, 100));
  CHECK(styled.instructions == "Speak quietly.");
  style["instructions"] = 1;
  CHECK(vc::TtsParams::parse(style, &styled, 100).param == "instructions");
  vc::TtsParams with_reference;
  auto clone = speech;
  clone["reference_audio_b64"] = "UklGRg==";
  clone["reference_text"] = "a new reference";
  CHECK(!vc::TtsParams::parse(clone, &with_reference, 100));
  CHECK(with_reference.control["reference_audio_b64"] == "UklGRg==");
  CHECK(with_reference.control["reference_text"] == "a new reference");
  clone.erase("reference_audio_b64");
  vc::TtsParams missing_audio;
  CHECK(vc::TtsParams::parse(clone, &missing_audio, 100).param == "reference_audio_b64");
  clone = speech;
  clone["control"] = {{"reference_audio_b64", "UklGRg=="}};
  vc::TtsParams nested_reference;
  CHECK(vc::TtsParams::parse(clone, &nested_reference, 100).param == "reference_audio_b64");
  clone = speech;
  clone["reference_audio_b64"] = "UklGRg==";
  clone["x_vector_only"] = true;
  vc::TtsParams top_level_vector;
  CHECK(!vc::TtsParams::parse(clone, &top_level_vector, 100));
  clone.erase("x_vector_only");
  clone["control"] = {{"x_vector_only_mode", true}};
  vc::TtsParams legacy_vector;
  CHECK(!vc::TtsParams::parse(clone, &legacy_vector, 100));
  CHECK(top_level_vector.control == legacy_vector.control && top_level_vector.control["x_vector_only_mode"] == true);
  clone["x_vector_only"] = false;
  CHECK(vc::TtsParams::parse(clone, &legacy_vector, 100).param == "x_vector_only");
  clone["x_vector_only"] = "true";
  CHECK(vc::TtsParams::parse(clone, &legacy_vector, 100).param == "x_vector_only");
  // UTF-8 length counts characters, not bytes
  CHECK(!vc::TtsParams::parse(vc::json{{"model", "m"}, {"input", "\xc3\xa9\xc3\xa9"}}, &tp, 2));
#ifdef MM_TEST_CPU_GEMM
  cpu_gemm_tests();
#endif
  std::error_code cleanup_error;
  std::filesystem::remove_all(test_directory(), cleanup_error);
  CHECK(!cleanup_error);
  std::cout << (fails ? "FAIL" : "PASS") << " util_test (" << fails << " failures)\n";
  return fails ? 1 : 0;
}
