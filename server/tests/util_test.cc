// Unit tests for server helpers and request validation (no GPU, no network). Exit 0 = pass.
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "host.h"
#include "util.h"
#include "offload_option.h"

static int fails = 0;
#define CHECK(c)                                                    \
  do {                                                              \
    if (!(c)) {                                                     \
      std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n"; \
      ++fails;                                                      \
    }                                                               \
  } while (0)

#ifdef MM_TEST_EDGE_MP4
#include <edge-dit.h>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/base64.h>
}

namespace vc {
std::string encode_edge_mp4(const ed_video_t& video, int width, int height, int fps, bool include_audio);
}

// Chrome guesses the colours unless all four tags are set, so the file must say BT.709 and hold BT.709 values.
static void edge_mp4_colour_test() {
  constexpr int side = 64;
  std::vector<uint8_t> red(side * side * 3);
  for (size_t i = 0; i < red.size(); i += 3) red[i] = 200, red[i + 1] = 30, red[i + 2] = 20;
  ed_image_t image{side, side, 3, red.data()};
  const auto encoded = vc::encode_edge_mp4({&image, 1, nullptr, 0, 0, 0}, side, side, 24, false);
  std::vector<uint8_t> bytes(encoded.size());
  const int size = av_base64_decode(bytes.data(), encoded.c_str(), static_cast<int>(bytes.size()));
  const auto path = std::filesystem::temp_directory_path() / "mm_edge_mp4_colour_test.mp4";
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
}
#endif

#ifdef MM_TEST_QWEN_IMAGE_GEMM
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "qwen_image_21.h"

// The CPU projection GEMM against a double-precision reference, with a partial panel (37 = 2x16 + 5 outputs), a depth
// tail (523 = 2x256 + 8 + 3), a tile remainder (13 = 2x6 + 1 rows) and two batches, for F32 and BF16 weights.
static void qwen_image_gemm_test() {
  if (!vc::media::qwen_image_21_cpu_gemm_available()) return;
  ggml_backend_t cpu = ggml_backend_cpu_init();
  ggml_backend_cpu_set_n_threads(cpu, 3);
  for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
    const int64_t depth = 523, outputs = 37, tokens = 13, batch = 2;
    ggml_context* inputs = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
    auto* w = ggml_new_tensor_3d(inputs, type, depth, outputs, batch);
    auto* x = ggml_new_tensor_3d(inputs, GGML_TYPE_F32, depth, tokens, batch);
    auto* buffer = ggml_backend_alloc_ctx_tensors(inputs, cpu);
    std::vector<float> wv(depth * outputs * batch), xv(depth * tokens * batch);
    for (size_t i = 0; i < wv.size(); ++i) wv[i] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(std::sin(0.37f * float(i))));
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::cos(0.11f * float(i));
    std::vector<ggml_bf16_t> packed(wv.size());
    ggml_fp32_to_bf16_row(wv.data(), packed.data(), int64_t(packed.size()));
    ggml_backend_tensor_set(w, type == GGML_TYPE_BF16 ? static_cast<const void*>(packed.data()) : wv.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
    ggml_context* ops = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    auto* y = vc::media::qwen_image_21_linear(ops, w, x);
    CHECK(y->op == GGML_OP_CUSTOM);
    auto* graph = ggml_new_graph(ops);
    ggml_build_forward_expand(graph, y);
    auto* workspace = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    CHECK(ggml_gallocr_alloc_graph(workspace, graph) && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> yv(outputs * tokens * batch);
    ggml_backend_tensor_get(y, yv.data(), 0, ggml_nbytes(y));
    double worst = 0;
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t n = 0; n < tokens; ++n) {
        for (int64_t m = 0; m < outputs; ++m) {
          double expected = 0;
          for (int64_t k = 0; k < depth; ++k)
            expected += double(xv[(b * tokens + n) * depth + k]) * wv[(b * outputs + m) * depth + k];
          worst = std::max(worst, std::fabs(expected - yv[(b * tokens + n) * outputs + m]));
        }
      }
    }
    CHECK(worst < 1e-3);
    ggml_gallocr_free(workspace);
    ggml_free(ops);
    ggml_backend_buffer_free(buffer);
    ggml_free(inputs);
  }
  ggml_backend_free(cpu);
}
#endif

int main() {
#ifdef MM_TEST_EDGE_MP4
  edge_mp4_test();
  edge_mp4_colour_test();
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
#ifdef MM_TEST_QWEN_IMAGE_GEMM
  qwen_image_gemm_test();
#endif
  std::cout << (fails ? "FAIL" : "PASS") << " util_test (" << fails << " failures)\n";
  return fails ? 1 : 0;
}
