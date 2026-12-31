// H.264 (or MPEG-4) in MP4, with AAC sound when asked, through FFmpeg's libraries. Returns base64.
// Video: frames[i].{data, width, height, channels}, frame_count and, with sound, audio, audio_sample_count,
// audio_channels, audio_sample_rate.
#pragma once

#include "util.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <cstdint>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>

namespace vc {

constexpr size_t max_encoded_bytes = 128u << 20;

inline void check_av(int status, const char* operation) {
  if (status >= 0) return;
  char error[AV_ERROR_MAX_STRING_SIZE]{};
  av_strerror(status, error, sizeof(error));
  throw std::runtime_error(std::string(operation) + ": " + error);
}

struct Mp4Output {
  AVFormatContext* format = nullptr;

  ~Mp4Output() {
    if (!format) return;
    if (format->pb) {
      uint8_t* data = nullptr;
      avio_close_dyn_buf(format->pb, &data);
      av_free(data);
    }
    avformat_free_context(format);
  }
};

using AvCodec = std::unique_ptr<AVCodecContext, void (*)(AVCodecContext*)>;
using AvFrame = std::unique_ptr<AVFrame, void (*)(AVFrame*)>;
using AvPacket = std::unique_ptr<AVPacket, void (*)(AVPacket*)>;

inline void mux_packets(AVFormatContext* format, AVStream* stream, AVCodecContext* codec, AVPacket* packet) {
  for (;;) {
    const int status = avcodec_receive_packet(codec, packet);
    if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return;
    check_av(status, "encode media packet");
    packet->stream_index = stream->index;
    av_packet_rescale_ts(packet, codec->time_base, stream->time_base);
    check_av(av_interleaved_write_frame(format, packet), "mux media packet");
    if (avio_tell(format->pb) > static_cast<int64_t>(max_encoded_bytes))
      throw std::runtime_error("encoded clip exceeds the output limit");
  }
}

// `complete`: the video with its sound, when `video` has only the frames because the engine still decodes the sound.
template <class Video>
std::string write_mp4(Video video, int width, int height, int fps, bool include_audio, bool fixed_quantiser,
                      const std::shared_future<Video>& complete) {
  Mp4Output output;
  check_av(avformat_alloc_output_context2(&output.format, nullptr, "mp4", nullptr), "create MP4 container");
  auto* format = output.format;
  check_av(avio_open_dyn_buf(&format->pb), "open MP4 buffer");
  format->flags |= AVFMT_FLAG_CUSTOM_IO;

  auto codec_guard = AvCodec(nullptr, [](auto* p) { avcodec_free_context(&p); });
  std::string open_errors;
  for (std::string_view name : {"libx264", "libopenh264", "mpeg4"}) {
    const auto* encoder = avcodec_find_encoder_by_name(name.data());
    if (!encoder) continue;
    if (name == "mpeg4" && !open_errors.empty()) break;  // no browser plays it: only for an FFmpeg without H.264
    codec_guard.reset(avcodec_alloc_context3(encoder));
    if (!codec_guard) throw std::bad_alloc();
    auto* candidate = codec_guard.get();
    candidate->width = width;
    candidate->height = height;
    candidate->pix_fmt = AV_PIX_FMT_YUV420P;
    // Without all four tags Chrome guesses the matrix from the height: BT.601 below 720 lines, BT.709 from there.
    candidate->color_primaries = AVCOL_PRI_BT709;
    candidate->color_trc = AVCOL_TRC_BT709;
    candidate->colorspace = AVCOL_SPC_BT709;
    candidate->color_range = AVCOL_RANGE_MPEG;
    candidate->time_base = {1, fps};
    candidate->framerate = {fps, 1};
    candidate->thread_count = 4;
    if (format->oformat->flags & AVFMT_GLOBALHEADER) candidate->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    AVDictionary* options = nullptr;
    if (name == "libx264") av_dict_set(&options, "crf", "18", 0);
    // OpenH264 has no CRF, and its rate control spends more bits on these short clips for a worse picture.
    // With a fixed quantiser the bit rate only selects the H.264 level the file declares: noisy clips reach
    // about 2 bits per pixel, and 50 Mbit/s keeps 1920x1088 at level 4.1, which hardware players accept.
    else if (name == "libopenh264" && fixed_quantiser) {
      candidate->qmin = candidate->qmax = 16;
      candidate->bit_rate = std::min<int64_t>(2LL * width * height * fps, 50'000'000);
    }
    else candidate->bit_rate = 2'000'000;
    const int status = avcodec_open2(candidate, encoder, &options);
    av_dict_free(&options);
    if (status >= 0) {
      log_json({{"event", "video_encoder"}, {"format", "mp4"}, {"encoder", encoder->name}});
      break;
    }
    char error[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(status, error, sizeof(error));
    if (!open_errors.empty()) open_errors += "; ";
    open_errors += std::string(name) + ": " + error;
    codec_guard.reset();
  }
  auto* codec = codec_guard.get();
  if (!codec) {
    if (open_errors.empty())
      throw std::runtime_error("FFmpeg has no MP4 video encoder (libx264, libopenh264, or mpeg4). "
                               "Use a release archive with bundled FFmpeg.");
    throw std::runtime_error("FFmpeg could not open an MP4 video encoder: " + open_errors);
  }

  auto* stream = avformat_new_stream(format, nullptr);
  if (!stream) throw std::bad_alloc();
  stream->time_base = codec->time_base;
  stream->avg_frame_rate = codec->framerate;
  check_av(avcodec_parameters_from_context(stream->codecpar, codec), "configure MP4 video stream");
  auto audio_codec = AvCodec(nullptr, [](auto* p) { avcodec_free_context(&p); });
  AVStream* audio_stream = nullptr;
  if (include_audio) {
    const auto* aac = avcodec_find_encoder(AV_CODEC_ID_AAC);
    if (!aac) throw std::runtime_error("FFmpeg AAC encoder is unavailable");
    audio_codec.reset(avcodec_alloc_context3(aac));
    if (!audio_codec) throw std::bad_alloc();
    audio_codec->sample_rate = 48000;
    audio_codec->sample_fmt = AV_SAMPLE_FMT_FLTP;
    audio_codec->time_base = {1, 48000};
    audio_codec->bit_rate = 192000;
    av_channel_layout_default(&audio_codec->ch_layout, 2);
    if (format->oformat->flags & AVFMT_GLOBALHEADER) audio_codec->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    check_av(avcodec_open2(audio_codec.get(), aac, nullptr), "open AAC encoder");
    audio_stream = avformat_new_stream(format, nullptr);
    if (!audio_stream) throw std::bad_alloc();
    audio_stream->time_base = audio_codec->time_base;
    check_av(avcodec_parameters_from_context(audio_stream->codecpar, audio_codec.get()),
             "configure MP4 audio stream");
  }
  check_av(avformat_write_header(format, nullptr), "write MP4 header");

  auto frame = AvFrame(av_frame_alloc(), [](auto* p) { av_frame_free(&p); });
  auto packet = AvPacket(av_packet_alloc(), [](auto* p) { av_packet_free(&p); });
  auto scaler = std::unique_ptr<SwsContext, decltype(&sws_freeContext)>(
      sws_getContext(width, height, AV_PIX_FMT_RGB24, width, height, codec->pix_fmt,
                     SWS_BICUBIC, nullptr, nullptr, nullptr), &sws_freeContext);
  if (!frame || !packet || !scaler) throw std::bad_alloc();
  const int* bt709 = sws_getCoefficients(SWS_CS_ITU709);
  check_av(sws_setColorspaceDetails(scaler.get(), bt709, 1, bt709, 0, 0, 1 << 16, 1 << 16), "set BT.709 colours");
  frame->format = codec->pix_fmt;
  frame->width = width;
  frame->height = height;
  check_av(av_frame_get_buffer(frame.get(), 32), "allocate video frame");

  for (int i = 0; i < video.frame_count; ++i) {
    const auto& rgb = video.frames[i];
    if (!rgb.data || rgb.width != static_cast<uint32_t>(width) ||
        rgb.height != static_cast<uint32_t>(height) || rgb.channels != 3)
      throw std::runtime_error("invalid video frame data");
    check_av(av_frame_make_writable(frame.get()), "prepare video frame");
    const uint8_t* pixels[] = {rgb.data, nullptr, nullptr, nullptr};
    const int stride[] = {width * 3, 0, 0, 0};
    const int rows = sws_scale(scaler.get(), pixels, stride, 0, height, frame->data, frame->linesize);
    if (rows != height) throw std::runtime_error("failed to convert RGB video frame");
    frame->pts = i;
    check_av(avcodec_send_frame(codec, frame.get()), "submit video frame");
    mux_packets(format, stream, codec, packet.get());
  }
  check_av(avcodec_send_frame(codec, nullptr), "flush MP4 video encoder");
  mux_packets(format, stream, codec, packet.get());
  if (complete.valid()) video = complete.get();
  if (audio_stream) {
    if (!video.audio || video.audio_sample_count <= 0 || video.audio_channels != 2 ||
        video.audio_sample_rate != 48000)
      throw std::runtime_error("video sound must be 48 kHz stereo");
    auto audio_frame = AvFrame(av_frame_alloc(), [](auto* p) { av_frame_free(&p); });
    if (!audio_frame) throw std::bad_alloc();
    const int frame_samples = audio_codec->frame_size;
    if (frame_samples <= 0) throw std::runtime_error("AAC encoder did not report a frame size");
    audio_frame->format = audio_codec->sample_fmt;
    audio_frame->sample_rate = audio_codec->sample_rate;
    audio_frame->nb_samples = frame_samples;
    check_av(av_channel_layout_copy(&audio_frame->ch_layout, &audio_codec->ch_layout), "set audio layout");
    check_av(av_frame_get_buffer(audio_frame.get(), 0), "allocate audio frame");
    for (int offset = 0; offset < video.audio_sample_count; offset += frame_samples) {
      check_av(av_frame_make_writable(audio_frame.get()), "prepare audio frame");
      audio_frame->nb_samples = std::min(frame_samples, video.audio_sample_count - offset);
      audio_frame->pts = offset;
      for (int channel = 0; channel < video.audio_channels; ++channel) {
        auto* channel_data = reinterpret_cast<float*>(audio_frame->data[channel]);
        for (int sample = 0; sample < audio_frame->nb_samples; ++sample)
          channel_data[sample] = video.audio[(offset + sample) * video.audio_channels + channel];
      }
      check_av(avcodec_send_frame(audio_codec.get(), audio_frame.get()), "submit audio frame");
      mux_packets(format, audio_stream, audio_codec.get(), packet.get());
    }
    check_av(avcodec_send_frame(audio_codec.get(), nullptr), "flush AAC encoder");
    mux_packets(format, audio_stream, audio_codec.get(), packet.get());
  }
  check_av(av_write_trailer(format), "finalize MP4");

  uint8_t* bytes = nullptr;
  const int size = avio_close_dyn_buf(format->pb, &bytes);
  format->pb = nullptr;
  auto data = std::unique_ptr<uint8_t, decltype(&av_free)>(bytes, &av_free);
  if (!data || size <= 0 || static_cast<size_t>(size) > max_encoded_bytes)
    throw std::runtime_error("MP4 output was empty or exceeded the output limit");
  return base64(std::string_view(reinterpret_cast<const char*>(bytes), size));
}

template <class Video>
std::string encode_mp4(Video video, int width, int height, int fps, bool include_audio,
                       std::shared_future<Video> complete = {}) {
  // At a fixed quantiser OpenH264 fails on a frame larger than the raw picture (white noise) and long noisy
  // clips can pass the output limit; its rate control avoids both.
  try {
    return write_mp4(video, width, height, fps, include_audio, true, complete);
  } catch (const std::runtime_error&) {
    return write_mp4(video, width, height, fps, include_audio, false, complete);
  }
}

}  // namespace vc
