#include "video_input.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libavutil/mem.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>

namespace vc {
namespace {

constexpr int max_side = 4096;
constexpr int max_frames = 625;
constexpr double max_seconds = 120;  // bounds the sound of a video with very few frames a second
constexpr const char* decoder_names =
    "h264,hevc,vp8,vp9,mpeg4,aac,opus,vorbis,mp3,mp3float,flac,alac,pcm_s16le,pcm_s16be,pcm_s24le,pcm_s24be,pcm_s32le,pcm_f32le";
constexpr const char* damaged = "the video is damaged or truncated";
constexpr const char* too_slow = "the video takes too long to decode: use a shorter or smaller one";

const char* failure(int status) { return status == AVERROR(ENOMEM) ? video_too_big : damaged; }

bool video_codec(AVCodecID id) {
  return id == AV_CODEC_ID_H264 || id == AV_CODEC_ID_HEVC || id == AV_CODEC_ID_VP8 || id == AV_CODEC_ID_VP9 ||
         id == AV_CODEC_ID_MPEG4;
}

bool audio_codec(AVCodecID id) {
  return id == AV_CODEC_ID_AAC || id == AV_CODEC_ID_OPUS || id == AV_CODEC_ID_VORBIS || id == AV_CODEC_ID_MP3 ||
         id == AV_CODEC_ID_FLAC || id == AV_CODEC_ID_ALAC || id == AV_CODEC_ID_PCM_S16LE || id == AV_CODEC_ID_PCM_S16BE ||
         id == AV_CODEC_ID_PCM_S24LE || id == AV_CODEC_ID_PCM_S24BE || id == AV_CODEC_ID_PCM_S32LE ||
         id == AV_CODEC_ID_PCM_F32LE;
}

// The demuxer over the uploaded bytes. It can open nothing else.
struct Input {
  const uint8_t* data;
  int64_t size, at = 0;
  AVIOContext* io = nullptr;
  AVFormatContext* format = nullptr;
  std::chrono::steady_clock::time_point give_up;

  Input(std::string_view bytes, double seconds)
      : data(reinterpret_cast<const uint8_t*>(bytes.data())),
        size(int64_t(bytes.size())),
        give_up(std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                       std::chrono::duration<double>(std::clamp(seconds, 0.0, 3600.0)))) {}
  Input(const Input&) = delete;
  ~Input() {
    avformat_close_input(&format);
    if (io) {
      av_freep(&io->buffer);
      avio_context_free(&io);
    }
  }

  bool late() const { return std::chrono::steady_clock::now() >= give_up; }
  static int interrupted(void* opaque) { return static_cast<Input*>(opaque)->late(); }

  static int read(void* opaque, uint8_t* out, int want) {
    auto& self = *static_cast<Input*>(opaque);
    if (self.late()) return AVERROR_EXIT;
    const int count = int(std::min<int64_t>(want, self.size - self.at));
    if (count <= 0) return AVERROR_EOF;
    std::memcpy(out, self.data + self.at, size_t(count));
    self.at += count;
    return count;
  }

  static int64_t seek(void* opaque, int64_t offset, int whence) {
    auto& self = *static_cast<Input*>(opaque);
    if (whence & AVSEEK_SIZE) return self.size;
    whence &= ~AVSEEK_FORCE;
    const int64_t base = whence == SEEK_SET ? 0 : whence == SEEK_CUR ? self.at : whence == SEEK_END ? self.size : -1;
    if (base < 0 || offset < -base || offset > self.size - base) return AVERROR(EINVAL);
    return self.at = base + offset;
  }

  static int refuse_open(AVFormatContext*, AVIOContext**, const char*, int, AVDictionary**) { return AVERROR(EPERM); }

  bool open(const char* demuxer) {
    constexpr int buffer_size = 1 << 16;
    auto* buffer = static_cast<uint8_t*>(av_malloc(buffer_size));
    if (!buffer) return false;
    io = avio_alloc_context(buffer, buffer_size, 0, this, &Input::read, nullptr, &Input::seek);
    if (!io) {
      av_free(buffer);
      return false;
    }
    format = avformat_alloc_context();
    if (!format) return false;
    format->pb = io;
    format->flags |= AVFMT_FLAG_CUSTOM_IO;
    format->io_open = &Input::refuse_open;
    format->interrupt_callback = {&Input::interrupted, this};  // avformat_find_stream_info asks between packets
    format->max_streams = 16;
    format->codec_whitelist = av_strdup(decoder_names);
    AVDictionary* options = nullptr;
    if (std::strcmp(demuxer, "mov") == 0) {
      av_dict_set(&options, "enable_drefs", "0", 0);
      av_dict_set(&options, "use_mfra_for", "0", 0);  // the other index that leads elsewhere in the file
      // FFmpeg reads a chapter track once for each time it is listed; every pass after the first is quadratic in length.
      av_dict_set(&options, "ignore_chapters", "1", 0);
    }
    const int status = avformat_open_input(&format, "", av_find_input_format(demuxer), &options);  // frees on failure
    av_dict_free(&options);
    if (status < 0) return false;
    std::vector<AVDictionary*> limits(format->nb_streams, nullptr);
    for (auto& limit : limits) {
      av_dict_set_int(&limit, "max_pixels", int64_t{max_side} * max_side, 0);
      av_dict_set(&limit, "threads", "1", 0);
    }
    const int found = avformat_find_stream_info(format, limits.data());
    for (auto& limit : limits) av_dict_free(&limit);
    return found >= 0;
  }
};

// FFmpeg sizes an MP4's tables from numbers the header only declares, before it reads a sample: a file of a few
// kilobytes can name 90 million samples and cost 3 GB, or an edit list that has the index walked for hours. The tables
// are found by their names wherever they are outside the media data, so no nesting hides one, and each number is read
// the way FFmpeg's mov.c reads it. Two minutes of 48 kHz PCM, the longest real table, is 5.8 million.
// `indexes` gets the segment index boxes: FFmpeg would go on from the places they name, which may be in the media data.
bool declares_too_many_samples(std::string_view file, std::vector<size_t>& indexes) {
  constexpr uint64_t most = 12'000'000;
  constexpr uint64_t absurd = 1 << 29;  // no memory is taken for such a count, and text that spells a name reads as one
  constexpr uint64_t most_read = 4'000'000;  // entries of the tables that are read one by one here
  const auto number = [&](size_t at, int bytes) -> uint64_t {
    if (at + bytes > file.size()) return 0;
    uint64_t value = 0;
    for (int i = 0; i < bytes; ++i) value = value << 8 | uint8_t(file[at + i]);
    return value;
  };
  uint64_t samples = 0, chunks = 0, per_chunk = 0, edits = 1, composed = 0, grouped = 0, read = 0;
  for (size_t at = 0, next; at + 8 <= file.size(); at = next) {  // the top-level boxes
    uint64_t length = number(at, 4);
    if (length == 1) length = number(at + 8, 8);
    next = length >= 8 && length <= file.size() - at ? at + size_t(length) : file.size();
    if (file.substr(at + 4, 4) == "mdat") continue;
    // i: a box's name, its size before it, then its version, flags and fields. FFmpeg reads the fields even past the end.
    for (size_t i = at + 4; i + 4 <= next; ++i) {
      const auto name = file.substr(i, 4);
      if (name == "sidx") {
        indexes.push_back(i);
        continue;
      }
      const bool sizes = name == "stsz" || name == "stz2";
      const bool offsets = name == "stco" || name == "co64";
      const bool expanded = name == "ctts" || name == "sbgp";
      if (!sizes && !offsets && !expanded && name != "trun" && name != "stsc" && name != "elst" && name != "cmov") continue;
      const uint64_t declared_size = number(i - 4, 4);
      if (declared_size == 1) return true;  // a 64-bit box header: every field is 8 bytes further on
      const uint64_t left = next - (i - 4);  // FFmpeg cuts a box to what its parent has left
      const uint64_t box = declared_size == 0 || declared_size > left ? left : declared_size;
      const uint64_t room = box > 16 ? box - 16 : 0;  // for entries, after the size, name, version, flags and count
      const uint64_t listed = number(i + 8, 4);  // the count an edit list or a chunk table declares
      if (name == "cmov") {
        if (file.substr(i + 8, 4) == "dcom") return true;  // a compressed header hides its numbers
      } else if (name == "elst") {
        // FFmpeg counts the edits by the box's size, whatever the list says; each edit can walk the index.
        edits = std::max({edits, listed < absurd ? listed : 0, room / (number(i + 4, 1) == 1 ? 20 : 12)});
      } else if (offsets) {
        // FFmpeg cuts a count that is too large to the box's size.
        chunks += listed < absurd ? listed : room / (name == "stco" ? 4 : 8);
      } else if (sizes || name == "trun") {
        const uint64_t count = number(i + (sizes ? 12 : 8), 4);
        if (count < absurd) samples += count;
      } else {  // tables read entry by entry
        const bool composition = name == "ctts";
        const size_t count_at = i + (composition || name == "stsc" ? 8 : number(i + 4, 1) == 1 ? 16 : 12);
        const uint64_t declared = number(count_at, 4);
        if (declared >= absurd) continue;
        const int stride = name == "stsc" ? 12 : 8;
        const uint64_t entries = std::min<uint64_t>(declared, file.size() / stride);
        if ((read += entries) > most_read) return true;
        for (uint64_t entry = 0; entry < entries; ++entry) {
          const size_t here = count_at + 4 + entry * stride;
          if (name == "stsc") {
            per_chunk = std::max(per_chunk, number(here + 4, 4));  // samples in a chunk
          } else if (composition) {
            // HEVC lists every sample these counts name, however few the file has; a negative count is skipped.
            if (const uint64_t count = number(here, 4); count < 0x80000000u) composed += count;
          } else {
            grouped += number(here, 4);  // a sample group's, listed the same way
          }
        }
      }
    }
  }
  // Uncompressed sound is indexed by runs of up to 1024 samples inside each chunk, not by sample.
  const double indexed = std::max(double(samples), double(chunks) * double((per_chunk + 1023) / 1024));
  return indexed * double(edits) > double(most) || composed > most || grouped > most;
}

using Decoder = std::unique_ptr<AVCodecContext, void (*)(AVCodecContext*)>;

Decoder open_decoder(const AVStream* stream) {
  Decoder context(nullptr, [](AVCodecContext* c) { avcodec_free_context(&c); });
  const AVCodec* codec = avcodec_find_decoder(stream->codecpar->codec_id);
  if (!codec) return context;
  context.reset(avcodec_alloc_context3(codec));
  if (context && avcodec_parameters_to_context(context.get(), stream->codecpar) >= 0) {
    context->pkt_timebase = stream->time_base;
    context->max_pixels = int64_t{max_side} * max_side;
    context->thread_count = 4;
    if (avcodec_open2(context.get(), codec, nullptr) >= 0) return context;
  }
  context.reset();
  return context;
}

// Phones record sideways and say so in the stream: clockwise quarter turns that show the picture upright.
int quarter_turns(AVStream* stream) {
  const int32_t* matrix = nullptr;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(60, 31, 102)
  const AVPacketSideData* side = av_packet_side_data_get(stream->codecpar->coded_side_data,
                                                         stream->codecpar->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
  if (side && side->size >= 9 * sizeof(int32_t)) matrix = reinterpret_cast<const int32_t*>(side->data);
#else
  size_t size = 0;
  const uint8_t* side = av_stream_get_side_data(stream, AV_PKT_DATA_DISPLAYMATRIX, &size);
  if (side && size >= 9 * sizeof(int32_t)) matrix = reinterpret_cast<const int32_t*>(side);
#endif
  if (!matrix) return 0;
  const double degrees = -av_display_rotation_get(matrix);
  return std::isfinite(degrees) ? (int(std::lround(degrees / 90)) % 4 + 4) % 4 : 0;
}

int padded(int frames) { return frames <= 1 ? frames : ((frames - 2) / 8 + 1) * 8 + 1; }

// Decoded pictures to upright RGB of the request's size: converted with the stream's colours, then either a centre crop
// to multiples of 32, or, with a size given, the publisher's resize (bilinear, cover, centre crop).
class Picture {
 public:
  Picture(const VideoRequest& request, int turns) : request_(request), turns_(turns) {}
  ~Picture() { sws_freeContext(scaler_); }
  Picture(const Picture&) = delete;

  int width = 0, height = 0;  // of the output

  // `shape`: how wide a stored pixel is against its height.
  std::string add(const AVFrame* frame, AVRational shape, std::vector<uint8_t>& out) {
    if (frame->color_trc == AVCOL_TRC_SMPTE2084 || frame->color_trc == AVCOL_TRC_ARIB_STD_B67)
      return "HDR video is not supported: convert it to SDR first";
    if (!scaler_) {
      if (auto why = start(frame, shape); !why.empty()) return why;
    } else if (frame->width != source_width_ || frame->height != source_height_ || frame->format != format_) {
      return "the video changes its size or pixel format partway";
    }
    const int stride = (source_width_ * 3 + 63) / 64 * 64;
    uint8_t* rows[] = {raw_.data(), nullptr, nullptr, nullptr};
    const int strides[] = {stride, 0, 0, 0};
    if (sws_scale(scaler_, frame->data, frame->linesize, 0, source_height_, rows, strides) != source_height_)
      return damaged;

    const size_t first = out.size();
    out.resize(first + size_t(width) * height * 3);
    uint8_t* to = out.data() + first;
    if (copy_rows_) {
      // At the original scale the bilinear weights are zero. Copy the centre crop without the stride padding.
      const auto* from = raw_.data() + size_t((source_height_ - height) / 2) * stride + (source_width_ - width) / 2 * 3;
      for (int y = 0; y < height; ++y)
        std::memcpy(to + size_t(y) * width * 3, from + size_t(y) * stride, size_t(width) * 3);
      return {};
    }

    const int w = turns_ & 1 ? source_height_ : source_width_, h = turns_ & 1 ? source_width_ : source_height_;
    for (int y = 0; y < h; ++y) {
      uint8_t* row = upright_.data() + size_t(y) * w * 3;
      for (int x = 0; x < w; ++x) {
        const int sx = turns_ == 0 ? x : turns_ == 1 ? y : turns_ == 2 ? source_width_ - 1 - x : source_width_ - 1 - y;
        const int sy = turns_ == 0 ? y : turns_ == 1 ? source_height_ - 1 - x : turns_ == 2 ? source_height_ - 1 - y : x;
        std::memcpy(row + x * 3, raw_.data() + size_t(sy) * stride + sx * 3, 3);
      }
    }

    for (int y = 0; y < height; ++y) {
      const uint8_t* top = upright_.data() + size_t(rows_[y].first) * w * 3;
      const uint8_t* bottom = upright_.data() + size_t(rows_[y].second) * w * 3;
      const float fy = rows_[y].weight;
      for (int x = 0; x < width; ++x) {
        const Tap& tap = columns_[x];
        for (int c = 0; c < 3; ++c) {
          const float a = top[tap.first * 3 + c] + (top[tap.second * 3 + c] - top[tap.first * 3 + c]) * tap.weight;
          const float b = bottom[tap.first * 3 + c] + (bottom[tap.second * 3 + c] - bottom[tap.first * 3 + c]) * tap.weight;
          *to++ = uint8_t(a + (b - a) * fy + 0.5f);
        }
      }
    }
    return {};
  }

 private:
  struct Tap {
    int first, second;
    float weight;  // of the second
  };

  // torch.nn.functional.interpolate, bilinear, align_corners=False, then the centre crop.
  static std::vector<Tap> taps(int source, int resized, int size) {
    std::vector<Tap> out(static_cast<size_t>(size));
    const int crop = (resized - size) / 2;
    for (int i = 0; i < size; ++i) {
      const double at = std::clamp((i + crop + 0.5) * source / resized - 0.5, 0.0, double(source - 1));
      const int first = int(at);
      out[size_t(i)] = {first, std::min(first + 1, source - 1), float(at - first)};
    }
    return out;
  }

  std::string start(const AVFrame* frame, AVRational shape) {
    source_width_ = frame->width;
    source_height_ = frame->height;
    format_ = frame->format;
    if (source_width_ < 16 || source_height_ < 16 || source_width_ > max_side || source_height_ > max_side)
      return "the video must be 16 to 4096 pixels on each side";
    const int w = turns_ & 1 ? source_height_ : source_width_, h = turns_ & 1 ? source_width_ : source_height_;
    // Anamorphic video stores narrow or wide pixels. Players stretch them, and so does the clip.
    const double aspect = shape.num > 0 && shape.den > 0 ? av_q2d(shape) : 1;
    const double shown_width = turns_ & 1 ? w : w * aspect, shown_height = turns_ & 1 ? h * aspect : h;
    if (!(shown_width >= 1 && shown_width <= max_side && shown_height >= 1 && shown_height <= max_side))
      return "the video must be 16 to 4096 pixels on each side";
    int resized_width = int(std::lround(shown_width)), resized_height = int(std::lround(shown_height));
    width = resized_width / 32 * 32;
    height = resized_height / 32 * 32;
    if (request_.width) {
      width = request_.width;
      height = request_.height;
      const double scale = std::max(height / shown_height, width / shown_width);
      resized_width = std::max(width, int(std::ceil(shown_width * scale)));
      resized_height = std::max(height, int(std::ceil(shown_height * scale)));
    }
    if (width < 32 || height < 32) return "the video must be at least 32 pixels on each side";
    copy_rows_ = turns_ == 0 && w == resized_width && h == resized_height;
    if (!copy_rows_) {
      columns_ = taps(w, resized_width, width);
      rows_ = taps(h, resized_height, height);
      upright_.resize(size_t(w) * h * 3);
    }
    raw_.resize(size_t((source_width_ * 3 + 63) / 64 * 64) * source_height_ + 64);

    const auto pixel = static_cast<AVPixelFormat>(format_);
    const AVPixFmtDescriptor* layout = av_pix_fmt_desc_get(pixel);
    if (!layout || !sws_isSupportedInput(pixel)) return "the video's pixel format is not supported";
    scaler_ = sws_getContext(source_width_, source_height_, pixel, source_width_, source_height_, AV_PIX_FMT_RGB24,
                             SWS_BICUBIC | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT, nullptr, nullptr, nullptr);
    if (!scaler_) return "the video's pixel format is not supported";
    if (!(layout->flags & AV_PIX_FMT_FLAG_RGB)) {
      int matrix = source_height_ >= 720 ? SWS_CS_ITU709 : SWS_CS_ITU601;  // untagged: what players assume
      if (frame->colorspace == AVCOL_SPC_BT709) matrix = SWS_CS_ITU709;
      else if (frame->colorspace == AVCOL_SPC_BT470BG || frame->colorspace == AVCOL_SPC_SMPTE170M) matrix = SWS_CS_ITU601;
      else if (frame->colorspace == AVCOL_SPC_BT2020_NCL || frame->colorspace == AVCOL_SPC_BT2020_CL) matrix = SWS_CS_BT2020;
      const bool full = frame->color_range == AVCOL_RANGE_JPEG || std::strncmp(layout->name, "yuvj", 4) == 0;
      sws_setColorspaceDetails(scaler_, sws_getCoefficients(matrix), full, sws_getCoefficients(SWS_CS_DEFAULT), 1, 0,
                               1 << 16, 1 << 16);
    }
    return {};
  }

  const VideoRequest& request_;
  const int turns_;
  int source_width_ = 0, source_height_ = 0, format_ = -1;
  bool copy_rows_ = false;
  SwsContext* scaler_ = nullptr;
  std::vector<uint8_t> raw_, upright_;
  std::vector<Tap> columns_, rows_;
};

float audio_sample(const AVFrame* frame, int channel, int index) {
  const auto format = static_cast<AVSampleFormat>(frame->format);
  const bool planar = av_sample_fmt_is_planar(format);
  const uint8_t* data = frame->extended_data[planar ? channel : 0];
  const size_t at = planar ? size_t(index) : size_t(index) * frame->ch_layout.nb_channels + channel;
  double value = 0;
  switch (av_get_packed_sample_fmt(format)) {
    case AV_SAMPLE_FMT_U8: value = (data[at] - 128) / 128.0; break;
    case AV_SAMPLE_FMT_S16: value = reinterpret_cast<const int16_t*>(data)[at] / 32768.0; break;
    case AV_SAMPLE_FMT_S32: value = reinterpret_cast<const int32_t*>(data)[at] / 2147483648.0; break;
    case AV_SAMPLE_FMT_S64: value = double(reinterpret_cast<const int64_t*>(data)[at]) / 9223372036854775808.0; break;
    case AV_SAMPLE_FMT_FLT: value = reinterpret_cast<const float*>(data)[at]; break;
    case AV_SAMPLE_FMT_DBL: value = reinterpret_cast<const double*>(data)[at]; break;
    default: break;
  }
  return std::isfinite(value) ? float(std::clamp(value, -1.0, 1.0)) : 0.f;
}

std::string decode(std::string_view bytes, const VideoRequest& request, SourceVideo& out) {
  const bool mp4 = bytes.size() > 12 && bytes.substr(4, 4) == "ftyp";
  const bool matroska = bytes.size() > 4 && bytes.substr(0, 4) == std::string_view("\x1a\x45\xdf\xa3", 4);
  if (!mp4 && !matroska) return "provide an MP4, MOV, MKV or WebM video";
  if (request.frames && request.frames < 9) return "video editing needs at least 9 frames";

  std::vector<size_t> indexes;
  if (mp4 && declares_too_many_samples(bytes, indexes))
    return "the video's header declares more samples than video editing reads";
  // Without its segment indexes FFmpeg reads the file front to back, so it parses nothing the check above did not see.
  std::string unindexed;  // outlives the demuxer
  if (!indexes.empty()) {
    unindexed = bytes;
    for (const size_t at : indexes) unindexed.replace(at, 4, "skip");  // a box FFmpeg passes over
    bytes = unindexed;
  }

  Input input(bytes, request.max_decode_seconds);
  if (!input.open(mp4 ? "mov" : "matroska")) return input.late() ? too_slow : damaged;
  AVFormatContext* format = input.format;
  AVStream* video = nullptr;
  AVStream* audio = nullptr;
  for (unsigned i = 0; i < format->nb_streams; ++i) {
    AVStream* stream = format->streams[i];
    const auto type = stream->codecpar->codec_type;
    if (type == AVMEDIA_TYPE_VIDEO && !video && !(stream->disposition & AV_DISPOSITION_ATTACHED_PIC)) video = stream;
    else if (type == AVMEDIA_TYPE_AUDIO && !audio) audio = stream;
    else stream->discard = AVDISCARD_ALL;
  }
  if (!video) return "the file has no video";
  if (!video_codec(video->codecpar->codec_id)) return "use H.264, H.265, VP8, VP9 or MPEG-4 video";
  if (audio && !audio_codec(audio->codecpar->codec_id)) return "use AAC, Opus, Vorbis, MP3, FLAC, ALAC or PCM sound";
  if (video->codecpar->width > max_side || video->codecpar->height > max_side)
    return "the video must be 16 to 4096 pixels on each side";
  // An MP4 lists where every frame is: a file that ends before one of them was cut short.
  for (AVStream* stream : {video, audio}) {
    if (!stream || !mp4) continue;
    for (int i = 0, count = avformat_index_get_entries_count(stream); i < count; ++i) {
      const AVIndexEntry* entry = avformat_index_get_entry(stream, i);
      if (entry && entry->pos + entry->size > int64_t(bytes.size())) return damaged;
    }
  }
  const AVRational rate =
      video->avg_frame_rate.num > 0 && video->avg_frame_rate.den > 0 ? video->avg_frame_rate : video->r_frame_rate;
  const int fps = rate.num > 0 && rate.den > 0 ? int(std::llround(std::min(av_q2d(rate), 1e6))) : 0;
  if (fps < 1 || fps > 120) return "the video needs a frame rate from 1 to 120";

  const Decoder video_decoder = open_decoder(video);
  if (!video_decoder) return damaged;
  Decoder audio_decoder(nullptr, [](AVCodecContext* c) { avcodec_free_context(&c); });
  if (audio && !(audio_decoder = open_decoder(audio))) return damaged;

  const int longest = std::min(max_frames, int(max_seconds * fps));
  if (request.frames > longest)
    return "at " + std::to_string(fps) + " frames a second video editing takes at most " + std::to_string(longest) + " frames";
  const int limit = request.frames ? request.frames : longest;
  Picture picture(request, quarter_turns(video));
  int count = 0, sound_rate = 0, sound_channels = 0;
  double video_start = 0, sound_start = 0;
  std::vector<float> pcm;
  const auto packet = std::unique_ptr<AVPacket, void (*)(AVPacket*)>(av_packet_alloc(), [](AVPacket* p) { av_packet_free(&p); });
  const auto frame = std::unique_ptr<AVFrame, void (*)(AVFrame*)>(av_frame_alloc(), [](AVFrame* f) { av_frame_free(&f); });
  if (!packet || !frame) return "out of memory";

  // Sends one packet (null: the end) and takes every frame it gives.
  const auto feed = [&](AVCodecContext* decoder, const AVPacket* data, bool is_video) -> std::string {
    const int sent = avcodec_send_packet(decoder, data);
    if (sent < 0 && sent != AVERROR_EOF) return failure(sent);
    for (;;) {
      if (input.late()) return too_slow;
      const int status = avcodec_receive_frame(decoder, frame.get());
      if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return {};
      if (status < 0) return failure(status);
      if (frame->decode_error_flags || (frame->flags & AV_FRAME_FLAG_CORRUPT)) return damaged;
      const int64_t time = frame->best_effort_timestamp;
      const double seconds = time == AV_NOPTS_VALUE ? 0 : time * av_q2d(is_video ? video->time_base : audio->time_base);
      if (is_video) {
        if (count == limit) {
          if (!request.frames)
            return "the video is longer than " + std::to_string(limit) + " frames: set num_frames to edit its start";
          continue;
        }
        if (count == 0) video_start = seconds;
        const AVRational shape = av_guess_sample_aspect_ratio(format, video, frame.get());
        if (auto why = picture.add(frame.get(), shape, out.rgb); !why.empty()) return why;
        ++count;
        if (int64_t{picture.width} * picture.height * padded(count) > request.max_pixels)
          return "the clip is too large: choose a smaller size or fewer frames";
      } else {
        const int channels = frame->ch_layout.nb_channels;
        if (sound_rate == 0) {
          sound_rate = frame->sample_rate;
          sound_channels = channels;
          sound_start = seconds;
          if (sound_rate < 4000 || sound_rate > 192000 || channels < 1 || channels > 2)
            return "use mono or stereo sound at 4 to 192 kHz";
        }
        if (frame->sample_rate != sound_rate || channels != sound_channels) return "the sound changes its format partway";
        const size_t most = size_t(max_seconds) * size_t(sound_rate) * channels;
        for (int i = 0; i < frame->nb_samples && pcm.size() < most; ++i)
          for (int c = 0; c < channels; ++c) pcm.push_back(audio_sample(frame.get(), c, i));
      }
    }
  };
  const auto enough = [&] {
    if (!request.frames || count < request.frames) return false;
    if (!audio) return true;
    return sound_rate && sound_start + double(pcm.size() / sound_channels) / sound_rate >= video_start + double(count) / fps;
  };
  const auto full = [&] { return request.frames && count == limit; };  // every frame asked for is in
  while (!enough()) {
    if (input.late()) return too_slow;
    if (full()) video->discard = AVDISCARD_ALL;  // only the sound is still short: the demuxer passes over the picture
    const int status = av_read_frame(format, packet.get());
    if (status == AVERROR_EOF) break;
    if (status < 0 || (packet->flags & AV_PKT_FLAG_CORRUPT)) return input.late() ? too_slow : failure(status);
    std::string why;
    if (packet->stream_index == video->index) {
      if (!full()) why = feed(video_decoder.get(), packet.get(), true);
    } else if (audio && packet->stream_index == audio->index) {
      why = feed(audio_decoder.get(), packet.get(), false);
    }
    av_packet_unref(packet.get());
    if (!why.empty()) return why;
  }
  if (!full())
    if (auto why = feed(video_decoder.get(), nullptr, true); !why.empty()) return why;
  if (audio)
    if (auto why = feed(audio_decoder.get(), nullptr, false); !why.empty()) return why;

  if (request.frames && count < request.frames) return "the video has only " + std::to_string(count) + " frames";
  if (count < 9) return "video editing needs at least 9 frames";
  out.width = picture.width;
  out.height = picture.height;
  out.fps = fps;
  out.frames = count;
  const size_t frame_bytes = size_t(out.width) * out.height * 3;
  for (int i = count; i < padded(count); ++i) {
    out.rgb.resize(out.rgb.size() + frame_bytes);
    std::copy_n(out.rgb.end() - 2 * ptrdiff_t(frame_bytes), frame_bytes, out.rgb.end() - ptrdiff_t(frame_bytes));
  }
  if (!pcm.empty()) {
    out.rate = sound_rate;
    out.channels = sound_channels;
    const auto wanted = size_t(std::llround(double(padded(count)) / fps * sound_rate)) * sound_channels;
    // The sound starts where the video does: silence before a late track, nothing of an early one.
    const double late = std::clamp(sound_start - video_start, -max_seconds, max_seconds);
    const auto shift = size_t(std::llround(std::abs(late) * sound_rate)) * sound_channels;
    if (late > 0) pcm.insert(pcm.begin(), std::min(shift, wanted), 0.f);
    else pcm.erase(pcm.begin(), pcm.begin() + ptrdiff_t(std::min(shift, pcm.size())));
    pcm.resize(wanted);
    out.pcm = std::move(pcm);
  }
  return {};
}

}  // namespace

std::string decode_source_video(std::string_view bytes, const VideoRequest& request, SourceVideo& out) {
  out = {};
  // No single buffer FFmpeg sizes from a file's numbers gets larger than this, should the header check miss one. It holds
  // for the whole process: a long clip's sample index and its encoded output are well under it.
  static const bool limited = (av_max_alloc(size_t{512} << 20), true);
  static_cast<void>(limited);
  try {
    return decode(bytes, request, out);
  } catch (const std::bad_alloc&) {  // the frames of a long clip are hundreds of megabytes: refuse, keep the server up
    out = {};
    return video_too_big;
  }
}

}  // namespace vc
