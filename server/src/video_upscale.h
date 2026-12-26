// What the upscaler needs FFmpeg for: videos, frame by frame as the publisher's inference_realesrgan_video.py does
// them, and the picture formats the server has no codec for.
#pragma once

#include "real_esrgan.h"

#include <functional>
#include <string>
#include <string_view>

namespace vc {

struct UpscaledVideo {
  std::string mp4;  // H.264 where FFmpeg has an encoder for it, with the source's sound
  int width = 0, height = 0, frames = 0;
  double fps = 0;
};

// `fps` 0 keeps the source's frame rate. `progress` is told the frames written so far and the video's count. Throws std::invalid_argument for
// input that is not a video, and std::runtime_error when FFmpeg or the upscaler fails.
UpscaledVideo upscale_video(const std::string& ffmpeg, std::string_view video, media::RealEsrgan& model,
                            const media::SrOptions& options, double fps, const std::function<bool()>& cancelled,
                            const std::function<void(int frames, int total)>& progress);

// The FFmpeg demuxer of a WebP, BMP or TIFF picture, or null.
const char* picture_demuxer(std::string_view data);

// The picture rewritten: `from` is its demuxer, `to` png, jpg, webp, bmp or tiff. WebP is written lossless, as OpenCV
// writes it. `grey` keeps a JPEG of one channel.
std::string convert_picture(const std::string& ffmpeg, std::string_view data, const char* from, const std::string& to,
                            bool grey = false);

}  // namespace vc
