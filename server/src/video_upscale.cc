#include "video_upscale.h"

#include "util.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>

namespace vc {
namespace {

namespace fs = std::filesystem;

// FFmpeg as a child with a blocking pipe: frames go in on its stdin or come out of its stdout.
class Ffmpeg {
 public:
  enum class Pipe { none, from, to };

  Ffmpeg(const std::vector<std::string>& args, Pipe pipe, const fs::path& log) {
#if defined(_WIN32)
    (void)log;  // the child's errors go to NUL
    std::string error;
    if (!win::spawn(args, &child_, &error)) throw std::runtime_error("cannot run FFmpeg: " + error);
    if (pipe != Pipe::to) child_.input.reset();
    if (pipe != Pipe::from) child_.output.reset();
#elif defined(__ANDROID__) && __ANDROID_API__ < 28
    (void)args, (void)pipe, (void)log;
    throw std::runtime_error("this build cannot run FFmpeg, which video upscaling needs");
#else
    signal(SIGPIPE, SIG_IGN);  // a child that stops early is reported by write()
    int fds[2] = {-1, -1};
    if (pipe != Pipe::none && pipe_cloexec(fds) != 0) throw std::runtime_error("cannot make a pipe for FFmpeg");
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (pipe == Pipe::to) posix_spawn_file_actions_adddup2(&actions, fds[0], 0);
    else posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
    if (pipe == Pipe::from) posix_spawn_file_actions_adddup2(&actions, fds[1], 1);
    else posix_spawn_file_actions_addopen(&actions, 1, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&actions, 2, log.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0600);
    std::vector<char*> argv;
    for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
    argv.push_back(nullptr);
    const int status = spawn_with_pipes(&pid_, args.front().c_str(), &actions, argv.data(), environ, true);
    posix_spawn_file_actions_destroy(&actions);
    if (pipe == Pipe::to) {
      close(fds[0]);
      fd_ = fds[1];
    } else if (pipe == Pipe::from) {
      close(fds[1]);
      fd_ = fds[0];
    }
    if (status != 0) {
      pid_ = -1;
      close_pipe();
      throw std::runtime_error("cannot run FFmpeg (" + args.front() + ")");
    }
#endif
  }

  Ffmpeg(const Ffmpeg&) = delete;
  Ffmpeg& operator=(const Ffmpeg&) = delete;

  ~Ffmpeg() {
    kill();
    wait();
  }

  // Fills `data` unless the stream ends first; returns the bytes read.
  size_t read(void* data, size_t size) {
    auto* at = static_cast<char*>(data);
    size_t done = 0;
    while (done < size) {
      const size_t want = std::min<size_t>(size - done, 1 << 20);
#if defined(_WIN32)
      DWORD got = 0;
      if (win::transfer(child_.output.get(), at + done, static_cast<DWORD>(want), false, INFINITE, &got) != ERROR_SUCCESS || got == 0)
        break;
#else
      const ssize_t got = ::read(fd_, at + done, want);
      if (got < 0 && errno == EINTR) continue;
      if (got <= 0) break;
#endif
      done += static_cast<size_t>(got);
    }
    return done;
  }

  bool write(const void* data, size_t size) {
    auto* at = static_cast<char*>(const_cast<void*>(data));
    while (size) {
      const size_t want = std::min<size_t>(size, 1 << 20);
#if defined(_WIN32)
      DWORD put = 0;
      if (win::transfer(child_.input.get(), at, static_cast<DWORD>(want), true, INFINITE, &put) != ERROR_SUCCESS || put == 0)
        return false;
#else
      const ssize_t put = ::write(fd_, at, want);
      if (put < 0 && errno == EINTR) continue;
      if (put <= 0) return false;
#endif
      at += put;
      size -= static_cast<size_t>(put);
    }
    return true;
  }

  void close_pipe() {
#if defined(_WIN32)
    child_.input.reset();
    child_.output.reset();
#else
    if (fd_ >= 0) close(fd_);
    fd_ = -1;
#endif
  }

  void kill() {
#if defined(_WIN32)
    if (child_.process) TerminateProcess(child_.process.get(), 1);
#else
    if (pid_ > 0) ::kill(pid_, SIGKILL);
#endif
  }

  // The exit status, or -1 when it did not end by itself.
  int wait() {
#if defined(_WIN32)
    if (!child_.process) return status_;
    WaitForSingleObject(child_.process.get(), INFINITE);
    DWORD code = 1;
    status_ = GetExitCodeProcess(child_.process.get(), &code) ? static_cast<int>(code) : -1;
    child_.process.reset();
#else
    if (pid_ <= 0) return status_;
    int raw = 0;
    while (waitpid(pid_, &raw, 0) < 0 && errno == EINTR) {}
    status_ = WIFEXITED(raw) ? WEXITSTATUS(raw) : -1;
    pid_ = -1;
#endif
    close_pipe();
    return status_;
  }

 private:
#if defined(_WIN32)
  win::Child child_;
#else
  pid_t pid_ = -1;
  int fd_ = -1;
#endif
  int status_ = -1;
};

struct Folder {
  fs::path path;
  Folder() {
    std::random_device random;
    for (int attempt = 0; attempt < 8; ++attempt) {
      const auto candidate = fs::temp_directory_path() / ("mm-upscale-" + std::to_string(random()) + std::to_string(random()));
      std::error_code error;
      if (!fs::create_directory(candidate, error) || error) continue;
      fs::permissions(candidate, fs::perms::owner_all, error);
      path = candidate;
      return;
    }
    throw std::runtime_error("cannot make a temporary folder for the video");
  }
  ~Folder() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
};

std::string utf8_name(const fs::path& path) {
  const auto name = path.u8string();
  return std::string(name.begin(), name.end());
}

// The container, from its first bytes. Naming the demuxer keeps FFmpeg from taking an upload for a playlist, which
// would let it name other files.
const char* demuxer(std::string_view data) {
  if (data.size() >= 12) {
    const auto box = data.substr(4, 4);
    if (box == "ftyp" || box == "moov" || box == "mdat" || box == "wide" || box == "free" || box == "skip") return "mov";
    if (data.substr(0, 4) == "RIFF" && data.substr(8, 4) == "AVI ") return "avi";
  }
  if (data.substr(0, 4) == "\x1a\x45\xdf\xa3") return "matroska";
  if (data.substr(0, 3) == "FLV") return "flv";
  if (data.substr(0, 4) == "GIF8") return "gif";
  if (data.size() > 376 && data[0] == '\x47' && data[188] == '\x47' && data[376] == '\x47') return "mpegts";
  return nullptr;
}

std::vector<std::string> command(const std::string& ffmpeg, std::initializer_list<std::string> rest) {
  std::vector<std::string> args{ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"};
  args.insert(args.end(), rest.begin(), rest.end());
  return args;
}

std::string read_all(Ffmpeg& child) {
  std::string out;
  char buffer[4096];
  while (const size_t got = child.read(buffer, sizeof(buffer))) {
    out.append(buffer, got);
    if (out.size() > 16u << 20) break;
  }
  return out;
}

std::string tail(const fs::path& log) {
  std::ifstream file(log, std::ios::binary);
  std::string text{std::istreambuf_iterator<char>(file), {}};
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
  if (text.size() > 600) text.erase(0, text.size() - 600);
  return text.empty() ? text : ": " + text;
}

// libx264 is the publisher's encoder. An FFmpeg without it (an LGPL build) still has one of the others.
std::string h264_encoder(const std::string& ffmpeg, const fs::path& log) {
  static std::mutex mutex;
  static std::map<std::string, std::string> found;
  std::lock_guard lock(mutex);
  if (const auto it = found.find(ffmpeg); it != found.end()) return it->second;
  Ffmpeg list(command(ffmpeg, {"-encoders"}), Ffmpeg::Pipe::from, log);
  const auto text = read_all(list);
  if (list.wait() != 0) throw std::runtime_error("cannot run FFmpeg (" + ffmpeg + ")");
  std::string encoder = "mpeg4";
  for (const char* name : {"libx264", "libopenh264"}) {
    if (text.find(std::string(" ") + name + " ") != std::string::npos) {
      encoder = name;
      break;
    }
  }
  return found[ffmpeg] = encoder;
}

// Frames between two threads. A stage waits when the next one is behind by more than `capacity`.
class Frames {
 public:
  bool push(std::vector<uint8_t>&& frame) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] { return aborted_ || frames_.size() < 2; });
    if (aborted_) return false;
    frames_.push_back(std::move(frame));
    changed_.notify_all();
    return true;
  }
  std::optional<std::vector<uint8_t>> pop() {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] { return aborted_ || closed_ || !frames_.empty(); });
    if (aborted_ || frames_.empty()) return std::nullopt;
    auto frame = std::move(frames_.front());
    frames_.pop_front();
    changed_.notify_all();
    return frame;
  }
  void close() {
    std::lock_guard lock(mutex_);
    closed_ = true;
    changed_.notify_all();
  }
  void abort() {
    std::lock_guard lock(mutex_);
    aborted_ = true;
    changed_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<std::vector<uint8_t>> frames_;
  bool closed_ = false, aborted_ = false;
};

}  // namespace

const char* picture_demuxer(std::string_view data) {
  if (data.size() >= 12 && data.substr(0, 4) == "RIFF" && data.substr(8, 4) == "WEBP") return "webp_pipe";
  if (data.substr(0, 2) == "BM") return "bmp_pipe";
  if (data.substr(0, 4) == std::string_view("II*\0", 4) || data.substr(0, 4) == std::string_view("MM\0*", 4)) return "tiff_pipe";
  return nullptr;
}

std::string convert_picture(const std::string& ffmpeg, std::string_view data, const char* from, const std::string& to,
                            bool grey) {
  const Folder folder;
  const auto input = utf8_name(folder.path / "input"), output = utf8_name(folder.path / "output");
  const auto log = folder.path / "ffmpeg.log";
  {
    std::ofstream file(folder.path / "input", std::ios::binary);
    file.write(data.data(), static_cast<std::streamsize>(data.size()));
    if (!file.flush()) throw std::runtime_error("cannot write the picture to a temporary file");
  }
  auto args = command(ffmpeg, {"-protocol_whitelist", "file,pipe", "-f", from, "-i", input, "-frames:v", "1", "-f", "image2pipe"});
  // FFmpeg decodes every lossless WebP as ARGB. OpenCV, which the publisher reads with, gives three channels when the header
  // says alpha is unused, and a fourth would run the network a second time on a blank one.
  const auto chunk = data.size() > 24 && std::string_view(from) == "webp_pipe" ? data.substr(12, 4) : std::string_view();
  if ((chunk == "VP8L" && !(data[24] & 0x10)) || (chunk == "VP8X" && !(data[20] & 0x10)))
    args.insert(args.end(), {"-pix_fmt", "rgb24"});
  if (to == "jpg" || to == "jpeg")
    args.insert(args.end(), {"-c:v", "mjpeg", "-q:v", "2", "-pix_fmt", grey ? "gray" : "yuvj420p"});
  else if (to == "webp")
    args.insert(args.end(), {"-c:v", "libwebp", "-lossless", "1"});
  else
    args.insert(args.end(), {"-c:v", to == "tif" ? std::string("tiff") : to});
  args.push_back(output);
  Ffmpeg convert(args, Ffmpeg::Pipe::none, log);
  if (convert.wait() != 0) throw std::runtime_error("FFmpeg could not convert the picture" + tail(log));
  std::ifstream file(folder.path / "output", std::ios::binary);
  std::string out{std::istreambuf_iterator<char>(file), {}};
  if (out.empty()) throw std::runtime_error("FFmpeg made no picture" + tail(log));
  return out;
}

UpscaledVideo upscale_video(const std::string& ffmpeg, std::string_view video, media::RealEsrgan& model,
                            const media::SrOptions& options, double fps, const std::function<bool()>& cancelled,
                            const std::function<void(int frames, int total)>& progress) {
  const char* format = demuxer(video);
  if (!format) throw std::invalid_argument("not a video this server reads (MP4, MOV, MKV, WebM, AVI, FLV, GIF or MPEG-TS)");
  const Folder folder;
  const auto input = utf8_name(folder.path / "input"), pictures = utf8_name(folder.path / "video.mp4"),
             output = utf8_name(folder.path / "output.mp4");
  const auto log = folder.path / "ffmpeg.log";
  {
    std::ofstream file(folder.path / "input", std::ios::binary);
    file.write(video.data(), static_cast<std::streamsize>(video.size()));
    if (!file.flush()) throw std::runtime_error("cannot write the uploaded video to a temporary file");
  }
  const auto source = [&](std::initializer_list<std::string> rest) {
    auto args = command(ffmpeg, {"-protocol_whitelist", "file,pipe", "-f", format, "-i", input});
    args.insert(args.end(), rest.begin(), rest.end());
    return args;
  };

  // Size and frame rate, from the header FFmpeg writes before the first frame.
  int width = 0, height = 0;
  long rate = 0, per = 1;
  {
    Ffmpeg probe(source({"-map", "0:v:0", "-frames:v", "1", "-f", "yuv4mpegpipe", "-strict", "-1", "-pix_fmt", "yuv444p", "pipe:1"}),
                 Ffmpeg::Pipe::from, log);
    std::string header;
    for (char byte = 0; header.size() < 512 && probe.read(&byte, 1) == 1 && byte != '\n';) header.push_back(byte);
    size_t at = 0;
    while ((at = header.find(' ', at)) != std::string::npos) {
      ++at;
      if (at >= header.size()) break;
      const char* value = header.c_str() + at + 1;
      if (header[at] == 'W') width = std::atoi(value);
      if (header[at] == 'H') height = std::atoi(value);
      if (header[at] == 'F') {
        rate = std::atol(value);
        if (const auto colon = header.find(':', at); colon != std::string::npos) per = std::atol(header.c_str() + colon + 1);
      }
    }
  }
  if (width <= 0 || height <= 0) throw std::invalid_argument("FFmpeg cannot read a video stream from this file" + tail(log));
  if (int64_t(width) * height > 64'000'000) throw std::invalid_argument("video frames are limited to 64 megapixels");
  if (fps <= 0) fps = rate > 0 && per > 0 ? double(rate) / double(per) : 24;
  const std::string frame_rate = rate > 0 && per > 0 && fps == double(rate) / double(per)
                                     ? std::to_string(rate) + "/" + std::to_string(per)
                                     : std::to_string(fps);
  const auto encoder = h264_encoder(ffmpeg, log);
  // The number of frames, for the progress report: one line of framecrc for each packet, read without decoding.
  int total = 0;
  {
    Ffmpeg count(source({"-map", "0:v:0", "-c", "copy", "-f", "framecrc", "pipe:1"}), Ffmpeg::Pipe::from, log);
    const auto lines = read_all(count);
    for (size_t at = 0; at < lines.size(); at = lines.find('\n', at) + 1) {
      total += lines[at] != '#';
      if (lines.find('\n', at) == std::string::npos) break;
    }
  }

  UpscaledVideo result;
  result.fps = fps;
  const size_t frame_bytes = size_t(width) * height * 3;
  Ffmpeg decode(source({"-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"}), Ffmpeg::Pipe::from, log);
  std::optional<Ffmpeg> encode;
  Frames decoded, upscaled;
  std::atomic<bool> encoder_failed{false};
  // Decoding, the network and encoding run at the same time: a frame is decoded while the one before is upscaled.
  std::thread reader([&] {
    for (;;) {
      std::vector<uint8_t> frame(frame_bytes);
      if (decode.read(frame.data(), frame_bytes) != frame_bytes || !decoded.push(std::move(frame))) break;
    }
    decoded.close();
  });
  std::thread writer;
  const auto stop = [&] {
    decoded.abort();
    upscaled.abort();
    decode.kill();
    if (encode) encode->kill();
    if (reader.joinable()) reader.join();
    if (writer.joinable()) writer.join();
  };
  try {
    while (auto frame = decoded.pop()) {
      if (cancelled()) throw std::runtime_error("cancelled");
      media::SrImage image;
      image.width = width;
      image.height = height;
      image.bytes = std::move(*frame);
      auto larger = model.upscale(image, options, cancelled);
      if (!encode) {
        result.width = larger.width;
        result.height = larger.height;
        if (larger.width % 2 || larger.height % 2)
          throw std::invalid_argument("outscale gives " + std::to_string(larger.width) + "x" + std::to_string(larger.height) +
                                      ", and H.264 needs even sides");
        // OpenH264 stops at H.264 level 5.2, 4096x2304; larger videos from an FFmpeg without libx264 are MPEG-4.
        const auto codec = encoder == "libopenh264" && int64_t(larger.width) * larger.height > 4096 * 2304 ? "mpeg4" : encoder;
        auto args = command(ffmpeg, {"-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                     std::to_string(larger.width) + "x" + std::to_string(larger.height), "-r", frame_rate,
                                     "-i", "pipe:0", "-an", "-c:v", codec, "-pix_fmt", "yuv420p"});
        if (codec == "libopenh264") {  // a fixed quantiser; the bit rate then only selects the H.264 level
          const auto bits = std::min<int64_t>(int64_t(2.0 * larger.width * larger.height * fps), 50'000'000);
          args.insert(args.end(), {"-qmin", "16", "-qmax", "16", "-b:v", std::to_string(bits)});
        } else if (codec == "mpeg4") {
          args.insert(args.end(), {"-q:v", "3"});
        }
        args.push_back(pictures);
        encode.emplace(args, Ffmpeg::Pipe::to, log);
        writer = std::thread([&] {
          while (auto next = upscaled.pop()) {
            if (encode->write(next->data(), next->size())) continue;
            encoder_failed = true;
            decoded.abort();
            upscaled.abort();
            break;
          }
        });
      }
      if (!upscaled.push(std::move(larger.bytes))) break;
      ++result.frames;
      progress(result.frames, std::max(total, result.frames));
    }
    upscaled.close();
    if (writer.joinable()) writer.join();
    decoded.abort();
    reader.join();
  } catch (...) {
    stop();
    throw;
  }
  if (encoder_failed) {
    stop();
    throw std::runtime_error("FFmpeg could not encode the video with " + encoder + tail(log));
  }
  if (decode.wait() != 0 && result.frames == 0) throw std::invalid_argument("FFmpeg cannot decode this video" + tail(log));
  if (result.frames == 0) throw std::invalid_argument("the video has no frames");
  encode->close_pipe();
  if (encode->wait() != 0) throw std::runtime_error("FFmpeg could not encode the video with " + encoder + tail(log));

  // The source's sound goes in beside the new pictures, as it is when MP4 can hold it, else as AAC.
  bool muxed = false;
  for (const char* audio : {"copy", "aac"}) {
    Ffmpeg mux(command(ffmpeg, {"-y", "-i", pictures, "-protocol_whitelist", "file,pipe", "-f", format, "-i", input, "-map",
                                "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", audio, output}),
               Ffmpeg::Pipe::none, log);
    if ((muxed = mux.wait() == 0)) break;
  }
  if (!muxed) throw std::runtime_error("FFmpeg could not add the sound to the video" + tail(log));
  std::ifstream file(folder.path / "output.mp4", std::ios::binary);
  result.mp4.assign(std::istreambuf_iterator<char>(file), {});
  if (result.mp4.empty()) throw std::runtime_error("FFmpeg made no video" + tail(log));
  return result;
}

}  // namespace vc
