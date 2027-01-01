// Server helpers: base64, multipart/form-data, WAV and ffmpeg audio decoding, subtitle formats, logging.
#pragma once

#if defined(_WIN32)
#include "vc/windows_process.h"
#else
#include "vc/posix_process.h"
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iostream>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "vc/audio.h"
#include "vc/transcript.h"

#if !defined(_WIN32)
extern char** environ;
#endif

namespace vc {

inline std::string base64(std::string_view in) {
  static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  // Sized once and written through a pointer: appending took 4 ms a picture. The padding is already there.
  std::string out((in.size() + 2) / 3 * 4, '=');
  char* to = out.data();
  size_t i = 0;
  for (; i + 2 < in.size(); i += 3, to += 4) {
    uint32_t v = (uint8_t(in[i]) << 16) | (uint8_t(in[i + 1]) << 8) | uint8_t(in[i + 2]);
    to[0] = t[v >> 18];
    to[1] = t[(v >> 12) & 63];
    to[2] = t[(v >> 6) & 63];
    to[3] = t[v & 63];
  }
  if (i + 1 == in.size()) {
    uint32_t v = uint8_t(in[i]) << 16;
    to[0] = t[v >> 18];
    to[1] = t[(v >> 12) & 63];
  } else if (i + 2 == in.size()) {
    uint32_t v = (uint8_t(in[i]) << 16) | (uint8_t(in[i + 1]) << 8);
    to[0] = t[v >> 18];
    to[1] = t[(v >> 12) & 63];
    to[2] = t[(v >> 6) & 63];
  }
  return out;
}

inline bool ct_equal(std::string_view a, std::string_view b) {
  unsigned char d = a.size() != b.size();
  const size_t n = std::max(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) d |= (i < a.size() ? a[i] : 0) ^ (i < b.size() ? b[i] : 0);
  return d == 0;
}

inline std::string new_request_id() {
  static thread_local std::mt19937_64 rng(std::random_device{}() ^ uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
  char b[32];
  std::snprintf(b, sizeof(b), "req_%016llx", (unsigned long long)rng());
  return b;
}

inline bool valid_request_id(std::string_view s) {
  if (s.empty() || s.size() > 64) return false;
  for (char c : s)
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.')) return false;
  return true;
}

// Whether arrays and objects lie more than `most` levels deep in this JSON text.
inline bool json_deeper_than(std::string_view text, int most) {
  int depth = 0;
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '[' || text[i] == '{') {
      if (++depth > most) return true;
    } else if (text[i] == ']' || text[i] == '}') {
      --depth;
    } else if (text[i] == '"') {  // skip the string: a quote after an odd number of backslashes is part of it
      for (bool escaped = true; escaped;) {
        i = text.find('"', i + 1);
        if (i == text.npos) return false;
        size_t slashes = i;
        while (text[slashes - 1] == '\\') --slashes;
        escaped = (i - slashes) % 2;
      }
    }
  }
  return false;
}

// JSON from a client; discarded if it is invalid or has more than the 64 levels that the engines read (json_lite.h).
// nlohmann reads any depth, but copying or writing a value takes one call a level, more than a thread's stack may hold.
inline nlohmann::json parse_client_json(std::string_view text) {
  if (json_deeper_than(text, 64)) return nlohmann::json::value_t::discarded;
  return nlohmann::json::parse(text, nullptr, false);
}

// Whether a word of a form is UTF-8. JSON from a client is checked by its parser; nlohmann throws when it writes any
// other bad byte, and an exception there ends the process.
inline bool is_utf8(const std::string& text) {
  try {
    static_cast<void>(nlohmann::json(text).dump());
  } catch (const nlohmann::json::type_error&) {
    return false;
  }
  return true;
}

// JSON that carries text from a model: a byte that is not UTF-8 becomes U+FFFD. nlohmann's plain dump() throws instead,
// and an exception in the reply path ends the process.
inline std::string dump_text(const nlohmann::json& j) {
  return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

// A stream of raw audio has no place for an error, so the server cuts it off. A client that sends "TE: x-stream-error"
// gets the engine's error as a trailer instead: {"status":N,"error":{...}}. TE is for one connection, so
// `multimodal serve` asks its runner for itself, and an older one passes nothing on.
inline constexpr char kStreamError[] = "x-stream-error";
inline constexpr char kStreamErrorTrailer[] = "X-Stream-Error";

// The trailer's value: one line of ASCII that fits a header. httplib percent-decodes what it reads.
inline std::string stream_error_value(nlohmann::json failed) {
  if (auto& message = failed["error"]["message"]; message.is_string() && message.get_ref<std::string&>().size() > 1000)
    message.get_ref<std::string&>().resize(1000);
  std::string value;
  for (const char c : failed.dump(-1, ' ', true, nlohmann::json::error_handler_t::replace))
    if (c == '%') value += "%25";
    else value += c;
  return value;
}

// The same bytes as dump_text for the reply of a picture or a clip, with its base64 ("image_b64", "video_b64" and the
// "b64_json" of "data") copied as it stands. nlohmann::json writes a string a byte at a time and checks each one for
// UTF-8 and escapes, which base64 never needs: that was tens of milliseconds for the megabytes of one picture.
inline std::string dump_media(const nlohmann::json& reply) {
  const auto encoded = [](const std::string& name, const nlohmann::json& value) {
    return value.is_string() && (name == "image_b64" || name == "video_b64" || name == "b64_json");
  };
  std::string out;
  const auto write = [&](const nlohmann::json& object, const auto& self) -> void {
    out += '{';
    for (const auto& [name, value] : object.items()) {
      if (out.back() != '{') out += ',';
      (out += dump_text(name)) += ':';
      if (encoded(name, value)) {
        ((out += '"') += value.template get_ref<const std::string&>()) += '"';
      } else if (name == "data" && value.is_array()) {
        out += '[';
        for (const auto& item : value) {
          if (out.back() != '[') out += ',';
          if (item.is_object()) self(item, self);
          else out += dump_text(item);
        }
        out += ']';
      } else {
        out += dump_text(value);
      }
    }
    out += '}';
  };
  if (!reply.is_object()) return dump_text(reply);
  // Room for the base64 from the start: a string that grows would copy the megabytes again.
  size_t size = 4096;
  const auto count = [&](const nlohmann::json& object) {
    if (object.is_object())
      for (const auto& [name, value] : object.items())
        if (encoded(name, value)) size += value.get_ref<const std::string&>().size();
  };
  count(reply);
  if (const auto data = reply.find("data"); data != reply.end() && data->is_array())
    for (const auto& item : *data) count(item);
  out.reserve(size);
  write(reply, write);
  return out;
}

// One JSON object per line on stderr. Never pass request text or audio here.
inline void log_json(nlohmann::json j) {
  static std::mutex mu;
  const auto now = std::chrono::system_clock::now();
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
  std::time_t s = ms / 1000;
  std::tm tm{};
#if defined(_WIN32)
  gmtime_s(&tm, &s);
#else
  gmtime_r(&s, &tm);
#endif
  char ts[64];
  std::snprintf(ts, sizeof(ts), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                tm.tm_hour, tm.tm_min, tm.tm_sec, int(ms % 1000));
  j["ts"] = ts;
  if (!j.contains("level")) j["level"] = "info";
  const std::string line = dump_text(j) + "\n";
  std::lock_guard<std::mutex> lk(mu);
  std::fwrite(line.data(), 1, line.size(), stderr);
}

// ------------------------------------------------------------------------------------ multipart/form-data
struct Part {
  std::string name, filename, content_type, data;
};

inline std::optional<std::string> header_param(std::string_view h, std::string_view key) {
  size_t p = 0;
  while ((p = h.find(key, p)) != std::string_view::npos) {
    const bool start_ok = p == 0 || h[p - 1] == ';' || h[p - 1] == ' ';
    const size_t eq = p + key.size();
    if (start_ok && eq < h.size() && h[eq] == '=') {
      size_t v = eq + 1;
      if (v < h.size() && h[v] == '"') {
        size_t e = h.find('"', v + 1);
        if (e == std::string_view::npos) return std::nullopt;
        return std::string(h.substr(v + 1, e - v - 1));
      }
      size_t e = h.find(';', v);
      std::string_view val = h.substr(v, e == std::string_view::npos ? std::string_view::npos : e - v);
      while (!val.empty() && val.back() == ' ') val.remove_suffix(1);
      return std::string(val);
    }
    p = eq;
  }
  return std::nullopt;
}

inline bool parse_multipart(std::string_view content_type, std::string_view body, std::vector<Part>* out,
                            std::string* err) {
  auto b = header_param(content_type, "boundary");
  if (!b || b->empty() || b->size() > 200) {
    *err = "multipart/form-data needs a boundary";
    return false;
  }
  const std::string delim = "--" + *b;
  size_t pos = body.find(delim);
  if (pos == std::string_view::npos) {
    *err = "multipart body has no boundary";
    return false;
  }
  pos += delim.size();
  while (true) {
    if (body.substr(pos, 2) == "--") return true;  // closing delimiter
    if (body.substr(pos, 2) != "\r\n") {
      *err = "malformed multipart delimiter";
      return false;
    }
    pos += 2;
    const size_t hend = body.find("\r\n\r\n", pos);
    if (hend == std::string_view::npos) {
      *err = "malformed multipart headers";
      return false;
    }
    Part part;
    std::string_view headers = body.substr(pos, hend - pos);
    size_t lp = 0;
    while (lp <= headers.size()) {
      size_t le = headers.find("\r\n", lp);
      std::string_view line = headers.substr(lp, le == std::string_view::npos ? std::string_view::npos : le - lp);
      std::string lower(line);
      for (auto& c : lower) c = char(std::tolower(static_cast<unsigned char>(c)));
      if (lower.rfind("content-disposition:", 0) == 0) {
        if (auto n = header_param(line, "name")) part.name = *n;
        if (auto f = header_param(line, "filename")) part.filename = *f;
      } else if (lower.rfind("content-type:", 0) == 0) {
        std::string_view v = line.substr(13);
        while (!v.empty() && v.front() == ' ') v.remove_prefix(1);
        part.content_type = std::string(v);
      }
      if (le == std::string_view::npos) break;
      lp = le + 2;
    }
    const size_t dstart = hend + 4;
    const size_t next = body.find("\r\n" + delim, dstart);
    if (next == std::string_view::npos) {
      *err = "multipart part is not terminated";
      return false;
    }
    part.data = std::string(body.substr(dstart, next - dstart));
    out->push_back(std::move(part));
    pos = next + 2 + delim.size();
  }
}

// ------------------------------------------------------------------------------------ audio decoding
constexpr size_t kMaxDecodeSeconds = 4 * 3600;  // 0.9 GB of samples
inline constexpr char kTooLong[] = "the recording is longer than 4 hours; send it in parts";
// The second attempt reads through FFmpeg's cache, which can seek: an MP4 with its index at the end needs that. Without
// -read_ahead_limit the cache cannot skip past the media to the index. The cache, unlike the pipe, lets an upload that
// lists other files open them, so it is held to these two protocols.
inline std::vector<std::string> ffmpeg_decode_args(const std::string& ffmpeg, int rate, bool cached) {
  std::vector<std::string> args{ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"};
  if (cached) args.insert(args.end(), {"-protocol_whitelist", "cache,pipe", "-read_ahead_limit", "-1"});
  args.insert(args.end(), {"-i", cached ? "cache:pipe:0" : "pipe:0", "-f", "f32le", "-ac", "1", "-ar",
                           std::to_string(rate), "pipe:1"});
  return args;
}
#if !defined(_WIN32)
// Any container ffmpeg can read -> mono float32 at `rate`, in a child process that is stopped after `timeout_ms` without a sample.
inline bool ffmpeg_decode(const std::string& ffmpeg, std::string_view input, int rate, std::vector<float>* out,
                          std::string* err, int timeout_ms = 30000, bool cached = false) {
  int in_pipe[2], out_pipe[2];
  if (pipe_cloexec(in_pipe) != 0) {
    *err = "pipe failed";
    return false;
  }
  if (pipe_cloexec(out_pipe) != 0) {
    close(in_pipe[0]);
    close(in_pipe[1]);
    *err = "pipe failed";
    return false;
  }
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_adddup2(&fa, in_pipe[0], 0);
  posix_spawn_file_actions_adddup2(&fa, out_pipe[1], 1);
  posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
  const auto args = ffmpeg_decode_args(ffmpeg, rate, cached);
  std::vector<char*> argv;
  for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
  argv.push_back(nullptr);
  pid_t pid;
  const int rc = spawn_with_pipes(&pid, ffmpeg.c_str(), &fa, argv.data(), environ);
  posix_spawn_file_actions_destroy(&fa);
  close(in_pipe[0]);
  close(out_pipe[1]);
  if (rc != 0) {
    close(in_pipe[1]);
    close(out_pipe[0]);
    *err = "audio decoder (ffmpeg) is not available";
    return false;
  }
  std::thread writer([fd = in_pipe[1], input] {
    signal(SIGPIPE, SIG_IGN);
    size_t off = 0;
    while (off < input.size()) {
      ssize_t n = write(fd, input.data() + off, input.size() - off);
      if (n <= 0) break;
      off += size_t(n);
    }
    close(fd);
  });
  std::string raw;
  char buf[65536];
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  bool timed_out = false;
  while (true) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
    if (left.count() <= 0) {
      timed_out = true;
      break;
    }
    pollfd pfd{out_pipe[0], POLLIN, 0};
    if (poll(&pfd, 1, int(left.count())) <= 0) continue;
    ssize_t n = read(out_pipe[0], buf, sizeof(buf));
    if (n <= 0) break;
    raw.append(buf, size_t(n));
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    if (raw.size() > kMaxDecodeSeconds * rate * 4) break;
  }
  const bool too_long = raw.size() > kMaxDecodeSeconds * rate * 4;
  close(out_pipe[0]);
  if (timed_out) kill(pid, SIGKILL);
  int status = 0;
  waitpid(pid, &status, 0);
  writer.join();
  if (timed_out || too_long) {
    *err = too_long ? kTooLong : "audio decoding timed out";
    return false;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || raw.size() < 4) {
    if (!cached) {
      std::string().swap(raw);
      return ffmpeg_decode(ffmpeg, input, rate, out, err, timeout_ms, true);
    }
    *err = "the file could not be decoded as audio";
    return false;
  }
  out->resize(raw.size() / 4);
  std::memcpy(out->data(), raw.data(), out->size() * 4);
  return true;
}
#else
inline bool ffmpeg_decode(const std::string& ffmpeg, std::string_view input, int rate, std::vector<float>* out,
                          std::string* err, int timeout_ms = 30000, bool cached = false) {
  // FFmpeg's cache makes a temporary file that a stopped FFmpeg cannot delete on Windows. The second attempt therefore
  // runs in a folder of its own, under TMP or the current folder as the FFmpeg build prefers, and the folder is removed.
  struct Scratch {
    std::filesystem::path path;
    ~Scratch() {
      std::error_code ignored;
      if (!path.empty()) std::filesystem::remove_all(path, ignored);
    }
  } scratch;
  std::vector<std::string> environment;
  if (cached) {
    std::error_code failed;
    const auto folder = std::filesystem::temp_directory_path(failed) /
                        ("mm-decode-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(GetCurrentThreadId()));
    if (!failed) std::filesystem::create_directory(folder, failed);
    if (!failed) {
      scratch.path = folder;
      const auto name = folder.u8string();
      environment.push_back("TMP=" + std::string(name.begin(), name.end()));
    }
  }
  win::Child child;
  if (!win::spawn(ffmpeg_decode_args(ffmpeg, rate, cached), &child, err, environment, scratch.path))
    return false;
  std::thread writer([pipe = std::move(child.input), input, timeout_ms] {
    size_t at = 0;
    while (at < input.size()) {
      DWORD sent = 0;
      const auto bytes = static_cast<DWORD>(std::min<size_t>(input.size() - at, 65536));
      if (win::transfer(pipe.get(), const_cast<char*>(input.data()) + at, bytes, true, timeout_ms, &sent) !=
              ERROR_SUCCESS || sent == 0)
        break;
      at += sent;
    }
  });
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  const auto remaining = [&] {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
    return static_cast<DWORD>(std::max<int64_t>(0, left.count()));
  };
  std::string raw;
  char buf[65536];
  DWORD rc = ERROR_SUCCESS;
  while (true) {
    DWORD got = 0;
    rc = win::transfer(child.output.get(), buf, sizeof(buf), false, remaining(), &got);
    if (rc != ERROR_SUCCESS || got == 0) break;
    raw.append(buf, got);
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    if (raw.size() > kMaxDecodeSeconds * rate * 4) break;
  }
  const bool too_long = raw.size() > kMaxDecodeSeconds * rate * 4;
  child.output.reset();
  bool timed_out = rc == ERROR_TIMEOUT;
  if (timed_out || WaitForSingleObject(child.process.get(), remaining()) != WAIT_OBJECT_0) {
    timed_out = true;
    TerminateProcess(child.process.get(), 1);
    WaitForSingleObject(child.process.get(), INFINITE);
  }
  writer.join();
  DWORD status = 1;
  GetExitCodeProcess(child.process.get(), &status);
  if (!cached && !too_long && !timed_out && (status != 0 || raw.size() < 4)) {
    std::string().swap(raw);
    return ffmpeg_decode(ffmpeg, input, rate, out, err, timeout_ms, true);
  }
  if (too_long || timed_out || status != 0 || raw.size() < 4) {
    *err = too_long    ? kTooLong
           : timed_out ? "audio decoding timed out"
                       : "the file could not be decoded as audio";
    return false;
  }
  out->resize(raw.size() / 4);
  std::memcpy(out->data(), raw.data(), out->size() * 4);
  return true;
}
#endif

// ---- server-side encoding for plugins that emit only PCM (s16le mono) ----
inline const char* content_type_for(const std::string& f, bool sse) {
  if (sse) return "text/event-stream";
  if (f == "pcm") return "audio/pcm";
  if (f == "wav") return "audio/wav";
  if (f == "mp3") return "audio/mpeg";
  if (f == "opus") return "audio/ogg";
  if (f == "aac") return "audio/aac";
  if (f == "flac") return "audio/flac";
  return "application/octet-stream";
}

// A canonical 44-byte PCM WAV header (s16le, mono unless told otherwise).
inline std::string wav_header(int rate, uint32_t data_bytes, int channels = 1) {
  std::string h(44, '\0');
  auto put32 = [&](size_t o, uint32_t v) { for (int i = 0; i < 4; ++i) h[o + i] = char((v >> (8 * i)) & 0xff); };
  auto put16 = [&](size_t o, uint16_t v) { h[o] = char(v & 0xff); h[o + 1] = char(v >> 8); };
  std::memcpy(&h[0], "RIFF", 4);
  put32(4, 36u + data_bytes);
  std::memcpy(&h[8], "WAVEfmt ", 8);
  put32(16, 16);
  put16(20, 1);   // PCM
  put16(22, uint16_t(channels));
  put32(24, uint32_t(rate));
  put32(28, uint32_t(rate) * 2u * uint32_t(channels));
  put16(32, uint16_t(2 * channels));
  put16(34, 16);
  std::memcpy(&h[36], "data", 4);
  put32(40, data_bytes);
  return h;
}

// FFmpeg writes FLAC to a pipe and cannot go back to say how long it is. This puts the number of samples into the
// STREAMINFO block at the start of a whole file.
inline void set_flac_samples(std::string& flac, uint64_t samples) {
  if (flac.size() < 42 || flac.compare(0, 4, "fLaC") != 0 || (flac[4] & 0x7f) != 0) return;
  flac[21] = char((flac[21] & 0xf0) | ((samples >> 32) & 0x0f));  // a 36-bit big-endian number from here
  for (int i = 0; i < 4; ++i) flac[22 + i] = char((samples >> (24 - 8 * i)) & 0xff);
}

// An ffmpeg child that reads s16le mono PCM at `rate` on stdin and writes `fmt` (mp3 | opus | aac | flac) on stdout.
// Both pipe ends returned non-blocking and close-on-exec; the caller drives them (Asio) and reaps with reap_child.
struct EncoderProc {
#if defined(_WIN32)
  HANDLE pid = nullptr;
  HANDLE in = nullptr, out = nullptr;
#else
  pid_t pid = -1;
  int in = -1, out = -1;
#endif
};
inline bool spawn_encoder(const std::string& ffmpeg, const std::string& fmt, int rate, EncoderProc* p, std::string* err) {
  std::vector<std::string> a = {ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar",
                                std::to_string(rate), "-ac", "1", "-i", "pipe:0"};
  if (fmt == "mp3") a.insert(a.end(), {"-c:a", "libmp3lame", "-b:a", "128k", "-write_xing", "0", "-f", "mp3"});
  else if (fmt == "opus") {
    const bool ok_rate = rate == 8000 || rate == 12000 || rate == 16000 || rate == 24000 || rate == 48000;
    a.insert(a.end(), {"-c:a", "libopus", "-b:a", "64k"});
    if (!ok_rate) a.insert(a.end(), {"-ar", "48000"});
    a.insert(a.end(), {"-f", "ogg"});
  } else if (fmt == "aac") a.insert(a.end(), {"-c:a", "aac", "-b:a", "96k", "-f", "adts"});
  else if (fmt == "flac") a.insert(a.end(), {"-c:a", "flac", "-f", "flac"});
  else {
    *err = "no encoder for " + fmt;
    return false;
  }
  a.insert(a.end(), {"-flush_packets", "1", "pipe:1"});
#if defined(_WIN32)
  win::Child child;
  if (!win::spawn(a, &child, err)) return false;
  p->pid = child.process.release();
  p->in = child.input.release();
  p->out = child.output.release();
#else
  int in_pipe[2], out_pipe[2];
  if (pipe_cloexec(in_pipe) != 0) {
    *err = "pipe failed";
    return false;
  }
  if (pipe_cloexec(out_pipe) != 0) {
    close(in_pipe[0]);
    close(in_pipe[1]);
    *err = "pipe failed";
    return false;
  }
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_adddup2(&fa, in_pipe[0], 0);
  posix_spawn_file_actions_adddup2(&fa, out_pipe[1], 1);
  posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
  std::vector<char*> argv;
  for (auto& s : a) argv.push_back(s.data());
  argv.push_back(nullptr);
  pid_t pid;
  const int rc = spawn_with_pipes(&pid, ffmpeg.c_str(), &fa, argv.data(), environ);
  posix_spawn_file_actions_destroy(&fa);
  close(in_pipe[0]);
  close(out_pipe[1]);
  if (rc != 0) {
    close(in_pipe[1]);
    close(out_pipe[0]);
    *err = "audio encoder (ffmpeg) is not available";
    return false;
  }
  fcntl(in_pipe[1], F_SETFL, fcntl(in_pipe[1], F_GETFL) | O_NONBLOCK);
  fcntl(out_pipe[0], F_SETFL, fcntl(out_pipe[0], F_GETFL) | O_NONBLOCK);
  p->pid = pid;
  p->in = in_pipe[1];
  p->out = out_pipe[0];
#endif
  return true;
}
// Kills (when asked) and reaps a child without blocking the caller's thread.
#if defined(_WIN32)
inline void reap_child(HANDLE pid, bool kill_first) {
  if (!pid) return;
  if (kill_first) TerminateProcess(pid, 1);
  CloseHandle(pid);
}
#else
inline void reap_child(pid_t pid, bool kill_first) {
  if (pid <= 0) return;
  if (kill_first) kill(pid, SIGKILL);
  int st = 0;
  if (waitpid(pid, &st, WNOHANG) == pid) return;
  std::thread([pid] {
    int s = 0;
    waitpid(pid, &s, 0);
  }).detach();
}
#endif

inline std::string fmt_ts(double s, char sep) {
  if (s < 0) s = 0;
  const long ms = long(std::llround(s * 1000));
  char b[32];
  std::snprintf(b, sizeof(b), "%02ld:%02ld:%02ld%c%03ld", ms / 3600000, (ms / 60000) % 60, (ms / 1000) % 60, sep, ms % 1000);
  return b;
}

}  // namespace vc
