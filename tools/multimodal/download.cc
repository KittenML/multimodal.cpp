#include "download.h"

#include "catalog.h"
#include "gguf_release.h"
#include "stop_thread.h"
#include "../../models/vieneu/cpu/sha256.h"
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
#include "end_wait.h"
#endif
#include <nlohmann/json.hpp>
#include <vc/file_range.h>
#include <vc/gguf_files.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <system_error>
#include <thread>
#include <utility>

#ifdef _WIN32
#include <vc/windows_process.h>
#else
#include <vc/posix_process.h>
#include <csignal>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
extern char** environ;
#endif

namespace mm {

std::string format_size(std::uintmax_t bytes) {
  std::ostringstream out;
  if (bytes >= 1'000'000'000) out << std::fixed << std::setprecision(1) << bytes / 1e9 << " GB";
  else if (bytes >= 1'000'000) out << std::fixed << std::setprecision(1) << bytes / 1e6 << " MB";
  else if (bytes >= 1'000) out << std::fixed << std::setprecision(1) << bytes / 1e3 << " kB";
  else out << bytes << " B";
  return out.str();
}

std::size_t terminal_columns() {
#ifdef _WIN32
  CONSOLE_SCREEN_BUFFER_INFO info{};
  if (!GetConsoleScreenBufferInfo(GetStdHandle(STD_ERROR_HANDLE), &info)) return 0;
  return info.srWindow.Right - info.srWindow.Left + 1;
#else
  winsize size{};
  return ioctl(STDERR_FILENO, TIOCGWINSZ, &size) == 0 ? size.ws_col : 0;
#endif
}

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr auto cache_hint = "check MULTIMODAL_HOME, available disk space and file permissions";
constexpr auto download_hint = "check your network and HF_ENDPOINT, then retry multimodal pull";

std::string env(const char* name) {
  const char* value = std::getenv(name);
  return value ? value : "";
}

std::string hf_token() {
  auto token = env("HF_TOKEN");
  if (!token.empty()) return token;
  fs::path path = env("HF_TOKEN_PATH");
  if (path.empty()) {
    fs::path home = env("HF_HOME");
    if (home.empty()) {
      fs::path cache = env("XDG_CACHE_HOME");
      if (cache.empty()) {
#ifdef _WIN32
        const fs::path user = env("USERPROFILE");
#else
        const fs::path user = env("HOME");
#endif
        if (user.empty()) return {};
        cache = user / ".cache";
      }
      home = cache / "huggingface";
    }
    path = home / "token";
  }
  std::ifstream input(path);
  std::getline(input, token);
  const auto first = token.find_first_not_of(" \t\r");
  if (first == std::string::npos) return {};
  return token.substr(first, token.find_last_not_of(" \t\r") - first + 1);
}

bool interrupted(const DownloadOptions& options) {
  return options.interrupted && options.interrupted();
}

void check_interrupt(const DownloadOptions& options) {
  if (interrupted(options)) {
    throw DownloadError("download interrupted", "rerun multimodal pull to resume any partial files", true);
  }
}

const json& release() {
  static const auto pinned = json::parse(mm_gguf_release);
  return pinned;
}

const std::string& pinned_hash(const std::string& file) {
  const auto& hashes = release().at("sha256");
  const fs::path path(file);
  const auto entry = hashes.find(file);
  if (path.empty() || path.has_root_path() || file.find('\\') != std::string::npos ||
      file.find(':') != std::string::npos || entry == hashes.end() ||
      std::any_of(path.begin(), path.end(), [](const auto& part) { return part == ".." || part == "."; })) {
    throw DownloadError("no pinned SHA-256 for '" + file + "'", "use a catalog from the same Multimodal.cpp release");
  }
  return entry->get_ref<const std::string&>();
}

fs::path partial_path(fs::path path) {
  path += ".part";
  return path;
}

std::uint64_t parse_size(std::string_view value) {
  std::uint64_t size = 0;
  const auto result = std::from_chars(value.data(), value.data() + value.size(), size);
  return result.ec == std::errc{} && result.ptr == value.data() + value.size() ? size : 0;
}

// A large file is fetched over several connections (see plan_pieces). The .part file holds the first piece; each other
// one is <file>.part.<its first byte>.
using Pieces = std::map<std::uint64_t, fs::path>;  // those others, by first byte

Pieces pieces_of(const fs::path& part) {
  Pieces pieces;
  const auto prefix = part.filename().string() + '.';
  std::error_code error;
  for (fs::directory_iterator entry(part.parent_path(), error), end; !error && entry != end; entry.increment(error)) {
    const auto name = entry->path().filename().string();
    if (!name.starts_with(prefix)) continue;
    const auto first = parse_size(std::string_view(name).substr(prefix.size()));
    if (first) pieces.emplace(first, entry->path());
  }
  return pieces;
}

// The bytes of an unfinished download: the .part file and the pieces beside it.
std::uintmax_t partial_bytes(const fs::path& part) {
  std::uintmax_t sum = 0;
  std::error_code gone;
  if (const auto size = fs::file_size(part, gone); !gone) sum += size;
  for (const auto& [_, piece] : pieces_of(part))
    if (const auto size = fs::file_size(piece, gone); !gone) sum += size;
  return sum;
}

void remove_pieces(const fs::path& part) {
  for (const auto& [_, piece] : pieces_of(part)) fs::remove(piece);
}

bool regular_file(const fs::path& path) {
  const auto status = fs::symlink_status(path);
  if (fs::is_regular_file(status)) return true;
  if (fs::exists(status)) throw DownloadError("expected a regular file at '" + path.string() + "'", cache_hint);
  return false;
}

std::string sha256(const fs::path& path, const DownloadOptions& options) {
  vc::FileRange input(path);
  vcvn::Sha256 digest;
  std::vector<char> block(1 << 20);
  std::uint64_t done = 0;
  while (const auto got = input.read(done, block.data(), block.size())) {
    check_interrupt(options);
    digest.update(block.data(), got);
    done += got;
  }
  if (!input || done != input.size()) throw DownloadError("could not read '" + path.string() + "'", cache_hint);
  return digest.hex();
}

// The next try at a lock comes after 0.1 s. After a second of that, says why nothing happens.
void wait_for_lock(const DownloadOptions& options, int& tries) {
  if (interrupted(options)) throw DownloadError("interrupted while waiting for another download", "run the command again", true);
  if (++tries == 10 && options.progress) std::cerr << "waiting  for another download to finish" << std::endl;
  std::this_thread::sleep_for(100ms);
}

class CacheLock {
 public:
  explicit CacheLock(const fs::path& path, const DownloadOptions& options = {}, bool shared = false) {
    fs::create_directories(path.parent_path());
    int tries = 0;
#ifdef _WIN32
    lock_.reset(CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (!lock_) throw std::system_error(GetLastError(), std::system_category(), "open model cache lock");
    OVERLAPPED range{};
    while (!LockFileEx(lock_.get(), (shared ? 0 : LOCKFILE_EXCLUSIVE_LOCK) | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &range)) {
      const auto error = GetLastError();
      if (error != ERROR_LOCK_VIOLATION) throw std::system_error(error, std::system_category(), "lock model cache");
      wait_for_lock(options, tries);
    }
#else
    const int fd = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd == -1) throw std::system_error(errno, std::generic_category(), "open model cache lock");
    try {
      while (flock(fd, (shared ? LOCK_SH : LOCK_EX) | LOCK_NB) == -1) {
        if (errno != EWOULDBLOCK && errno != EINTR) {
          throw std::system_error(errno, std::generic_category(), "lock model cache");
        }
        wait_for_lock(options, tries);
      }
    } catch (...) {
      close(fd);
      throw;
    }
    lock_ = fd;
#endif
  }
  CacheLock(const CacheLock&) = delete;
  CacheLock& operator=(const CacheLock&) = delete;
#ifndef _WIN32
  ~CacheLock() { close(lock_); }
#endif

 private:
#ifdef _WIN32
  vc::win::Handle lock_;
#else
  int lock_ = -1;
#endif
};

fs::path marker_path(const fs::path& dir, const std::string& key) {
  if (key.empty() || key.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._") !=
                         std::string::npos) {
    throw DownloadError("invalid model cache key", "use the model name and precision from multimodal list");
  }
  return dir / ".refs" / (key + ".json");
}

fs::path model_lock_path(fs::path marker) { return marker.replace_extension(".lock"); }

// Held only while references are read or changed. The cache lock is held until a pull has its last file.
fs::path refs_lock_path(const fs::path& dir) { return dir / ".refs" / ".lock"; }

bool cache_file_matches(const fs::path& path, const std::string& data) {
  if (!regular_file(path) || fs::file_size(path) != data.size()) return false;
  std::ifstream file(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(file), {}) == data;
}

void write_cache_file(const fs::path& path, const std::string& data) {
  if (cache_file_matches(path, data)) return;
  fs::create_directories(path.parent_path());
  const auto pending = partial_path(path);
  regular_file(pending);
  std::ofstream output(pending, std::ios::binary | std::ios::trunc);
  output << data;
  output.close();
  if (!output) throw DownloadError("could not save '" + path.string() + "'", cache_hint);
  fs::rename(pending, path);
}

std::string verification_stamp(const fs::path& path, const std::string& hash) {
  // shortcut: an edit that preserves size and mtime needs a full recheck, which `multimodal pull` performs.
  return hash + ' ' + std::to_string(fs::file_size(path)) + ' ' +
         std::to_string(static_cast<long long>(
             std::chrono::duration_cast<std::chrono::nanoseconds>(fs::last_write_time(path).time_since_epoch()).count())) + '\n';
}

fs::path claim_path(fs::path marker) { return marker.replace_extension(".pull.json"); }

// What a pull that stopped was for. `rm` of another model keeps those files. Not ".json", so no earlier release reads it.
fs::path unfinished_path(fs::path marker) { return marker.replace_extension(".unfinished"); }

std::string packed_in(const std::string& file);  // the GGUF that a file comes out of, or ""

// The bytes of these files and their packs that are in the cache folder, whole or in part.
std::map<std::string, std::uintmax_t> on_disk(const fs::path& files_dir, const std::vector<std::string>& files) {
  std::map<std::string, std::uintmax_t> here;  // by file name, the whole file and its part
  for (const auto& file : files) {
    for (const auto& name : {file, packed_in(file)}) {
      if (name.empty()) continue;
      std::uintmax_t bytes = partial_bytes(partial_path(files_dir / name));
      std::error_code gone;
      if (const auto size = fs::file_size(files_dir / name, gone); !gone) bytes += size;
      if (bytes) here[name] = bytes;
    }
  }
  return here;
}

// Names the files of a running pull beside the references of finished ones, so `rm` of another model keeps the shared
// files without waiting for the pull. A claim that a killed process left behind goes with the next pull or rm.
class Claim {
 public:
  Claim(const fs::path& dir, const fs::path& marker, const std::string& files, const DownloadOptions& options) : dir_(dir) {
    if (marker.empty() || cache_file_matches(marker, files)) return;
    CacheLock lock(refs_lock_path(dir_), options);
    path_ = claim_path(marker);
    // The model's lock is held, so a claim that is already there was left by a killed pull. It stays as the record of
    // what that pull left: this one writes none when it stops before it adds anything.
    if (fs::exists(path_)) fs::rename(path_, unfinished_path(marker));
    write_cache_file(path_, files);
  }
  ~Claim() {
    if (path_.empty()) return;
    try {
      CacheLock lock(refs_lock_path(dir_));
      fs::remove(path_);
    } catch (const std::exception&) {
    }
  }
  Claim(const Claim&) = delete;
  Claim& operator=(const Claim&) = delete;

 private:
  fs::path dir_, path_;
};

// Records a pull that stops after it added something, so that this is shown and deleted under the model asked for.
class Unfinished {
 public:
  Unfinished(const fs::path& dir, const fs::path& marker, const std::vector<std::string>& files, const std::string& names)
      : dir_(dir), path_(marker.empty() ? fs::path() : unfinished_path(marker)), files_(files), names_(names),
        before_(bytes()), unwinding_(std::uncaught_exceptions()) {}
  ~Unfinished() {
    if (path_.empty() || std::uncaught_exceptions() <= unwinding_) return;
    try {
      if (bytes() <= before_) return;
      CacheLock lock(refs_lock_path(dir_));
      write_cache_file(path_, names_);
    } catch (const std::exception&) {
    }
  }
  Unfinished(const Unfinished&) = delete;
  Unfinished& operator=(const Unfinished&) = delete;

 private:
  std::uintmax_t bytes() const {
    std::uintmax_t sum = 0;
    for (const auto& [_, size] : on_disk(dir_, files_)) sum += size;
    return sum;
  }
  fs::path dir_, path_;
  std::vector<std::string> files_;
  std::string names_;
  std::uintmax_t before_;
  int unwinding_;
};

std::string bar(int size, double fraction) {
  const int done = int(size * fraction);
  return "  [" + std::string(done, '#') + std::string(size - done, '-') + ']';
}

class Progress {
 public:
  Progress(const DownloadOptions& options, const std::string& file, bool many)
      : enabled_(options.progress), on_bytes_(options.on_bytes), on_retry_(options.on_retry), label_(options.label) {
    if (label_.empty() || many) {
      if (!label_.empty()) label_ += "  ";
      label_ += fs::path(file).filename().string();
    }
  }

  // For a piece of a file fetched beside others: draws nothing, and its retries are told on the whole file's line.
  explicit Progress(Progress* whole) : replaceable(true), enabled_(false), whole_(whole) {}

  ~Progress() {
    if (width_) std::cerr << '\n';
  }

  // Without this an offline pull prints nothing for the whole retry window.
  void retrying(const std::string& reason, int retry, int limit, int seconds) {
    if (whole_) return whole_->retrying(reason, retry, limit, seconds);
    if (on_retry_) on_retry_();
    std::lock_guard lock(mutex_);
    if (!enabled_) return;
    const auto now = Clock::now();
    if (retry == told_ && now < again_) return;  // the other connections lost the same network
    told_ = retry;
    again_ = now + std::chrono::seconds(seconds);
    if (width_) std::cerr << '\n';
    width_ = 0;
    std::cerr << "retrying " << label_ << "  " << reason << ", attempt " << retry + 2 << '/' << limit + 1 << " in "
              << seconds << " s" << std::endl;
  }

  void connected(std::uint64_t bytes) {
    start_ = window_ = Clock::now();
    window_bytes_ = bytes;
  }

  // Connections to the same host differ several times in speed. True when another one is worth a try and half a minute
  // or more is left at this speed: twice to have something to compare with, then whenever an earlier one was twice as
  // fast. Tries that do not help get rarer, up to one in five minutes.
  bool slow(std::uint64_t bytes, std::uint64_t total) {
    const std::chrono::duration<double> elapsed = Clock::now() - window_;
    if (!replaceable || bytes >= total || elapsed < patience_) return false;
    const double speed = (bytes - window_bytes_) / elapsed.count();
    const bool replace = total - bytes > 30 * speed && (replaced_ < 2 || speed < best_ / 2);
    if (!replace) patience_ = 10s;
    else if (++replaced_ > 2) patience_ = std::min<std::chrono::seconds>(2 * patience_, 300s);
    best_ = std::max(best_, speed);
    window_ = Clock::now();
    window_bytes_ = bytes;
    return replace;
  }

  bool replaceable = false;  // the file can go on over another connection

  void update(std::uint64_t bytes, std::uint64_t total, std::uint64_t offset, bool force = false) {
    if (on_bytes_) on_bytes_(bytes);
    if (!enabled_) return;
    std::lock_guard lock(mutex_);
    const auto now = Clock::now();
    if (!force && now - last_ < 250ms) return;
    last_ = now;
    const auto elapsed = std::max(0.1, std::chrono::duration<double>(now - start_).count());
    const auto speed = bytes > offset ? (bytes - offset) / elapsed : 0;
    const auto columns = terminal_columns();
    // The last column stays empty: some consoles go to the next line as soon as it is written.
    const auto room = columns ? columns - 1 : std::string::npos;
    const double fraction = total ? std::min(1.0, double(bytes) / total) : 0;
    std::string size, graph, percent, rate, left;
    if (total) {
      size = "  " + format_size(total);
      graph = bar(20, fraction);
      const auto done = std::to_string(int(100 * fraction));
      percent = "  " + std::string(3 - done.size(), ' ') + done + '%';
    } else {
      percent = "  " + format_size(bytes);
    }
    rate = "  " + format_size(static_cast<std::uint64_t>(speed)) + "/s";
    if (speed > 0 && total > bytes) {
      const auto seconds = static_cast<std::uint64_t>((total - bytes) / speed);
      const auto rest = std::to_string(seconds % 60);
      left = "  " + std::to_string(seconds / 60) + ':' + std::string(2 - rest.size(), '0') + rest + " left";
    }
    // In a narrow window the bar shrinks, then parts go until a third of the line is left for the name, which is cut.
    const std::string head = "pulling  ";
    const auto least = columns ? std::min(label_.size(), std::max<std::size_t>(12, room / 3)) : label_.size();
    const auto others = [&] {
      return head.size() + size.size() + graph.size() + percent.size() + rate.size() + left.size();
    };
    if (total && others() + least > room) graph = bar(10, fraction);
    for (auto* part : {&graph, &size, &rate, &left})
      if (others() + least > room) part->clear();
    auto name = label_;
    if (const auto space = room > others() ? room - others() : 0; name.size() > space && space > 3) {
      const auto end = space < 24 ? 0 : (space - 3) / 2;  // a short name keeps its start alone
      name = name.substr(0, space - 3 - end) + "..." + name.substr(name.size() - end);
    }
    auto line = head + name + size + graph + percent + rate + left;
    if (line.size() > room) line.resize(room);
    // Spaces cover the last line, up to the edge only: the window may have become narrower since.
    const auto cover = std::max(line.size(), std::min(width_, room));
    std::cerr << '\r' << line << std::string(cover - line.size(), ' ') << std::flush;
    width_ = line.size();
  }

 private:
  bool enabled_;
  std::function<void(std::uint64_t)> on_bytes_;
  std::function<void()> on_retry_;
  std::string label_;
  Clock::time_point start_ = Clock::now(), last_{}, window_ = start_;
  std::uint64_t window_bytes_ = 0;
  std::chrono::seconds patience_ = 10s;
  double best_ = 0;
  int replaced_ = 0;
  std::size_t width_ = 0;
  Progress* whole_ = nullptr;
  std::mutex mutex_;  // of the line on the terminal
  int told_ = -1;
  Clock::time_point again_{};
};

std::uint64_t downloaded_size(const fs::path& path) {
  std::error_code error;
  const auto size = fs::file_size(path, error);
  return error ? 0 : size;
}

struct Url {
  std::string origin;
  std::string path;
  bool https;
};

Url parse_url(const std::string& value) {
  const bool https = value.starts_with("https://");
  if (!https && !value.starts_with("http://")) {
    throw DownloadError("invalid model download URL", "set HF_ENDPOINT to an HTTPS base URL or a local HTTP mirror");
  }
  const auto authority_start = https ? 8 : 7;
  const auto path_start = value.find_first_of("/?#", authority_start);
  const auto authority = value.substr(authority_start, path_start == std::string::npos ? path_start :
                                                                                path_start - authority_start);
  const auto colon = authority.find(':');
  const auto host = authority.substr(0, colon);
  const bool loopback = host == "localhost" || host == "127.0.0.1" ||
                        authority == "[::1]" || authority.starts_with("[::1]:");
  if ((!https && !loopback) || authority.empty() || authority.find_first_of("@%") != std::string::npos ||
      std::any_of(value.begin(), value.end(), [](unsigned char c) { return c <= 32 || c >= 127 || c == '\\'; })) {
    throw DownloadError("invalid model download URL", "set HF_ENDPOINT to an HTTPS base URL or a local HTTP mirror");
  }
  auto path = path_start == std::string::npos ? std::string("/") : value.substr(path_start);
  if (const auto fragment = path.find('#'); fragment != std::string::npos) path.resize(fragment);
  if (path.empty() || path.front() != '/') path.insert(path.begin(), '/');
  return {value.substr(0, path_start), std::move(path), https};
}

struct AssetSource {
  std::string repository, revision, path;
};

AssetSource asset_source(const std::string& file) {
  const auto& pinned = release();
  AssetSource result{pinned.at("repository").get<std::string>(), pinned.at("revision").get<std::string>(), file};
  auto& [repository, revision, source_path] = result;
  // A file published after the pinned revision names its own commit. The cache folder stays the release's.
  if (const auto files = pinned.find("file_revisions"); files != pinned.end()) {
    if (const auto entry = files->find(file); entry != files->end()) revision = entry->get<std::string>();
  }
  // A publisher can keep the original artifact in its own repository at an immutable revision.
  if (const auto sources = pinned.find("file_sources"); sources != pinned.end()) {
    const auto invalid = [&] {
      return DownloadError("invalid pinned source for '" + file + "'", "use a catalog from the same Multimodal.cpp release");
    };
    if (!sources->is_object()) throw invalid();
    if (const auto source = sources->find(file); source != sources->end()) {
      if (!source->is_object() || !source->contains("repository") || !source->at("repository").is_string() ||
          !source->contains("revision") || !source->at("revision").is_string() ||
          !source->contains("path") || !source->at("path").is_string())
        throw invalid();
      repository = source->at("repository").get<std::string>();
      revision = source->at("revision").get<std::string>();
      source_path = source->at("path").get<std::string>();
      const auto safe_repo_part = [](std::string_view part) {
        return !part.empty() && part != "." && part != ".." &&
               part.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") == part.npos;
      };
      const auto slash = repository.find('/');
      if (slash == repository.npos || !safe_repo_part(std::string_view(repository).substr(0, slash)) ||
          !safe_repo_part(std::string_view(repository).substr(slash + 1)) ||
          revision.size() != 40 || revision.find_first_not_of("0123456789abcdef") != revision.npos ||
          source_path.empty() || source_path.front() == '/' || source_path.back() == '/' ||
          source_path.find("//") != source_path.npos || source_path.find_first_of("\\:") != source_path.npos ||
          std::ranges::any_of(source_path, [](unsigned char c) { return c < 32 || c == 127; }))
        throw invalid();
      const auto path = fs::path(source_path);
      if (std::any_of(path.begin(), path.end(), [](const auto& part) { return part == "." || part == ".."; }))
        throw invalid();
    }
  }
  return result;
}

std::string asset_url(const AssetSource& source) {
  auto endpoint = env("HF_ENDPOINT");
  if (endpoint.empty()) endpoint = "https://huggingface.co";
  parse_url(endpoint);
  if (endpoint.find_first_of("?#") != std::string::npos) {
    throw DownloadError("invalid Hugging Face endpoint", "set HF_ENDPOINT to a base URL without a query or fragment");
  }
  while (endpoint.back() == '/') endpoint.pop_back();
  std::string encoded;
  for (const unsigned char c : source.path) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
        c == '-' || c == '.' || c == '_' || c == '~' || c == '/') {
      encoded.push_back(static_cast<char>(c));
    } else {
      constexpr char hex[] = "0123456789ABCDEF";
      encoded += {'%', hex[c >> 4], hex[c & 15]};
    }
  }
  return endpoint + '/' + source.repository + "/resolve/" + source.revision + '/' + encoded;
}

struct Transfer {
  int status = 0;
  std::string error;
  bool complete = false;
  bool gated = false;
  bool try_curl = false;
  bool retry = false;  // the transfer broke after it started (dropped, stalled or cut short): worth resuming
  bool slow = false;  // ended here to go on over another connection
  bool whole = false;  // a piece was asked for and the server does not send pieces
};

// What one partial file holds of the remote file: from byte `first` up to `end`; 0: to the end of the file.
struct Piece {
  std::uint64_t first = 0, end = 0;
};

// Whether a Content-Range is exactly the bytes asked for, from `first` to the piece's end.
bool piece_answered(const std::string& range, std::uint64_t first, const Piece& piece) {
  return range.starts_with("bytes " + std::to_string(first) + '-' + std::to_string(piece.end - 1) + '/');
}

constexpr std::size_t max_error_detail = 8192;
constexpr int stall_seconds = 20;
// Mobile and other unreliable networks drop long downloads and new connections, sometimes for minutes. A transfer that
// breaks part-way, or a connection that cannot be opened, is retried this many times, resuming from the partial file:
// the waits double from 1 s and are capped at 30 s (1, 2, 4, 8, 16, then 30 s five times: about 3 minutes in all).
// Same rule on every platform.
constexpr int network_retries = 10;
constexpr int max_retry_wait_seconds = 30;

[[noreturn]] void cache_write_error(const fs::path& partial, int error = 0) {
  const auto dir = partial.parent_path();
  std::error_code ec;
  if (error == ENOSPC || fs::space(dir, ec).available == 0) {
    throw DownloadError("not enough disk space in " + dir.string(),
                        "free space, then rerun multimodal pull to resume");
  }
  throw DownloadError("could not write the partial download '" + partial.string() + "'",
                      "check model cache permissions and available disk space, then retry multimodal pull");
}

bool gate_message(std::string_view detail) {
  std::string lower(detail);
  std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
  return lower.find("gatedrepo") != std::string::npos ||
         lower.find("gated repo") != std::string::npos ||
         lower.find("gated model") != std::string::npos ||
         lower.find("is gated") != std::string::npos ||
         lower.find("you are not in the authorized list") != std::string::npos;
}

#if defined(CPPHTTPLIB_OPENSSL_SUPPORT)
Url redirect_url(const Url& current, const std::string& location) {
  if (location.starts_with("//")) return parse_url((current.https ? "https:" : "http:") + location);
  if (location.starts_with('/')) return parse_url(current.origin + location);
  if (location.find("://") != std::string::npos) return parse_url(location);
  auto path = current.path.substr(0, current.path.find('?'));
  if (!location.starts_with('?')) path.resize(path.rfind('/') + 1);
  return parse_url(current.origin + path + location);
}

Transfer fetch_http(const std::string& address, const fs::path& partial, const std::string& token, const Piece& piece,
                    std::uint64_t offset, Progress& progress, const DownloadOptions& options) {
  auto url = parse_url(address);
  const auto initial_origin = url.origin;
  for (int redirects = 0; redirects <= 10; ++redirects) {
    check_interrupt(options);
    httplib::Client client(url.origin);
    client.set_connection_timeout(15);
    client.set_read_timeout(stall_seconds);
    client.set_write_timeout(stall_seconds);
    client.set_url_encode(false);
    httplib::Headers headers;
    const auto first = piece.first + offset;  // the next byte of the remote file
    if (first || piece.end) {
      const auto last = piece.end ? std::to_string(piece.end - 1) : std::string();
      headers.emplace("Range", "bytes=" + std::to_string(first) + '-' + last);
    }
    if (!token.empty() && url.origin == initial_origin) headers.emplace("Authorization", "Bearer " + token);
    auto cert = env("CURL_CA_BUNDLE");
    if (cert.empty()) cert = env("SSL_CERT_FILE");
    const auto cert_dir = env("SSL_CERT_DIR");
    if (!cert.empty() || !cert_dir.empty()) client.set_ca_cert_path(cert, cert_dir);
    std::ofstream output;
    std::string failure, error_body;
    int write_error = 0;
    int status = 0;
    bool gated = false;
    std::uint64_t actual_offset = 0, written = 0, total = piece.end ? piece.end - piece.first : 0;
    Transfer replaced;
    // A stalled read blocks for stall_seconds; closing the connection ends it as soon as the pull is interrupted.
    StopThread watch;
    if (options.interrupted) {
      watch = StopThread([&](StopToken done) {
        while (!done.sleep_for(100ms))
          if (interrupted(options)) end_wait(client);
      });
    }
    auto result = client.Get(url.path, headers, [&](const httplib::Response& response) {
      status = response.status;
      if (status == 403) {
        gated = gate_message(response.get_header_value("X-Error-Code")) ||
                gate_message(response.get_header_value("X-Error-Message"));
        if (gated) return false;
      }
      if (response.status != 200 && response.status != 206) return response.status < 400 || response.status == 403;
      const auto range = response.get_header_value("Content-Range");
      if (piece.end && (response.status != 206 || !piece_answered(range, first, piece))) {
        replaced.whole = true;  // nothing is written
        return false;
      }
      if (response.status == 206) {
        if (!range.starts_with("bytes " + std::to_string(first) + '-')) {
          failure = "server returned an unexpected byte range";
          return false;
        }
        actual_offset = offset;
        const auto slash = range.find('/');
        if (slash != std::string::npos && !piece.end) total = parse_size(std::string_view(range).substr(slash + 1));
      }
      if (!total) {
        const auto length = parse_size(response.get_header_value("Content-Length"));
        if (length) total = actual_offset + length;
      }
      written = actual_offset;
      if (offset && !actual_offset) progress.replaceable = false;  // this server starts every file again
      progress.connected(written);
      output.open(partial, std::ios::binary | (actual_offset ? std::ios::app : std::ios::trunc));
      if (!output) {
        write_error = errno ? errno : EIO;
        return false;
      }
      progress.update(written, total, actual_offset);
      return true;
    }, [&](const char* bytes, std::size_t size) {
      if (interrupted(options)) return false;
      if (!output.is_open()) {
        if (status == 403) {
          error_body.append(bytes, std::min(size, max_error_detail - error_body.size()));
          return error_body.size() < max_error_detail;
        }
        return true;
      }
      output.write(bytes, static_cast<std::streamsize>(size));
      if (!output) {
        write_error = errno ? errno : EIO;
        return false;
      }
      written += size;
      progress.update(written, total, actual_offset);
      return !(replaced.slow = progress.slow(written, total));
    });
    if (output.is_open()) {
      output.close();
      if (!output && !write_error) write_error = errno ? errno : EIO;
    }
    check_interrupt(options);
    if (write_error) cache_write_error(partial, write_error);
    if (!failure.empty()) return {0, std::move(failure), false};
    if (replaced.slow || replaced.whole) return replaced;
    if (status == 403) return {status, {}, false, gated || gate_message(error_body)};
    if (status >= 400) return {status, {}, false};
    if (!result) {
      const auto error = result.error();
      const bool tls = error == httplib::Error::SSLLoadingCerts || error == httplib::Error::SSLServerVerification;
      if (error == httplib::Error::Read) {
        Transfer broken{0, "network read failed (connection closed or stalled)", false};
        broken.retry = true;
        return broken;
      }
      Transfer failed{0, "network error: " + httplib::to_string(error), false, false, tls};
      // Phone networks also drop new connections between files: retry those like a broken transfer.
      failed.retry = error == httplib::Error::Connection || error == httplib::Error::ConnectionTimeout;
      return failed;
    }
    if (status >= 300 && status < 400 && result->has_header("Location")) {
      auto next = redirect_url(url, result->get_header_value("Location"));
      if (url.https && !next.https) return {0, "server redirected HTTPS to an insecure URL", false};
      url = std::move(next);
      continue;
    }
    if (result->status == 200 || result->status == 206) {
      if (total && written != total) {
        Transfer early{0, "server ended the download early", false};
        early.retry = true;
        return early;
      }
      progress.update(written, total ? total : written, actual_offset, true);
      return {result->status, {}, true};
    }
    return {result->status, {}, false};
  }
  return {0, "too many redirects", false};
}
#endif

struct CurlHeaders {
  std::string line;
  int status = 0;
  std::uint64_t total = 0;
  std::uint64_t expected = 0;  // the length of a piece, which the headers do not say
  std::string range;
  bool gated = false;
  bool capture_body = false;
  bool reading_body = false;
  std::string body;

  void read(std::string_view text) {
    for (auto c : text) {
      if (reading_body) {
        if (body.size() < max_error_detail) body.push_back(c);
        continue;
      }
      if (c != '\n') {
        if (line.size() < 8192) line.push_back(c);
        continue;
      }
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.starts_with("HTTP/")) {
        const auto space = line.find(' ');
        if (space != std::string::npos) {
          status = static_cast<int>(parse_size(std::string_view(line).substr(space + 1, 3)));
          total = 0;
          range.clear();
          gated = false;
        }
      } else if (line.size() == 3) {
        const auto code = parse_size(line);
        if (code >= 100 && code <= 599) status = static_cast<int>(code);
      } else if (const auto colon = line.find(':'); colon != std::string::npos) {
        auto key = line.substr(0, colon);
        std::transform(key.begin(), key.end(), key.begin(), [](unsigned char b) { return std::tolower(b); });
        const auto pos = line.find_first_not_of(" \t", colon + 1);
        const auto value = pos == std::string::npos ? std::string() : line.substr(pos);
        if (key == "content-length" && status == 200) total = parse_size(value);
        if (status == 403 && (key == "x-error-code" || key == "x-error-message")) gated |= gate_message(value);
        if (key == "content-range" && status == 206) {
          range = value;
          const auto slash = value.find('/');
          if (slash != std::string::npos) total = parse_size(std::string_view(value).substr(slash + 1));
        }
      }
      if (line.empty() && status == 403 && capture_body) reading_body = true;
      line.clear();
    }
  }
};

#ifndef _WIN32
struct Pipe {
  Pipe() {
    if (vc::pipe_cloexec(fd) == -1) throw std::system_error(errno, std::generic_category(), "create curl pipe");
  }
  ~Pipe() {
    close(fd[0]);
    close(fd[1]);
  }
  void close_write() {
    close(fd[1]);
    fd[1] = -1;
  }
  int fd[2];
};
#endif

constexpr int slow_connection = -2;

int run_curl(std::vector<std::string> args, std::string authorization, CurlHeaders& headers,
             const fs::path& partial, std::uint64_t offset, Progress& progress, const DownloadOptions& options) {
  char buffer[4096];
  progress.connected(offset);
  const auto update = [&] {  // false to end a slow connection
    if (headers.capture_body || (headers.status != 200 && headers.status != 206)) return true;
    const auto bytes = downloaded_size(partial);
    const auto total = headers.expected ? headers.expected : headers.total;
    progress.update(bytes, total, offset);
    return !progress.slow(bytes, total);
  };
#ifdef _WIN32
  vc::win::Child child;
  std::string error;
  if (!vc::win::spawn(args, &child, &error)) {
    throw DownloadError("could not start curl.exe", "install curl or rebuild multimodal with OpenSSL");
  }
  if (!authorization.empty()) {
    DWORD count = 0;
    const auto status = vc::win::transfer(child.input.get(), authorization.data(),
                                           static_cast<DWORD>(authorization.size()), true, 1000, &count);
    if (status != ERROR_SUCCESS || count != authorization.size()) {
      TerminateProcess(child.process.get(), 1);
      WaitForSingleObject(child.process.get(), INFINITE);
      throw DownloadError("could not pass credentials to curl.exe", "check the installed curl executable");
    }
  }
  child.input.reset();
  for (;;) {
    if (interrupted(options)) {
      TerminateProcess(child.process.get(), 130);
      WaitForSingleObject(child.process.get(), INFINITE);
      check_interrupt(options);
    }
    DWORD size = 0;
    const auto status = vc::win::transfer(child.output.get(), buffer, sizeof buffer, false, 100, &size);
    if (status == ERROR_SUCCESS && size) headers.read(std::string_view(buffer, size));
    if (!update()) {
      TerminateProcess(child.process.get(), 1);
      WaitForSingleObject(child.process.get(), INFINITE);
      return slow_connection;
    }
    if (status == ERROR_BROKEN_PIPE || (status == ERROR_SUCCESS && !size)) break;
    if (status != ERROR_SUCCESS && status != ERROR_TIMEOUT) {
      TerminateProcess(child.process.get(), 1);
      WaitForSingleObject(child.process.get(), INFINITE);
      return -1;
    }
  }
  WaitForSingleObject(child.process.get(), INFINITE);
  DWORD code = 0;
  return GetExitCodeProcess(child.process.get(), &code) ? static_cast<int>(code) : -1;
#else
  Pipe input, output;
  if (!authorization.empty()) {
    // Write before spawning, bounded by one atomic pipe write. Both ends are still open.
    const auto limit = fpathconf(input.fd[1], _PC_PIPE_BUF);
    if (limit <= 0 || authorization.size() > static_cast<std::size_t>(limit) ||
        write(input.fd[1], authorization.data(), authorization.size()) != static_cast<ssize_t>(authorization.size())) {
      throw DownloadError("could not pass credentials to curl", "check HF_TOKEN and retry multimodal pull");
    }
  }
  input.close_write();
  if (fcntl(output.fd[0], F_SETFL, O_NONBLOCK) == -1) {
    throw std::system_error(errno, std::generic_category(), "configure curl output pipe");
  }
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (auto& arg : args) argv.push_back(arg.data());
  argv.push_back(nullptr);
  posix_spawn_file_actions_t actions;
  int error = posix_spawn_file_actions_init(&actions);
  if (error) throw std::system_error(error, std::generic_category(), "initialize curl process");
  if (!error) error = posix_spawn_file_actions_adddup2(&actions, input.fd[0], STDIN_FILENO);
  if (!error) error = posix_spawn_file_actions_adddup2(&actions, output.fd[1], STDOUT_FILENO);
  if (!error) error = posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
  pid_t pid = 0;
  if (!error) error = vc::spawn_with_pipes(&pid, argv[0], &actions, argv.data(), environ, true);
  posix_spawn_file_actions_destroy(&actions);
  if (error) throw DownloadError("could not start curl", "install curl or rebuild multimodal with OpenSSL");
  output.close_write();
  const auto drain = [&] {
    for (ssize_t size = read(output.fd[0], buffer, sizeof buffer); size > 0;
         size = read(output.fd[0], buffer, sizeof buffer)) {
      headers.read(std::string_view(buffer, static_cast<std::size_t>(size)));
    }
  };
  for (int status = 0;;) {
    if (interrupted(options)) {
      kill(pid, SIGKILL);
      while (waitpid(pid, &status, 0) == -1 && errno == EINTR) {}
      check_interrupt(options);
    }
    drain();
    if (!update()) {
      kill(pid, SIGKILL);
      while (waitpid(pid, &status, 0) == -1 && errno == EINTR) {}
      return slow_connection;
    }
    const auto waited = waitpid(pid, &status, WNOHANG);
    if (waited == pid) {
      drain();
      return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }
    if (waited == -1 && errno != EINTR) return -1;
    std::this_thread::sleep_for(100ms);
  }
#endif
}

Transfer fetch_curl(const std::string& address, const fs::path& partial, const std::string& token, const Piece& piece,
                    std::uint64_t offset, Progress& progress, const DownloadOptions& options) {
  const auto url = parse_url(address);
  const auto proto = url.https ? "=https" : "=http,https";
  const auto filename = partial.u8string();
  std::vector<std::string> args{
#ifdef _WIN32
      "curl.exe",
#else
      "curl",
#endif
      "-q", "--globoff", "--silent", "--location", "--max-redirs", "10", "--proto", proto,
      "--proto-redir", proto, "--connect-timeout", "15"};
  // curl drops Authorization when redirects cross origins. The token is supplied over stdin.
  if (!token.empty()) args.insert(args.end(), {"--header", "@-"});
  args.insert(args.end(), {"--url", address});
  auto download_args = args;
  download_args.insert(download_args.end(),
                       {"--fail", "--no-buffer", "--speed-limit", "1", "--speed-time", std::to_string(stall_seconds), "--dump-header", "-",
                        "--write-out", "\n%{http_code}\n", "--output", std::string(filename.begin(), filename.end())});
  const auto first = piece.first + offset;
  if (piece.end) {
    // Our own Range header replaces the one of --continue-at, which only makes curl append to the file.
    download_args.insert(download_args.end(),
                         {"--header", "Range: bytes=" + std::to_string(first) + '-' + std::to_string(piece.end - 1)});
    if (first) download_args.insert(download_args.end(), {"--continue-at", std::to_string(first)});
  } else if (offset) {
    download_args.insert(download_args.end(), {"--continue-at", "-"});
  }
  const auto authorization = token.empty() ? "" : "Authorization: Bearer " + token + '\n';
  CurlHeaders headers;
  if (piece.end) headers.expected = piece.end - piece.first;
  const auto code = run_curl(std::move(download_args), authorization,
                             headers, partial, offset, progress, options);
  check_interrupt(options);
  if (code == slow_connection) {
    Transfer replaced;
    replaced.slow = true;
    return replaced;
  }
  if (piece.end && (code == 33 || (!code && (headers.status != 206 || !piece_answered(headers.range, first, piece))))) {
    Transfer refused;
    refused.whole = true;
    return refused;
  }
  if (headers.status == 403) {
    if (headers.gated) return {403, {}, false, true};
    // Curl's --fail protects the partial file. Inspect a small error body separately.
    args.insert(args.end(), {"--include", "--max-filesize", std::to_string(max_error_detail), "--max-time", "5"});
    CurlHeaders probe;
    probe.capture_body = true;
    run_curl(std::move(args), authorization, probe, partial, offset, progress, options);
    return {403, {}, false, probe.status == 403 && (probe.gated || gate_message(probe.body))};
  }
  if (headers.status >= 400) return {headers.status, {}, false};
  if (code == 33) {  // This server did not accept the resume request.
    progress.replaceable = false;
    return {416, {}, false};
  }
  if (code == 23) cache_write_error(partial);
  const auto broken = [](std::string error) {
    Transfer transfer{0, std::move(error), false};
    transfer.retry = true;
    return transfer;
  };
  if (code == 5) return {0, "could not resolve the network proxy", false};
  if (code == 6) return {0, "could not resolve the download host", false};
  if (code == 7) return broken("could not connect to the download host");
  if (code == 28) return broken("network timeout (connection or download stalled)");
  if (code == 35 || code == 60 || code == 77) return {0, "TLS connection or certificate verification failed", false};
  if (code == 18 || code == 52 || code == 55 || code == 56)
    return broken("network connection ended before the download completed");
  if (code) return {0, "download transfer failed (curl exit " + std::to_string(code) + ')', false};
  if (headers.status != 200 && headers.status != 206) return {headers.status, {}, false};
  if (headers.status == 206 && !headers.range.starts_with("bytes " + std::to_string(first) + '-')) {
    return {0, "server returned an unexpected byte range", false};
  }
  const auto written = downloaded_size(partial);
  const auto total = piece.end ? headers.expected : headers.total;
  if (total && written != total) return broken("server ended the download early");
  progress.update(written, total ? total : written, offset, true);
  return {headers.status, {}, true};
}

[[noreturn]] void gated_model(const DownloadOptions& options, const AssetSource& source) {
  std::string url = options.gated ? options.license_url : std::string{};
  if (url.empty()) url = "https://huggingface.co/" + source.repository;
  throw DownloadError("this model is gated on Hugging Face", "accept the licence at " + url + ", then set HF_TOKEN");
}

[[noreturn]] void unavailable_model(const DownloadOptions& options, const AssetSource& source, int status, bool token) {
  const auto model = options.label.empty() ? std::string("model") : options.label.substr(0, options.label.find(':'));
  const auto& repo = source.repository;
  if (!token) {
    throw DownloadError(model + " files are unavailable (HTTP " + std::to_string(status) +
                        "); set HF_TOKEN if " + repo + " is private.", "");
  }
  if (status == 401) {
    // Hugging Face answers 401 to a token it does not recognise (expired, revoked or mistyped).
    throw DownloadError("Hugging Face rejected HF_TOKEN (HTTP 401)",
                        "check the token at https://huggingface.co/settings/tokens and set HF_TOKEN to it");
  }
  if (status == 403) {
    throw DownloadError("access to " + model + " files was denied (HTTP 403)",
                        "check access to " + repo + " and the permissions of HF_TOKEN");
  }
  throw DownloadError(model + " files are not available (HTTP 404, private or missing repo)",
                      "verify '" + source.path + "' is published in " + repo + ", or set HF_TOKEN with access to the repo");
}

Transfer fetch(const std::string& address, const fs::path& part, const std::string& token, const Piece& piece,
               std::uint64_t& offset, Progress& progress, const DownloadOptions& options) {
  Transfer response;
  response.try_curl = true;
#if defined(CPPHTTPLIB_OPENSSL_SUPPORT)
  // Curl handles system proxy environment variables and their NO_PROXY exceptions.
  if (env("HTTPS_PROXY").empty() && env("https_proxy").empty() && env("ALL_PROXY").empty() &&
      env("all_proxy").empty() && env("HTTP_PROXY").empty() && env("http_proxy").empty()) {
    response = fetch_http(address, part, token, piece, offset, progress, options);
    if (response.try_curl) offset = downloaded_size(part);
  }
#endif
  if (response.try_curl) response = fetch_curl(address, part, token, piece, offset, progress, options);
  return response;
}

void wait_before_retry(int retry, const std::string& reason, Progress& progress, const DownloadOptions& options) {
  const auto seconds = std::min(1 << retry, max_retry_wait_seconds);
  progress.retrying(reason, retry, network_retries, seconds);
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
  while (std::chrono::steady_clock::now() < until) {
    check_interrupt(options);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

// Fetches one partial file until the server has answered: a slow connection is replaced, a broken one is resumed after
// a wait. Every try starts again from the resolve URL, so an expired signed CDN redirect is replaced, and resumes
// with a Range request from what the file holds (`offset`). The last failure is returned.
Transfer fetch_resuming(const std::string& address, const fs::path& part, const std::string& token, const Piece& piece,
                        std::uint64_t& offset, Progress& progress, const DownloadOptions& options) {
  Transfer response;
  bool replacing = false;
  for (int retry = 0;; ++retry) {
    for (;; replacing = true) {
      check_interrupt(options);
      offset = downloaded_size(part);
      if (piece.end && offset == piece.end - piece.first) return {206, {}, true};
      response = fetch(address, part, token, piece, offset, progress, options);
      if (!response.slow) break;
    }
    // The connection that was replaced did work, so a server that refuses another one gets time, and no more of them.
    if (replacing && !response.complete && !response.whole && response.status != 416) {
      progress.replaceable = false;
      response.retry = true;
      if (response.error.empty()) response.error = "HTTP " + std::to_string(response.status);
    }
    if (!response.retry || retry == network_retries) return response;
    wait_before_retry(retry, response.error, progress, options);
  }
}

// One connection to a CDN is often a fraction of the line, so a large file is fetched in pieces, several at a time.
constexpr std::uint64_t connections = 8;
constexpr std::uint64_t min_piece_bytes = 32 << 20;  // a smaller piece is not worth a connection
constexpr std::uint64_t max_piece_bytes = 256 << 20;  // larger files get more pieces, which are appended as they arrive

// The pieces to fetch beside the .part file: those an earlier try left, or new ones for a large file; none: one
// connection does it. The .part file is always the start of the file, so any release resumes it.
Pieces plan_pieces(const fs::path& part, std::uint64_t size) {
  auto pieces = pieces_of(part);
  const auto have = downloaded_size(part);
  if (have >= size || (!pieces.empty() && pieces.rbegin()->first >= size)) {  // also when the size is unknown (0)
    remove_pieces(part);
    return {};
  }
  if (!pieces.empty()) {
    for (const auto& [_, piece] : pieces) regular_file(piece);  // throws for a link
    return pieces;
  }
  const auto set = parse_size(env("MULTIMODAL_DOWNLOAD_PIECE_BYTES"));  // the tests make pieces of a few bytes
  const auto left = size - have;
  const auto count = set ? left / set
                         : std::max(std::min(connections, left / min_piece_bytes), left / max_piece_bytes);
  std::error_code error;
  // Appending a piece to the .part file needs room for it twice.
  if (count < 2 || fs::space(part.parent_path(), error).available < left + left / count) return {};
  for (std::uint64_t i = 1; i < count; ++i) {
    const auto first = have + left / count * i;
    auto piece = part;
    piece += '.' + std::to_string(first);
    pieces.emplace(first, piece);
  }
  return pieces;
}

// Appends a piece to the .part file. It goes only once it is in, and the file is first cut back to where the piece
// starts, so an append that was killed is done again.
void append_piece(const fs::path& part, std::uint64_t first, const fs::path& piece, const DownloadOptions& options) {
  std::vector<char> block(1 << 20);
  fs::resize_file(part, first);
  vc::FileRange input(piece);
  std::ofstream output(part, std::ios::binary | std::ios::app);
  std::uint64_t done = 0;
  while (const auto got = input.read(done, block.data(), block.size())) {
    check_interrupt(options);
    output.write(block.data(), static_cast<std::streamsize>(got));
    done += got;
  }
  output.close();
  if (!output) cache_write_error(part, errno);
  if (!input || done != input.size()) throw DownloadError("could not read '" + piece.string() + "'", cache_hint);
  input = {};  // Windows does not delete an open file
  fs::remove(piece);
}

// Fetches a file of `size` bytes: the .part file holds the first piece and each other piece a file of its own. Every
// one of up to `at_once` connections takes the next piece when it has one; this thread appends them in order and takes
// them out of `pieces`.
Transfer fetch_pieces(const std::string& address, const fs::path& part, const std::string& token, std::uint64_t size,
                      Pieces& pieces, std::uint64_t at_once, Progress& progress, const DownloadOptions& options) {
  std::vector<std::pair<Piece, fs::path>> jobs{{{0, pieces.begin()->first}, part}};
  for (auto it = pieces.begin(); it != pieces.end(); ++it) {
    const auto next = std::next(it);
    const Piece piece{it->first, next == pieces.end() ? size : next->first};
    if (downloaded_size(it->second) > piece.end - piece.first) fs::resize_file(it->second, 0);
    jobs.emplace_back(piece, it->second);
  }
  std::vector<std::atomic<bool>> in(jobs.size());  // the pieces that are complete
  const auto here = [&] {
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
      const auto& [piece, path] = jobs[i];
      sum += in[i] ? piece.end - piece.first : std::min(downloaded_size(path), piece.end - piece.first);
    }
    return sum;
  };
  const auto resumed = here();
  std::atomic<bool> stop = false;  // a piece failed, or the pull was interrupted
  std::atomic<std::size_t> next = 0;
  std::size_t appended = 1;  // the first piece is the .part file itself
  const auto append = [&] {
    for (; appended < jobs.size() && in[0] && in[appended]; ++appended) {
      append_piece(part, jobs[appended].first.first, jobs[appended].second, options);
      pieces.erase(jobs[appended].first.first);
    }
  };
  std::mutex mutex;
  std::condition_variable ended;  // wakes this thread at once: a refused pull holds the cache lock while it waits
  Transfer failure;
  std::exception_ptr thrown;
  std::size_t running = 0;  // workers, under `mutex` once they start
  const auto work = [&](StopToken done) {
    try {
      auto quiet = options;  // the caller's functions are called from the caller's thread only
      quiet.on_bytes = nullptr;
      quiet.interrupted = [&stop, done] { return stop || done.stop_requested(); };
      // Kept from piece to piece, so that another connection is tried twice for each worker, not for each piece.
      Progress silent(&progress);
      for (std::size_t i; !stop && (i = next++) < jobs.size();) {
        const auto& [piece, path] = jobs[i];
        // The .part file is longer than its piece when an append was killed.
        if (downloaded_size(path) < piece.end - piece.first) {
          std::uint64_t offset = 0;
          auto response = fetch_resuming(address, path, token, piece, offset, silent, quiet);
          if (!response.complete) {
            std::lock_guard lock(mutex);
            if (!stop.exchange(true)) failure = std::move(response);
            break;
          }
        }
        in[i] = true;
      }
    } catch (...) {
      std::lock_guard lock(mutex);
      if (!stop.exchange(true)) thrown = std::current_exception();
    }
    std::lock_guard lock(mutex);
    --running;
    ended.notify_one();
  };
  {
    std::vector<StopThread> threads;  // joined when the block ends
    const auto start = [&](std::size_t count) {
      while (threads.size() < count) {
        {
          std::lock_guard lock(mutex);
          ++running;
        }
        threads.emplace_back(work);
      }
    };
    const auto most = std::min<std::size_t>(at_once, jobs.size());
    progress.connected(resumed);
    start(1);  // alone until the server sends bytes, so that what it refuses is asked for once
    const auto all_ended = [&] {
      std::unique_lock lock(mutex);
      return ended.wait_for(lock, 100ms, [&] { return !running; });
    };
    while (!all_ended()) {
      if (interrupted(options)) stop = true;
      const auto bytes = here();
      progress.update(bytes, size, resumed);
      if (stop) continue;
      if (bytes > resumed && threads.size() < most) {
        // Every piece has its file from here on, so that the next pull goes on with the same pieces.
        for (const auto& [_, piece] : pieces) std::ofstream(piece, std::ios::binary | std::ios::app);
        start(most);
      }
      append();
    }
  }
  check_interrupt(options);
  if (thrown) std::rethrow_exception(thrown);
  if (stop) return failure;
  append();
  progress.update(size, size, resumed, true);
  return {206, {}, true};
}

void download_file(const std::string& file, const fs::path& dest, const std::string& hash,
                   const DownloadOptions& options, bool many) {
  const auto part = partial_path(dest);
  fs::create_directories(dest.parent_path());
  regular_file(part);
  const auto token = hf_token();
  if (token.size() > 256 || std::any_of(token.begin(), token.end(), [](unsigned char c) { return c <= 32 || c >= 127; })) {
    throw DownloadError("HF_TOKEN is malformed", "set HF_TOKEN to your Hugging Face access token");
  }
  if (token.find_first_of("\"'") != std::string::npos) {
    throw DownloadError("HF_TOKEN contains quotes", "set HF_TOKEN to the token alone, without the quotes from the .env line");
  }
  const auto source = asset_source(file);
  const auto address = asset_url(source);
  const auto size = release().at("sizes").value(file, std::uint64_t{0});
  Progress progress(options, file, many);
  progress.replaceable = true;
  for (int attempt = 0; attempt < 2; ++attempt) {
    std::uint64_t offset = 0;
    Transfer response;
    auto pieces = plan_pieces(part, size);
    const bool split = !pieces.empty();
    if (split) {
      offset = partial_bytes(part);
      response = fetch_pieces(address, part, token, size, pieces, connections, progress, options);
      // 403, 429 or a server error can be one connection too many, or pass: go on over one, keeping what is here. Its
      // own error is the one that is reported.
      if (!response.complete && (response.status == 403 || response.status == 429 || response.status >= 500))
        response = fetch_pieces(address, part, token, size, pieces, 1, progress, options);
    }
    // A server without ranges is left to one plain request, and so is a file that is shorter than expected (416).
    if (!split || response.whole || response.status == 416) {
      remove_pieces(part);
      response = fetch_resuming(address, part, token, {}, offset, progress, options);
    }
    if (response.status == 416 && offset && attempt == 0) {
      if (sha256(part, options) == hash) break;
      fs::remove(part);
      continue;
    }
    if (response.complete) {
      if (sha256(part, options) == hash) break;
      fs::remove(part);
      // A previously interrupted download may have supplied an invalid prefix.
      if (offset && attempt == 0) continue;
      throw DownloadError("SHA-256 verification failed for '" + file + "'", download_hint);
    }
    if (response.status == 403 && response.gated) gated_model(options, source);
    if (response.status == 401 || response.status == 403 || response.status == 404) {
      unavailable_model(options, source, response.status, !token.empty());
    }
    const auto reason = response.status ? "HTTP " + std::to_string(response.status) : response.error;
    throw DownloadError("could not download '" + file + "' (" + reason + ')', download_hint, false, response.retry);
  }
  fs::rename(part, dest);
}

// The pinned GGUF that carries `file` ("packed" in the release pin), or "" for a file the repository holds itself.
std::string packed_in(const std::string& file) {
  const auto packed = release().find("packed");
  return packed == release().end() ? std::string() : packed->value(file, std::string());
}

// Downloads the GGUF that carries `file` (once a pull: `packs` keeps them) and copies the file out of it. The copy must
// have the file's own pinned SHA-256, so a runner reads the same bytes either way.
void unpack_file(const fs::path& files_dir, const std::string& pack, const std::string& file, const std::string& hash,
                 const DownloadOptions& options, bool many, std::set<std::string>& packs) {
  const auto source = files_dir / pack;
  if (!packs.contains(pack)) {
    const auto& pack_hash = pinned_hash(pack);
    auto quiet = options;
    quiet.on_bytes = nullptr;  // the pull counts the files, not the GGUF they arrive in
    if (!regular_file(source) || sha256(source, options) != pack_hash) download_file(pack, source, pack_hash, quiet, many);
    packs.insert(pack);
  }
  const auto dest = files_dir / file;
  const auto part = partial_path(dest);
  fs::create_directories(dest.parent_path());
  try {
    vc::extract_gguf_file(source, file, part);
  } catch (const std::runtime_error& error) {
    throw DownloadError(error.what(), download_hint);
  }
  if (sha256(part, options) != hash) {
    fs::remove(part);
    throw DownloadError("SHA-256 verification failed for '" + file + "'", download_hint);
  }
  fs::rename(part, dest);
}

// A pinned file from any HTTPS address (never sends the Hugging Face token).
void download_pinned(const std::string& address, const fs::path& dest, const std::string& hash,
                     const DownloadOptions& options) {
  const auto part = partial_path(dest);
  fs::create_directories(dest.parent_path());
  fs::remove(part);
  Progress progress(options, dest.filename().string(), false);
  Transfer response;
  // The same retry window as Hugging Face files; each attempt starts the file again.
  for (int retry = 0;; ++retry) {
    check_interrupt(options);
    fs::remove(part);
    response = Transfer{};
    response.try_curl = true;
#if defined(CPPHTTPLIB_OPENSSL_SUPPORT)
    if (env("HTTPS_PROXY").empty() && env("https_proxy").empty() && env("ALL_PROXY").empty() &&
        env("all_proxy").empty() && env("HTTP_PROXY").empty() && env("http_proxy").empty()) {
      response = fetch_http(address, part, {}, {}, 0, progress, options);
      if (response.try_curl) fs::remove(part);
    }
#endif
    if (response.try_curl) response = fetch_curl(address, part, {}, {}, 0, progress, options);
    if (response.complete || !response.retry || retry == network_retries) break;
    wait_before_retry(retry, response.error, progress, options);
  }
  if (!response.complete) {
    const auto reason = response.status ? "HTTP " + std::to_string(response.status) : response.error;
    throw DownloadError("could not download " + address + " (" + reason + ')', download_hint, false, response.retry);
  }
  if (sha256(part, options) != hash) {
    fs::remove(part);
    throw DownloadError("SHA-256 verification failed for " + address, download_hint);
  }
  fs::rename(part, dest);
}

}  // namespace

bool prepare_local_kokoro(nlohmann::json& entry, const fs::path& pack) {
  if (entry.value("plugin", "") != "kokoro-ggml") {
    entry["options"]["verify_sha256"] = true;
    return true;
  }
  auto sidecar = pack;
  sidecar += ".sha256";
  std::error_code error;
  if (!fs::is_regular_file(sidecar, error)) return false;
  std::string expected(64, ' ');
  if (!std::ifstream(sidecar, std::ios::binary).read(expected.data(), 64)) return false;
  try {
    return sha256(pack, {}) == expected;
  } catch (const DownloadError&) {
    return false;
  }
}

void download_url(const std::string& address, const fs::path& dest, const std::string& sha256_hex,
                  const DownloadOptions& options) {
  CacheLock lock(dest.parent_path() / ".lock", options);
  if (regular_file(dest) && sha256(dest, options) == sha256_hex) return;
  fs::remove(dest);
  download_pinned(address, dest, sha256_hex, options);
}

DownloadError::DownloadError(std::string message, std::string hint, bool interrupted, bool offline)
    : std::runtime_error(std::move(message)), hint(std::move(hint)), interrupted(interrupted), offline(offline) {}

std::shared_ptr<void> lock_file(const fs::path& path, const DownloadOptions& options, bool shared) {
  return std::make_shared<CacheLock>(path, options, shared);
}

fs::path multimodal_home() {
#ifdef _WIN32
  if (const auto* custom = _wgetenv(L"MULTIMODAL_HOME"); custom && *custom) return fs::absolute(custom);
  if (const auto* home = _wgetenv(L"LOCALAPPDATA"); home && *home) return fs::absolute(fs::path(home) / "multimodal");
#else
  if (const auto custom = env("MULTIMODAL_HOME"); !custom.empty()) return fs::absolute(custom);
  if (const auto home = env("HOME"); !home.empty()) return fs::absolute(fs::path(home) / ".cache" / "multimodal");
#endif
  throw DownloadError("could not locate the model cache", "set MULTIMODAL_HOME to a writable directory");
}

fs::path release_files_dir(const fs::path& home) {
  const auto& pinned = release();
  return home / "models" / pinned.at("repository").get<std::string>() / pinned.at("revision").get<std::string>();
}

// A download was whole when it was checked. One with another size now was cut off, by a copy that stopped or a power cut.
bool cut_off(const fs::path& files_dir, const std::string& file) {
  if (!regular_file(files_dir / file) || !regular_file(files_dir / ".verified" / file)) return false;
  const auto size = fs::file_size(files_dir / file);
  return size != release().at("sizes").value(file, size);
}

bool files_cached(const fs::path& files_dir, const std::vector<std::string>& files) {
  if (files.empty()) return false;
  return std::all_of(files.begin(), files.end(), [&](const auto& file) {
    return release().at("sha256").contains(file) && regular_file(files_dir / file) && !cut_off(files_dir, file);
  });
}

bool cached(const Precision& precision, const fs::path& files_dir) {
  return files_cached(files_dir, precision.files) &&
         std::all_of(precision.sha256_sidecars.begin(), precision.sha256_sidecars.end(),
                     [&](const auto& file) {
                       std::error_code ec;
                       return fs::is_regular_file(files_dir / (file + ".sha256"), ec);
                     });
}

const Precision* cached_variant(const fs::path& files_dir, const Precision& precision) {
  if (files_cached(files_dir, precision.files)) return &precision;
  for (const auto& [name, other] : precision.other_encoders)
    if (files_cached(files_dir, other->files)) return other.get();
  for (const auto& [backend, other] : precision.backend_file_variants)
    if (files_cached(files_dir, other->files)) return other.get();
  return nullptr;
}

bool pulled(const fs::path& home, const fs::path& files_dir, const Model& model, const Precision& precision) {
  if (needs_conversion(model, precision)) return converted_any(precision, converted_dir(home, model, precision));
  if (precision.earlier && pulled(home, files_dir, model, *precision.earlier)) return true;
  return cached_variant(files_dir, precision) != nullptr;  // with any of its text encoders
}

// These files are here, whole, and unchanged since their check.
bool verified(const fs::path& files_dir, const std::vector<std::string>& files) {
  return std::all_of(files.begin(), files.end(), [&](const auto& file) {
    return regular_file(files_dir / file) &&
           cache_file_matches(files_dir / ".verified" / file, verification_stamp(files_dir / file, pinned_hash(file)));
  });
}

bool recheck_changed(const fs::path& files_dir, const std::vector<std::string>& files, const DownloadOptions& options) {
  bool all = true;
  for (const auto& file : files) {
    const auto stamp = files_dir / ".verified" / file;
    if (!regular_file(stamp)) {
      all = false;
      continue;
    }
    const auto& hash = pinned_hash(file);
    const auto signature = verification_stamp(files_dir / file, hash);
    if (cache_file_matches(stamp, signature)) continue;
    if (sha256(files_dir / file, options) != hash)
      throw DownloadError(options.label + " has a damaged file: " + file, "run multimodal pull " + options.label);
    try {
      write_cache_file(stamp, signature);
    } catch (const std::exception&) {  // a folder that cannot be written: the file is checked again next time
    }
  }
  return all;
}

void keep_engine_check(nlohmann::json& entry) {
  if (const auto settings = entry.find("options"); settings != entry.end() && settings->contains("verify_sha256"))
    (*settings)["verify_sha256"] = true;
}

// True when an earlier pull finished this model and its files have not changed since.
bool ready(const fs::path& files_dir, const fs::path& marker, const std::string& names, const std::vector<std::string>& files,
           const std::vector<std::string>& sidecars) {
  if (marker.empty() || !cache_file_matches(marker, names) || !verified(files_dir, files)) return false;
  return std::all_of(sidecars.begin(), sidecars.end(), [&](const auto& file) {
    return cache_file_matches(files_dir / (file + ".sha256"), pinned_hash(file) + '\n');
  });
}

std::uint64_t download_size(const std::vector<std::string>& files) {
  std::uint64_t total = 0;
  for (const auto& file : files) {
    const auto size = release().at("sizes").value(file, std::uint64_t{0});
    if (size == 0) return 0;  // a file from another catalog: the total is unknown
    total += size;
  }
  return total;
}

DownloadOptions download_options(const Model& model, const Precision& precision) {
  DownloadOptions options;
  options.label = model.id + ":" + precision.tag;
  options.license_url = model.license_url;
  options.cache_key = model.id + "--" + precision.tag;
  // Its own record, or pulling one text encoder would drop the files of another.
  if (!precision.text_encoder.empty()) {
    options.label += " --text-encoder " + precision.text_encoder;
    options.cache_key += ".te-" + precision.text_encoder;
  }
  if (!precision.voice.empty()) {
    options.label += " --voice " + precision.voice;
    options.cache_key += ".voice-" + precision.voice;
  }
  if (!precision.backend_file_set.empty()) {
    options.legacy_cache_key = options.cache_key;
    options.cache_key += ".backend-" + precision.backend_file_set;
  }
  options.sha256_sidecars = precision.sha256_sidecars;
  options.gated = model.gated;
  return options;
}

DownloadOptions extra_options(const Model& model, const Extra& extra, DownloadOptions options) {
  options.label += " --set " + extra.setting();
  auto name = extra.file;  // the whole path: two files can have one name
  std::ranges::replace(name, '/', '-');
  // Its own record for each precision that lists the file, or removing one would take it from the others.
  options.cache_key = model.id + "--extra-" + (extra.precision.empty() ? name : extra.precision + "-" + name);
  options.legacy_cache_key.clear();  // an extra owns a separate record
  options.sha256_sidecars.clear();
  return options;
}

namespace {

std::string disk_of(const fs::path& folder) {
#ifdef _WIN32
  return fs::canonical(folder).root_name().string();
#else
  struct stat status {};
  if (::stat(folder.c_str(), &status)) throw fs::filesystem_error("cannot read", folder, {errno, std::generic_category()});
  return std::to_string(status.st_dev);
#endif
}

// Stops before the first byte. A download that cannot fit would fill the disk and fail after that.
void check_disk_space(const fs::path& files_dir, const std::vector<std::string>& files) {
  struct Disk { std::uintmax_t needed = 0, available = 0; fs::path folder; };
  std::map<std::string, Disk> disks;  // a model's folder can be a link to another disk
  std::error_code error;
  for (const auto& file : files) {
    if (regular_file(files_dir / file)) continue;
    auto folder = (files_dir / file).parent_path();
    while (!fs::exists(folder, error)) folder = folder.parent_path();
    const auto space = fs::space(folder, error);
    if (error || !space.capacity) continue;  // some network mounts do not tell
    const auto size = release().at("sizes").value(file, std::uintmax_t{0});
    const auto partial = partial_path(files_dir / file);
    auto& disk = disks[disk_of(folder)];
    disk.needed += size - (regular_file(partial) ? std::min(size, partial_bytes(partial)) : 0);
    disk.available = space.available;
    disk.folder = folder;
  }
  for (const auto& [_, disk] : disks) {
    if (disk.needed <= disk.available) continue;
    throw DownloadError("not enough disk space in " + disk.folder.string() + ": " + format_size(disk.needed) + " needed, " +
                            format_size(disk.available) + " free",
                        "free space, or set MULTIMODAL_HOME to a folder on another disk");
  }
}

}  // namespace

namespace {

// The files this model's reference names: what its last pull stored, which an earlier catalog may have listed.
// Only names inside the cache folder count, since the reference is a plain file on disk.
std::vector<std::string> reference_files(const fs::path& marker) {
  std::vector<std::string> names;
  if (marker.empty() || !regular_file(marker)) return names;
  std::ifstream input(marker);
  const auto listed = json::parse(input, nullptr, false);
  if (!listed.is_array()) return names;
  for (const auto& entry : listed) {
    if (!entry.is_string()) continue;
    const fs::path path(entry.get<std::string>());
    if (path.empty() || path.has_root_path() ||
        std::any_of(path.begin(), path.end(), [](const auto& part) { return part == ".."; }))
      continue;
    names.push_back(entry.get<std::string>());
  }
  return names;
}

// An old combined record can establish a selected set without writing a new claim, provided it still names every
// selected file and the selected files and sidecars pass the same checks as the ordinary verified fast path.
bool legacy_ready(const fs::path& files_dir, const fs::path& marker, const std::vector<std::string>& files,
                  const std::vector<std::string>& sidecars) {
  const auto names = reference_files(marker);
  if (names.empty() || !std::ranges::all_of(files, [&](const auto& file) {
        return std::ranges::find(names, file) != names.end();
      })) return false;
  return ready(files_dir, marker, json(names).dump() + '\n', files, sidecars);
}

// The files that other references name: finished pulls of other models, pulls that are running and, when `stopped`,
// pulls that did not finish.
std::set<std::string> other_references(const fs::path& files_dir, const fs::path& marker, bool stopped) {
  std::set<std::string> names;
  const auto refs = files_dir / ".refs";
  if (!fs::exists(refs)) return names;
  const auto claim = marker.empty() ? fs::path() : claim_path(marker);
  const auto record = marker.empty() ? fs::path() : unfinished_path(marker);
  for (const auto& ref : fs::directory_iterator(refs)) {
    if (ref.path() == marker || ref.path() == claim || ref.path() == record) continue;
    if (ref.path().extension() != ".json" && !(stopped && ref.path().extension() == ".unfinished")) continue;
    if (!regular_file(ref.path())) continue;
    std::ifstream input(ref.path());
    const auto shared = json::parse(input, nullptr, false);
    if (!shared.is_array() || !std::all_of(shared.begin(), shared.end(), [](const auto& v) { return v.is_string(); })) {
      throw DownloadError("could not read cache references from '" + ref.path().string() + "'", cache_hint);
    }
    for (const auto& file : shared) names.insert(file.get<std::string>());
  }
  return names;
}

// Removes a cached file and what a pull or a runner left beside it. True when the file itself was there.
bool remove_cached(const fs::path& files_dir, const std::string& file, const std::set<std::string>& kept) {
  const auto path = files_dir / file;
  const auto partial = partial_path(path);
  fs::remove(files_dir / ".verified" / file);
  const bool removed = regular_file(path) && fs::remove(path);
  remove_pieces(partial);
  if (regular_file(partial)) fs::remove(partial);
  // A pack left by an interrupted pull; other models can share it, and may be downloading it now.
  if (const auto pack = packed_in(file);
      !pack.empty() && std::ranges::none_of(kept, [&](const auto& other) { return packed_in(other) == pack; })) {
    fs::remove(files_dir / pack);
    remove_pieces(partial_path(files_dir / pack));
    fs::remove(partial_path(files_dir / pack));
  }
  const auto sidecar = file + ".sha256";
  if (!release().at("sha256").contains(sidecar) && regular_file(files_dir / sidecar)) fs::remove(files_dir / sidecar);
  // Runners extract a packed .tar next to it on first use (vc::resolve_data_dir); remove that copy too.
  if (path.extension() == ".tar") {
    auto extracted = path;
    extracted += ".d";
    if (fs::is_directory(fs::symlink_status(extracted))) fs::remove_all(extracted);
    auto lock = extracted;
    lock += ".lock";
    if (regular_file(lock)) fs::remove(lock);
  }
  return removed;
}

// All files are here: writes what goes beside them, and that this model has them.
void record_pull(const fs::path& files_dir, const fs::path& marker, const std::string& names,
                 const std::vector<std::string>& files, const DownloadOptions& options) {
  CacheLock refs(refs_lock_path(files_dir), options);  // also: Windows refuses to replace a reference that `rm` is reading
  for (const auto& file : options.sha256_sidecars) {
    if (std::find(files.begin(), files.end(), file) == files.end()) {
      throw DownloadError("no downloaded weight for the SHA-256 sidecar of '" + file + "'",
                          "use a catalog from the same Multimodal.cpp release");
    }
    if (std::find(files.begin(), files.end(), file + ".sha256") == files.end()) {
      write_cache_file(files_dir / (file + ".sha256"), pinned_hash(file) + '\n');
    }
  }
  if (!marker.empty()) {
    // The files this model no longer lists: after this write nothing would name them.
    auto before = reference_files(marker);
    std::erase_if(before, [&](const auto& file) { return std::ranges::find(files, file) != files.end(); });
    // This pull has its files, so it succeeds even when the cleanup cannot run: another model's record cannot be
    // read, or a file is open on Windows. shortcut: the earlier files then stay, and nothing names them.
    try {
      const auto kept = before.empty() ? std::set<std::string>{} : other_references(files_dir, marker, true);
      for (const auto& file : before) {
        if (kept.contains(file)) continue;
        try {
          remove_cached(files_dir, file, kept);
        } catch (const std::exception&) {  // this one stays; the others can still go
        }
      }
    } catch (const std::exception&) {
    }
    write_cache_file(marker, names);
    fs::remove(unfinished_path(marker));
  }
}

}  // namespace

PullResult pull_files(const fs::path& files_dir, const std::vector<std::string>& files, const DownloadOptions& options) {
  try {
    if (files.empty()) return {};
    for (const auto& file : files) pinned_hash(file);
    const auto marker = options.cache_key.empty() ? fs::path() : marker_path(files_dir, options.cache_key);
    const auto names = json(files).dump() + '\n';
    // `run` of a model that is ready does not wait for the download of another one.
    if (options.reuse_verification && ready(files_dir, marker, names, files, options.sha256_sidecars)) return {};
    if (options.reuse_verification && !options.legacy_cache_key.empty() &&
        legacy_ready(files_dir, marker_path(files_dir, options.legacy_cache_key), files, options.sha256_sidecars)) return {};
    // Nor does one whose files all came with other models: it only has to be recorded. A GGUF that a stopped pull left
    // after taking its files out is removed in turn below: another pull can be writing it now.
    const bool pack_left = std::ranges::any_of(files, [&](const auto& file) {
      const auto pack = packed_in(file);
      return !pack.empty() && fs::exists(files_dir / pack);
    });
    if (options.reuse_verification && !pack_left && verified(files_dir, files)) {
      std::optional<CacheLock> model_lock;
      if (!marker.empty()) model_lock.emplace(model_lock_path(marker), options);
      const Claim claim(files_dir, marker, names, options);
      if (verified(files_dir, files)) {  // `rm` of the other model could take them until they were claimed
        record_pull(files_dir, marker, names, files, options);
        return {};
      }
    }
    // The cache lock comes first: a pull waiting for its turn must not hold up `rm` of its model.
    CacheLock lock(files_dir / ".lock", options);
    std::optional<CacheLock> model_lock;
    if (!marker.empty()) model_lock.emplace(model_lock_path(marker), options);
    check_disk_space(files_dir, files);
    const Claim claim(files_dir, marker, names, options);
    const Unfinished unfinished(files_dir, marker, files, names);
    PullResult result;
    std::uint64_t present = 0;
    auto file_options = options;
    std::set<std::string> packs;
    if (options.on_bytes) file_options.on_bytes = [&](std::uint64_t bytes) { options.on_bytes(present + bytes); };
    const auto finished = [&](const fs::path& path) {
      present += fs::file_size(path);
      if (options.on_bytes) options.on_bytes(present);
    };
    for (const auto& file : files) {
      check_interrupt(options);
      const auto dest = files_dir / file;
      const auto& hash = pinned_hash(file);
      const auto stamp = files_dir / ".verified" / file;
      if (regular_file(dest)) {
        const auto signature = verification_stamp(dest, hash);
        if (options.reuse_verification && cache_file_matches(stamp, signature)) {
          finished(dest);
          continue;
        }
        if (sha256(dest, options) == hash) {
          write_cache_file(stamp, signature);
          finished(dest);
          continue;
        }
      }
      if (options.offline) throw DownloadError(options.label + " is incomplete", "run: multimodal pull " + options.label);
      if (!cut_off(files_dir, file)) fs::remove(stamp);  // else the file stays known as cut off if this download stops
      if (const auto pack = packed_in(file); pack.empty()) download_file(file, dest, hash, file_options, files.size() > 1);
      else unpack_file(files_dir, pack, file, hash, file_options, files.size() > 1, packs);
      write_cache_file(stamp, verification_stamp(dest, hash));
      finished(dest);
      result.downloaded = true;
      result.bytes += fs::file_size(dest);
    }
    for (const auto& file : files)  // the files are out, so their GGUF goes (also one an interrupted pull left)
      if (const auto pack = packed_in(file); !pack.empty()) fs::remove(files_dir / pack);
    record_pull(files_dir, marker, names, files, options);
    return result;
  } catch (const std::system_error& error) {
    throw DownloadError(error.what(), cache_hint);
  }
}

std::size_t remove_files(const fs::path& files_dir, const std::vector<std::string>& files,
                         const std::vector<std::string>& retain, const std::string& cache_key,
                         const DownloadOptions& options) {
  try {
    if (!fs::exists(files_dir)) return 0;
    const auto marker = cache_key.empty() ? fs::path() : marker_path(files_dir, cache_key);
    const auto claim = marker.empty() ? fs::path() : claim_path(marker);
    std::optional<CacheLock> model_lock;
    if (!marker.empty()) model_lock.emplace(model_lock_path(marker), options);
    CacheLock lock(refs_lock_path(files_dir), options);
    auto kept = other_references(files_dir, marker, true);
    kept.insert(retain.begin(), retain.end());
    for (const auto& file : files) pinned_hash(file);
    auto all = files;
    const auto record = marker.empty() ? fs::path() : unfinished_path(marker);
    for (const auto& list : {marker, record})
      for (auto& file : reference_files(list))
        if (std::ranges::find(all, file) == all.end()) all.push_back(std::move(file));
    // shortcut: a concurrent rm can remove the same model after pull and before a runner opens its files;
    // add a runner lifetime lease if concurrent removal of active models must be supported.
    std::size_t removed = 0;
    for (const auto& file : all)
      if (!kept.contains(file) && remove_cached(files_dir, file, kept)) ++removed;
    if (!marker.empty()) {
      fs::remove(claim);
      fs::remove(marker);
      fs::remove(record);
    }
    return removed;
  } catch (const std::system_error& error) {
    throw DownloadError(error.what(), cache_hint);
  }
}

std::uintmax_t unfinished_bytes(const fs::path& files_dir, const std::vector<std::string>& files,
                                const std::string& cache_key) {
  try {
    const auto marker = marker_path(files_dir, cache_key);
    // Only a model that was asked for: models share files, and another one's download is not this one's.
    if (!fs::exists(unfinished_path(marker)) && !fs::exists(claim_path(marker))) return 0;
    const auto here = on_disk(files_dir, files);
    if (here.empty()) return 0;
    CacheLock lock(refs_lock_path(files_dir));
    const auto kept = other_references(files_dir, marker, false);
    std::uintmax_t left = 0;
    for (const auto& [name, bytes] : here) {
      if (!kept.contains(name) && std::ranges::none_of(kept, [&](const auto& other) { return packed_in(other) == name; }))
        left += bytes;
    }
    return left;
  } catch (const std::exception&) {
    return 0;  // a record cannot be read, so nothing is offered
  }
}

std::size_t remove_weights(const fs::path& home, const fs::path& files_dir, const Model& model,
                           const Precision& precision, const DownloadOptions& options) {
  if (!needs_conversion(model, precision)) {
    // An older release recorded this precision under its own model name; drop that record and what only it names.
    std::size_t removed = 0;
    if (precision.voice.empty())
      for (const auto& old : model.manifest.at("precisions").at(precision.tag).value("aliases", std::vector<std::string>{}))
        removed += remove_files(files_dir, {}, {}, old + "--" + precision.tag, options);
    for (const auto& [name, other] : precision.other_encoders)  // what was pulled with another text encoder
      removed += remove_files(files_dir, other->files, {}, download_options(model, *other).cache_key, options);
    for (const auto& [name, voice] : precision.voice_packs)
      removed += remove_files(files_dir, voice->files, {}, download_options(model, *voice).cache_key, options);
    std::set<std::string> removed_sets;
    for (const auto& [backend, variant] : precision.backend_file_variants)
      if (removed_sets.insert(variant->backend_file_set).second)
        removed += remove_files(files_dir, variant->files, {}, download_options(model, *variant).cache_key, options);
    if (precision.earlier) removed += remove_weights(home, files_dir, model, *precision.earlier, options);
    removed += remove_files(files_dir, precision.files, {}, download_options(model, precision).cache_key, options);
    // A precision's own extra files go with it, the ones that all share with the model's last precision.
    auto extras = precision.extras;
    if (precision.voice.empty() && std::ranges::none_of(model.precisions, [&](const auto& other) {
          return other.first != precision.tag && pulled(home, files_dir, model, other.second);
        }))
      extras.insert(extras.end(), model.extras.begin(), model.extras.end());
    for (const auto& extra : extras)
      removed += remove_files(files_dir, {extra.file}, {}, extra_options(model, extra, options).cache_key, options);
    return removed;
  }
  // A converted precision is its own folder; runtimes beside it (converted/.setup) may be shared and stay.
  std::size_t removed = 0;
  const auto dir = converted_dir(home, model, precision);
  std::error_code error;
  for (fs::recursive_directory_iterator it(dir, error), end; !error && it != end; it.increment(error))
    if (it->is_regular_file(error)) ++removed;
  fs::remove_all(dir, error);
  if (error) throw DownloadError("could not remove " + dir.string(), error.message());
  if (fs::is_empty(dir.parent_path(), error) && !error) fs::remove(dir.parent_path(), error);
  return removed;
}

}  // namespace mm
