#pragma once
// Packed data files: a model option or pack may name an uncompressed POSIX ustar ".tar" instead of a directory.
// resolve_data_dir() extracts it once next to the archive (<archive>.d, or a per-user name in the system temp dir
// when that is not writable) and returns the extraction directory; a directory (or any path not ending in ".tar") is returned as is.
// The archive is trusted only for its bytes: names are checked (no absolute paths, "..", backslashes, ':'), and only
// regular files and directories are accepted (no links, devices, pax/GNU extension headers).
// Extraction goes into a private staging directory created exclusively under an unpredictable name, and is published
// under a cross-process lock (<dest>.lock), so a concurrent loader never deletes a finished matching extraction.
// An existing extraction is reused only when it is a real directory (not a link) owned by the current user.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/locking.h>
#include <sys/stat.h>
#include <thread>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace vc {
namespace data_archive_detail {
namespace fs = std::filesystem;

constexpr size_t kBlock = 512;

inline bool has_tar_suffix(const std::string& path) {
  if (path.size() < 4) return false;
  const std::string tail = path.substr(path.size() - 4);
  return tail[0] == '.' && (tail[1] | 0x20) == 't' && (tail[2] | 0x20) == 'a' && (tail[3] | 0x20) == 'r';
}

// A real directory (not a symlink) owned by the current user.
inline bool owned_directory(const fs::path& path) {
#if defined(_WIN32)
  std::error_code ec;
  return fs::is_directory(fs::symlink_status(path, ec));
#else
  struct stat info {};
  return lstat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode) && info.st_uid == geteuid();
#endif
}

// Exclusive cross-process lock on a lock file; acquire() returns false when the file cannot be created or is not
// a regular file owned by the current user (the caller then tries another location).
class PublishLock {
 public:
  PublishLock() = default;
  PublishLock(const PublishLock&) = delete;
  PublishLock& operator=(const PublishLock&) = delete;
#if defined(_WIN32)
  // CRT region lock (no <windows.h> in this header: it is included by model plugins).
  ~PublishLock() {
    if (fd_ == -1) return;
    if (locked_) {
      _lseek(fd_, 0, SEEK_SET);
      _locking(fd_, _LK_UNLCK, 1);
    }
    _close(fd_);
  }
  bool acquire(const fs::path& path) {
    if (_wsopen_s(&fd_, path.c_str(), _O_CREAT | _O_RDWR | _O_BINARY | _O_NOINHERIT, _SH_DENYNO,
                  _S_IREAD | _S_IWRITE) != 0) {
      fd_ = -1;
      return false;
    }
    for (;;) {
      _lseek(fd_, 0, SEEK_SET);
      if (_locking(fd_, _LK_NBLCK, 1) == 0) return locked_ = true;
      if (errno != EACCES && errno != EDEADLOCK) return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }

 private:
  int fd_ = -1;
  bool locked_ = false;
#else
  ~PublishLock() {
    if (fd_ != -1) close(fd_);
  }
  bool acquire(const fs::path& path) {
    fd_ = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd_ == -1) return false;
    struct stat info {};
    if (fstat(fd_, &info) != 0 || !S_ISREG(info.st_mode) || info.st_uid != geteuid()) return false;
    while (flock(fd_, LOCK_EX) == -1) {
      if (errno != EINTR) return false;
    }
    return true;
  }

 private:
  int fd_ = -1;
#endif
};

// Creates a new private staging directory next to dest; returns "" when none can be created there.
inline fs::path make_staging_dir(const fs::path& dest) {
#if defined(_WIN32)
  std::random_device random;
  for (int attempt = 0; attempt < 16; ++attempt) {
    char suffix[17];
    std::snprintf(suffix, sizeof suffix, "%08x%08x", random(), random());
    const fs::path tmp = dest.string() + ".tmp-" + suffix;
    std::error_code ec;
    if (fs::create_directory(tmp, ec)) return tmp;  // false (no error) when the name already exists: try another
    if (ec) return {};
  }
  return {};
#else
  std::string pattern = dest.string() + ".tmp-XXXXXX";
  if (mkdtemp(pattern.data()) == nullptr) return {};  // exclusive create, mode 0700
  return pattern;
#endif
}

// Modification time at the filesystem clock's full resolution (not truncated to seconds), so an archive rewritten
// within the same second with the same size still invalidates its extraction.
inline long long mtime_ticks(const fs::path& path) {
  return static_cast<long long>(fs::last_write_time(path).time_since_epoch().count());
}

inline std::string marker_text(uintmax_t size, long long mtime) {
  return std::to_string(size) + " " + std::to_string(mtime);
}

inline bool marker_matches(const fs::path& dest, const std::string& want) {
  if (!owned_directory(dest)) return false;
  std::ifstream stream(dest / ".vc-archive", std::ios::binary);
  if (!stream) return false;
  unsigned long long size = 0;
  long long mtime = 0;
  if (!(stream >> size >> mtime)) return false;
  return marker_text(size, mtime) == want;
}

inline uint64_t parse_octal(const char* field, size_t length, const char* what) {
  size_t i = 0;
  while (i < length && field[i] == ' ') ++i;
  uint64_t value = 0;
  bool any = false;
  for (; i < length && field[i] != '\0' && field[i] != ' '; ++i) {
    if (field[i] < '0' || field[i] > '7' || value > (UINT64_MAX >> 3))
      throw std::runtime_error(std::string("data archive: bad octal ") + what + " field");
    value = (value << 3) | static_cast<uint64_t>(field[i] - '0');
    any = true;
  }
  if (!any) throw std::runtime_error(std::string("data archive: empty ") + what + " field");
  return value;
}

inline std::string field_string(const char* field, size_t length) {
  size_t n = 0;
  while (n < length && field[n] != '\0') ++n;
  return std::string(field, n);
}

// Validates an archive member name and returns it as a relative path ("" for the archive root).
inline fs::path member_path(const std::string& name) {
  if (name.empty()) throw std::runtime_error("data archive: empty entry name");
  if (name[0] == '/') throw std::runtime_error("data archive: absolute path rejected: " + name);
  if (name.find('\\') != std::string::npos) throw std::runtime_error("data archive: backslash in name rejected: " + name);
  if (name.find(':') != std::string::npos) throw std::runtime_error("data archive: ':' in name rejected: " + name);
  fs::path out;
  size_t begin = 0;
  while (begin <= name.size()) {
    size_t end = name.find('/', begin);
    if (end == std::string::npos) end = name.size();
    const std::string part = name.substr(begin, end - begin);
    if (part == "..") throw std::runtime_error("data archive: '..' in name rejected: " + name);
    if (!part.empty() && part != ".") out /= part;
    begin = end + 1;
  }
  return out;
}

inline bool read_exact(std::istream& in, char* data, size_t size) {
  in.read(data, static_cast<std::streamsize>(size));
  return static_cast<size_t>(in.gcount()) == size;
}

inline void extract_into(const fs::path& archive, const fs::path& dir) {
  std::ifstream in(archive, std::ios::binary);
  if (!in) throw std::runtime_error("data archive: cannot open " + archive.string());
  std::vector<char> buffer(1 << 20);
  char header[kBlock];
  bool ended = false;
  while (!ended) {
    if (!read_exact(in, header, kBlock))
      throw std::runtime_error("data archive: truncated (no end-of-archive marker): " + archive.string());
    bool zero = true;
    for (char c : header) if (c != '\0') { zero = false; break; }
    if (zero) { ended = true; break; }
    uint64_t sum = 0;
    for (size_t i = 0; i < kBlock; ++i)
      sum += (i >= 148 && i < 156) ? uint64_t(' ') : static_cast<unsigned char>(header[i]);
    if (sum != parse_octal(header + 148, 8, "checksum"))
      throw std::runtime_error("data archive: header checksum mismatch (not a ustar archive?): " + archive.string());
    std::string name = field_string(header, 100);
    const std::string prefix = field_string(header + 345, 155);
    if (!prefix.empty()) name = prefix + "/" + name;
    const char type = header[156];
    const uint64_t size = parse_octal(header + 124, 12, "size");
    if (type != '0' && type != '\0' && type != '5')
      throw std::runtime_error(std::string("data archive: unsupported entry type '") +
                               (type >= 32 && type < 127 ? type : '?') + "' for " + name +
                               " (only regular files and directories; no links, devices or pax/GNU headers)");
    const fs::path relative = member_path(name);
    if (type == '5') {
      if (!relative.empty()) fs::create_directories(dir / relative);
      continue;
    }
    if (relative.empty()) throw std::runtime_error("data archive: file entry without a name");
    const fs::path target = dir / relative;
    fs::create_directories(target.parent_path());
    std::ofstream out(target, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("data archive: cannot create " + target.string());
    for (uint64_t left = size; left;) {
      const size_t step = static_cast<size_t>(left < buffer.size() ? left : buffer.size());
      if (!read_exact(in, buffer.data(), step)) throw std::runtime_error("data archive: truncated inside " + name);
      out.write(buffer.data(), static_cast<std::streamsize>(step));
      left -= step;
    }
    out.close();
    if (!out) throw std::runtime_error("data archive: write failed for " + target.string());
    const size_t pad = static_cast<size_t>((kBlock - size % kBlock) % kBlock);
    if (pad && !read_exact(in, header, pad)) throw std::runtime_error("data archive: truncated after " + name);
  }
}

// Extracts into a private staging directory, writes the marker last, and renames it to dest under <dest>.lock.
// Returns false when no lock or staging directory can be created next to dest (caller falls back to the temp dir).
inline bool materialize(const fs::path& archive, const fs::path& dest, uintmax_t size, long long mtime) {
  const std::string want = marker_text(size, mtime);
  if (marker_matches(dest, want)) return true;
  PublishLock lock;
  if (!lock.acquire(dest.string() + ".lock")) return false;
  if (marker_matches(dest, want)) return true;  // published by a concurrent loader while this one waited
  const fs::path tmp = make_staging_dir(dest);
  if (tmp.empty()) return false;
  try {
    extract_into(archive, tmp);
    std::ofstream marker(tmp / ".vc-archive", std::ios::binary | std::ios::trunc);
    marker << want << "\n";
    marker.close();
    if (!marker) throw std::runtime_error("data archive: cannot write marker in " + tmp.string());
    std::error_code ec;
    fs::remove_all(dest, ec);  // a stale extraction of an older archive (or a link); only replaced under the lock
    ec.clear();
    fs::rename(tmp, dest, ec);
    if (ec)
      throw std::runtime_error("data archive: cannot rename " + tmp.string() + " to " + dest.string() + ": " +
                               ec.message());
  } catch (...) {
    std::error_code ignore;
    fs::remove_all(tmp, ignore);
    throw;
  }
  return true;
}

inline std::string fallback_name(const fs::path& archive, uintmax_t size, long long mtime) {
  uint64_t hash = 1469598103934665603ull;  // FNV-1a
  for (unsigned char c : archive.string() + "|" + marker_text(size, mtime)) { hash ^= c; hash *= 1099511628211ull; }
  char hex[17];
  std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(hash));
#if defined(_WIN32)
  return std::string("vc-archive-") + hex;
#else
  return "vc-archive-" + std::to_string(static_cast<unsigned long long>(geteuid())) + "-" + hex;  // per user
#endif
}

inline std::string resolve_tar(const std::string& path, size_t max_dir_length) {
  std::error_code ec;
  if (fs::is_directory(path, ec)) return path;
  if (!fs::is_regular_file(path, ec)) throw std::runtime_error("data archive not found: " + path);
  const fs::path archive = fs::absolute(path, ec);
  if (ec) throw std::runtime_error("data archive: cannot resolve " + path);
  const uintmax_t size = fs::file_size(archive);
  const long long mtime = mtime_ticks(archive);
  const fs::path beside = archive.string() + ".d";
  if (beside.string().size() <= max_dir_length && materialize(archive, beside, size, mtime))
    return beside.string();
  const fs::path temp = fs::temp_directory_path() / fallback_name(archive, size, mtime);
  if (temp.string().size() <= max_dir_length && materialize(archive, temp, size, mtime)) return temp.string();
  throw std::runtime_error("data archive: no writable directory to extract " + path);
}
}  // namespace data_archive_detail

inline std::string resolve_data_dir(const std::string& path) {
  if (!data_archive_detail::has_tar_suffix(path)) return path;
  return data_archive_detail::resolve_tar(path, std::string::npos);
}

// The eSpeak NG to load without an espeak_library option: the pack's, else the package's (the CLI exports it, with
// its data), else none, meaning the system's.
inline std::string default_espeak_library(const std::string& pack_library, std::string& data) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(pack_library, ec)) return pack_library;
  const char* own = std::getenv("AUDIOCPP_ESPEAK_LIBRARY");
  if (!own || !*own) return {};
  if (const char* own_data = std::getenv("AUDIOCPP_ESPEAK_DATA"); own_data && *own_data) data = own_data;
  return own;
}

// espeak_data option: an espeak-ng-data directory, or a .tar whose top level holds espeak-ng-data/.
inline std::string resolve_espeak_data(const std::string& path) {
  if (!data_archive_detail::has_tar_suffix(path)) return path;
  constexpr char suffix[] = "/espeak-ng-data";
  // eSpeak NG stores the data directory, including its terminator, in a 160-byte buffer on Linux.
  return data_archive_detail::resolve_tar(path, 160 - sizeof suffix) + suffix;
}
}  // namespace vc
