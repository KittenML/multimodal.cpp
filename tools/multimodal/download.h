#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm {

struct DownloadError : std::runtime_error {
  DownloadError(std::string message, std::string hint, bool interrupted = false);
  std::string hint;
  bool interrupted;
};

struct DownloadOptions {
  std::string label;
  std::string license_url;
  std::string cache_key;
  std::vector<std::string> sha256_sidecars;
  bool gated = false;
  bool progress = false;
  bool reuse_verification = false;
  bool (*interrupted)() = nullptr;
};

struct PullResult {
  bool downloaded = false;
  std::uintmax_t bytes = 0;
};

std::string format_size(std::uintmax_t bytes);
std::filesystem::path multimodal_home();
std::filesystem::path release_files_dir(const std::filesystem::path& home);
bool files_cached(const std::filesystem::path& files_dir, const std::vector<std::string>& files);
PullResult pull_files(const std::filesystem::path& files_dir, const std::vector<std::string>& files,
                      const DownloadOptions& options = {});
// Downloads a file whose SHA-256 is pinned (helper tools); dest appears only once verified.
void download_url(const std::string& address, const std::filesystem::path& dest, const std::string& sha256_hex,
                  const DownloadOptions& options = {});
std::size_t remove_files(const std::filesystem::path& files_dir, const std::vector<std::string>& files,
                         const std::vector<std::string>& retain = {}, const std::string& cache_key = {},
                         const DownloadOptions& options = {});

}  // namespace mm
