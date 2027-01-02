#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm {

struct Model;
struct Precision;
struct Extra;

struct DownloadError : std::runtime_error {
  DownloadError(std::string message, std::string hint, bool interrupted = false, bool offline = false);
  std::string hint;
  bool interrupted;
  bool offline;  // no connection, also after every retry
};

struct DownloadOptions {
  std::string label;
  std::string license_url;
  std::string cache_key;
  std::string legacy_cache_key;  // earlier combined record for a backend file set
  std::vector<std::string> sha256_sidecars;
  bool gated = false;
  bool progress = false;
  bool reuse_verification = false;
  bool offline = false;  // a missing or damaged file is an error
  std::function<bool()> interrupted;
  std::function<void(std::uint64_t)> on_bytes;  // bytes of this pull present so far, over all its files
  std::function<void()> on_retry;  // the connection was lost and is tried again after a wait
};

// Native Kokoro checks the sidecar itself. Check here for the GGML runner, once per local pack load.
bool prepare_local_kokoro(nlohmann::json& entry, const std::filesystem::path& pack);

struct PullResult {
  bool downloaded = false;
  std::uintmax_t bytes = 0;
};

std::string format_size(std::uintmax_t bytes);
// Columns of the terminal behind stderr, 0 when unknown. A line that is redrawn asks each time: windows change size.
std::size_t terminal_columns();
// An exclusive lock on the file at `path`, held until the result is gone. While another process holds it this waits,
// until `options.interrupted` says to give up with a DownloadError. A `shared` lock waits only for an exclusive one.
std::shared_ptr<void> lock_file(const std::filesystem::path& path, const DownloadOptions& options, bool shared = false);
std::filesystem::path multimodal_home();
std::filesystem::path release_files_dir(const std::filesystem::path& home);
bool files_cached(const std::filesystem::path& files_dir, const std::vector<std::string>& files);
// Whether nothing of this precision, with its own text encoder, is left to download.
bool cached(const Precision& precision, const std::filesystem::path& files_dir);
// The precision, or its copy with another text encoder, whose files are all downloaded. Null when none is.
const Precision* cached_variant(const std::filesystem::path& files_dir, const Precision& precision);
// The weights are here: downloaded, or converted on this computer.
bool pulled(const std::filesystem::path& home, const std::filesystem::path& files_dir, const Model& model, const Precision& precision);
std::uint64_t download_size(const std::vector<std::string>& files);
// Before an engine loads files that it does not check itself. As `run` does, a file whose size or time is not that of its
// last check is checked again, and a damaged one is a DownloadError. False when a file has no record of a check, such as
// one copied by hand: then the engine has to check.
bool recheck_changed(const std::filesystem::path& files_dir, const std::vector<std::string>& files,
                     const DownloadOptions& options);
// Lets the engine of this runner entry check its files again, where the catalog turns that off.
void keep_engine_check(nlohmann::json& entry);
DownloadOptions download_options(const Model& model, const Precision& precision);
// The same for one extra file of the model. It has a record of its own: a pull removes what its record named before
// and it does not name now, and requests ask for one extra file at a time.
DownloadOptions extra_options(const Model& model, const Extra& extra, DownloadOptions options);
PullResult pull_files(const std::filesystem::path& files_dir, const std::vector<std::string>& files,
                      const DownloadOptions& options = {});
// Downloads a file whose SHA-256 is pinned (helper tools); dest appears only once verified.
void download_url(const std::string& address, const std::filesystem::path& dest, const std::string& sha256_hex,
                  const DownloadOptions& options = {});
std::size_t remove_files(const std::filesystem::path& files_dir, const std::vector<std::string>& files,
                         const std::vector<std::string>& retain = {}, const std::string& cache_key = {},
                         const DownloadOptions& options = {});
// The bytes of these files that a download of `cache_key` that is running or stopped left, parts included, without
// those a downloaded model uses. 0 when this key was not asked for, whatever another model left of the same files.
std::uintmax_t unfinished_bytes(const std::filesystem::path& files_dir, const std::vector<std::string>& files,
                                const std::string& cache_key);
// Removes what `multimodal rm` removes on this computer: files no other pulled model uses, or the converted folder.
// Of the options, `progress` and `interrupted` count: how to wait for another process that is downloading the same model.
std::size_t remove_weights(const std::filesystem::path& home, const std::filesystem::path& files_dir, const Model& model,
                           const Precision& precision, const DownloadOptions& options = {});

}  // namespace mm
