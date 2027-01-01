// SPDX-License-Identifier: Apache-2.0
// A file that only some requests need. multimodal downloads it for the first of them, so it is read then, not with the
// model.
#pragma once

#include "vc/status.h"

#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>

namespace tinyasr {

template <class T>
class Extra {  // any thread may ask
 public:
  explicit Extra(std::string path) : path_(std::move(path)) {}
  bool named() const { return !path_.empty(); }
  const T* loaded() const { return value_.get(); }
  // read(path) gives a std::unique_ptr<const T>. setting: param=value, what a pull is told to get.
  template <class Load>
  vc::Status load(const Load& read, const char* what, const char* param, const char* setting) {
    const auto refused = [&](const std::string& why) {
      return vc::Status::Error(MM_ERR_INVALID_REQUEST, std::string(what) + why, param);
    };
    if (!named()) return refused(" needs a TinyASR file that this server was not given");
    const std::lock_guard lock(mutex_);
    if (value_) return vc::Status::Ok();
    std::error_code error;
    if (!std::filesystem::exists(std::filesystem::path(std::u8string(path_.begin(), path_.end())), error))
      return refused(std::string(" needs a file that is not downloaded: multimodal pull tinyasr --set ") + setting);
    try {
      value_ = read(path_);
    } catch (const std::exception& failure) {
      return vc::Status::Error(MM_ERR_INTERNAL, failure.what(), param);
    }
    return vc::Status::Ok();
  }

 private:
  const std::string path_;
  std::mutex mutex_;
  std::unique_ptr<const T> value_;
};

}  // namespace tinyasr
