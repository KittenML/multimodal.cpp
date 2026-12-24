// KittenTTS 0.8 and KittenTTS 2 mini, nano and pico on an NVIDIA GPU: the Lite engine's CUDA graph library (lite/src/capi/kitten_graph.cpp), opened at run
// time so the runner still starts on a machine without an NVIDIA driver.
#pragma once
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef _WIN32
#include <dlfcn.h>
#endif

class CudaGraph {
 public:
  CudaGraph(const std::string& gguf, int device) : device_(device) {
#ifdef _WIN32
    throw std::invalid_argument("KittenTTS GGUF packs run on CUDA on Linux only; use --device cpu");
#else
    library_ = dlopen("libkt08_cuda.so", RTLD_NOW | RTLD_LOCAL);
    if (!library_)
      throw std::invalid_argument(std::string("this KittenTTS runner was built without CUDA support for GGUF packs (") +
                                  dlerror() + "); use --device cpu");
    symbol(init_, "kt08g_init");
    symbol(error_, "kt08g_last_error");
    symbol(set_device_, "kt08g_set_device");
    symbol(load_, "kt08g_load");
    symbol(free_, "kt08g_free");
    symbol(set_speed_, "kt08g_set_speed");
    symbol(forward_, "kt08g_forward");
    symbol(count_, "kt08g_output_count");
    symbol(name_, "kt08g_output_name");
    symbol(data_, "kt08g_output_data");
    std::lock_guard<std::mutex> lock(mutex());
    check(init_("cuda"));
    check(set_device_(device_));
    model_ = load_(gguf.c_str(), gguf.c_str());
    if (!model_) throw std::runtime_error(error_());
#endif
  }
  CudaGraph(const CudaGraph&) = delete;
  CudaGraph& operator=(const CudaGraph&) = delete;
  ~CudaGraph() {
    std::lock_guard<std::mutex> lock(mutex());
    if (model_) free_(model_);
  }

  // The same inputs as the CPU calls; style points at one row of 256 floats. Without `durations` (KittenTTS 0.8) the
  // waveform has kt08_synthesize's 5000-sample tail trim. With it (KittenTTS 2) the waveform is whole and
  // `durations` receives t_dur, for kt08_internal::finish_tiny_chunk.
  std::vector<float> synthesize(const std::vector<int32_t>& ids, const float* style, float speed,
                                std::vector<float>* durations) {
    const std::vector<float> idf(ids.begin(), ids.end());
    const char* names[] = {"phoneme_ids", "style_dec", "style_pred"};
    const float* data[] = {idf.data(), style, style + 128};
    const int64_t sizes[] = {static_cast<int64_t>(idf.size()), 128, 128};
    std::lock_guard<std::mutex> lock(mutex());  // the engine's GPU state is global
    check(set_device_(device_));                // the current device is per thread
    check(set_speed_(model_, speed));
    check(forward_(model_, 3, names, data, sizes));
    std::vector<float> audio = output("t_audio");
    if (durations) *durations = output("t_dur");
    else audio.resize(audio.size() > 5000 ? audio.size() - 5000 : 0);
    return audio;
  }

 private:
  std::vector<float> output(const std::string& name) {
    for (int i = 0; i < count_(model_); ++i) {
      if (name != name_(model_, i)) continue;
      int64_t size = 0;
      const float* data = data_(model_, i, &size);
      return std::vector<float>(data, data + size);
    }
    throw std::runtime_error("the model has no " + name + " output");
  }
  static std::mutex& mutex() {
    static std::mutex value;
    return value;
  }
#ifndef _WIN32
  template <typename F>
  void symbol(F& out, const char* name) {
    out = reinterpret_cast<F>(dlsym(library_, name));
    if (!out) throw std::runtime_error(std::string("libkt08_cuda.so lacks ") + name);
  }
#endif
  void check(int status) {
    if (status != 0) throw std::runtime_error(error_());
  }

  void* library_ = nullptr;  // stays loaded: the CUDA runtime inside it must not be unloaded
  void* model_ = nullptr;
  int device_ = 0;
  int (*init_)(const char*) = nullptr;
  const char* (*error_)() = nullptr;
  int (*set_device_)(int) = nullptr;
  void* (*load_)(const char*, const char*) = nullptr;
  void (*free_)(void*) = nullptr;
  int (*set_speed_)(void*, float) = nullptr;
  int (*forward_)(void*, int, const char* const*, const float* const*, const int64_t*) = nullptr;
  int (*count_)(void*) = nullptr;
  const char* (*name_)(void*, int) = nullptr;
  const float* (*data_)(void*, int, int64_t*) = nullptr;
};
