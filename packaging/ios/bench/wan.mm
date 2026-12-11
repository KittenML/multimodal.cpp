// Single-request native Wan2.2 sample. The app reads Documents/mmb/request.json
// and writes the tight RGB24 frames and a JSON result beside it.
#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <pthread.h>
#include <unistd.h>

#include <nlohmann/json.hpp>
#include "edge-dit.h"

using json = nlohmann::json;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static json generate(const fs::path& directory, const json& request) {
  const auto asset_dir = directory / "assets";
  const auto dit = (asset_dir / "dit.gguf").string();
  const auto vae = (asset_dir / "vae.gguf").string();
  const auto text_encoder = (asset_dir / "t5.gguf").string();
  for (const auto* path : {&dit, &vae, &text_encoder}) {
    if (!fs::is_regular_file(*path)) {
      throw std::runtime_error("Model file is missing: " + *path);
    }
  }

  const bool all_metal = request.value("all_metal", false);
  setenv("ED_BACKEND", "metal", 1);
  setenv("ED_WAN_CPU_TEXT", all_metal ? "0" : "1", 1);
  setenv("ED_WAN_CPU_VAE", all_metal ? "0" : "1", 1);
  setenv("ED_T5_EMBEDDING_Q6_K", "1", 1);
  setenv("ED_WAN_MMAP_WINDOWS", "1", 1);

  ed_context_params_t model{};
  ed_context_params_init(&model);
  model.diffusion_model_path = dit.c_str();
  model.vae_path = vae.c_str();
  model.t5xxl_path = text_encoder.c_str();
  model.n_threads = 6;
  model.weight_type = ED_DTYPE_AUTO;
  model.auto_allocate = true;
  model.max_vram_gb = 0;
  model.dit_offload = false;
  model.text_encoder_offload = false;
  model.vae_offload = false;
  model.stage_weights = true;
  model.mmap_weights = true;
  model.vae_tiling.enabled = true;
  model.vae_tiling.rel_size_x = model.vae_tiling.rel_size_y = 2.0f;

  const auto prompt = request.at("prompt").get<std::string>();
  const auto negative = request.value("negative_prompt", std::string());
  ed_video_generation_params_t params{};
  ed_video_generation_params_init(&params);
  params.prompt = prompt.c_str();
  params.negative_prompt = negative.c_str();
  params.width = request.value("width", 512);
  params.height = request.value("height", 320);
  params.frames = request.value("num_frames", 9);
  params.fps = request.value("fps", 24);
  params.seed = request.value("seed", int64_t{84037});
  params.sample.steps = request.value("steps", 6);
  params.sample.cfg_scale = request.value("guidance_scale", 6.0f);
  params.sample.sampler = ED_SAMPLER_EULER;
  params.sample.scheduler = ED_SCHEDULER_DISCRETE;
  params.sample.flow_shift = request.value("flow_shift", 3.0f);
  params.sample.cache_mode = ED_CACHE_DISABLED;
  if (prompt.empty() || params.width <= 0 || params.height <= 0 ||
      params.width % 16 || params.height % 16 || params.frames <= 0 ||
      (params.frames - 1) % 4 || params.fps <= 0 || params.sample.steps <= 0) {
    throw std::runtime_error("Expected a prompt, dimensions divisible by 16, 4n+1 frames, and positive fps and steps.");
  }

  std::string pixels;
  ed_image_t image{};
  if (request.value("image_to_video", false)) {
    std::ifstream file(directory / "reference.rgb", std::ios::binary);
    const auto size = static_cast<size_t>(params.width) * params.height * 3;
    pixels = std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    if (pixels.size() != size) {
      throw std::runtime_error("reference.rgb must contain one RGB24 frame at the requested dimensions.");
    }
    image = {static_cast<uint32_t>(params.width), static_cast<uint32_t>(params.height), 3,
             reinterpret_cast<uint8_t*>(pixels.data())};
    params.init_image = &image;
  }

  std::unique_ptr<ed_context_t, decltype(&ed_free_context)> context(
      ed_create_context(&model), &ed_free_context);
  if (!context) {
    throw std::runtime_error("ed_create_context failed.");
  }

  ed_video_t video{};
  if (ed_generate_video(context.get(), &params, &video) != ED_STATUS_OK) {
    const char* message = ed_get_last_error(context.get());
    throw std::runtime_error(message ? message : "ed_generate_video failed.");
  }
  std::unique_ptr<ed_video_t, decltype(&ed_free_video)> output(&video, &ed_free_video);
  if (video.frame_count != params.frames || !video.frames) {
    throw std::runtime_error("The SDK returned an unexpected frame count.");
  }
  const auto temporary_clip = directory / "clip.rgb.tmp";
  std::ofstream raw(temporary_clip, std::ios::binary);
  for (int i = 0; i < video.frame_count; ++i) {
    const auto& frame = video.frames[i];
    if (!frame.data || frame.width != static_cast<uint32_t>(params.width) ||
        frame.height != static_cast<uint32_t>(params.height) || frame.channels != 3) {
      throw std::runtime_error("The SDK returned a frame outside the requested RGB24 format.");
    }
    raw.write(reinterpret_cast<const char*>(frame.data),
              static_cast<std::streamsize>(frame.width) * frame.height * frame.channels);
  }
  raw.close();
  if (!raw) {
    throw std::runtime_error("Could not write clip.rgb.");
  }
  fs::rename(temporary_clip, directory / "clip.rgb");
  return {{"status", "complete"}, {"width", params.width}, {"height", params.height},
          {"frames", video.frame_count}, {"fps", params.fps}, {"clip", "clip.rgb"},
          {"placement", all_metal ? "metal" : "cpu-text-and-vae-metal-diffusion"}};
}

static void* run_request(void*) {
  @autoreleasepool {
    NSString* documents = NSSearchPathForDirectoriesInDomains(
        NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
    const auto directory = fs::path(documents.fileSystemRepresentation) / "mmb";
    const auto config = directory / "request.json";
    if (!fs::is_regular_file(config)) {
      return nullptr;
    }
    const auto start = Clock::now();
    json result;
    std::string request_id;
    try {
      std::ifstream request(config);
      const auto input = json::parse(request);
      request_id = input.value("request_id", std::string());
      result = generate(directory, input);
    } catch (const std::exception& error) {
      result = {{"status", "failed"}, {"error", error.what()}};
    }
    if (!request_id.empty()) result["request_id"] = request_id;
    result["elapsed_s"] = std::chrono::duration<double>(Clock::now() - start).count();
    const auto temporary_result = directory / "result.json.tmp";
    std::ofstream report(temporary_result);
    report << result.dump(2) << '\n';
    report.close();
    if (!report) _exit(1);
    std::error_code error;
    fs::rename(temporary_result, directory / "result.json", error);
    _exit(!error && result.value("status", std::string()) == "complete" ? 0 : 1);
  }
}

int main(int argc, char** argv) {
  pthread_attr_t worker_options;
  pthread_attr_init(&worker_options);
  pthread_attr_setdetachstate(&worker_options, PTHREAD_CREATE_DETACHED);
  pthread_attr_setstacksize(&worker_options, 64 * 1024 * 1024);
  pthread_t worker;
  const int status = pthread_create(&worker, &worker_options, run_request, nullptr);
  pthread_attr_destroy(&worker_options);
  if (status != 0) {
    return status;
  }
  @autoreleasepool {
    return UIApplicationMain(argc, argv, nil, nil);
  }
}
