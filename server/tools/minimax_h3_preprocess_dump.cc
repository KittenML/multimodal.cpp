// Writes the C++ MiniMax-H3 preprocessing in the old Python preprocessor's file format, for parity checks.
// Usage: minimax_h3_preprocess_dump TOKENIZER_JSON WORKSPACE (reads WORKSPACE/request.json, writes prepared.json)
#include "minimax_h3_preprocess.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <iterator>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: minimax_h3_preprocess_dump TOKENIZER_JSON WORKSPACE\n";
    return 2;
  }
  const std::filesystem::path workspace = argv[2];
  const auto request = nlohmann::json::parse(std::ifstream(workspace / "request.json"));
  std::vector<std::string> images;
  for (const auto& path : request.at("references")) {
    std::ifstream file(path.get<std::string>(), std::ios::binary);
    images.emplace_back(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
  }
  const vc::media::QwenImageTokenizer tokenizer(argv[1]);
  const auto prepared = vc::media::minimax_h3_prepare(tokenizer, request.at("prompt").get<std::string>(), images,
                                                      request.at("height"), request.at("width"), request.at("min_generation_area"));
  nlohmann::json references = nlohmann::json::array();
  for (size_t i = 0; i < prepared.references.size(); ++i) {
    const auto& reference = prepared.references[i];
    const auto pixels = workspace / ("pixels-" + std::to_string(i) + ".f32");
    const auto vision = workspace / ("vision-" + std::to_string(i) + ".f32");
    std::ofstream(pixels, std::ios::binary).write(reinterpret_cast<const char*>(reference.normalized_pixels.data()),
                                                  std::streamsize(reference.normalized_pixels.size() * sizeof(float)));
    std::ofstream(vision, std::ios::binary).write(reinterpret_cast<const char*>(reference.vision_patches.data()),
                                                  std::streamsize(reference.vision_patches.size() * sizeof(float)));
    references.push_back({{"width", reference.width}, {"height", reference.height}, {"vision_width", reference.vision_width},
                          {"vision_height", reference.vision_height}, {"prompt_offset", reference.prompt_offset},
                          {"pixels_path", pixels.string()}, {"vision_path", vision.string()}});
  }
  std::ofstream(workspace / "prepared.json") << nlohmann::json{{"tokens", prepared.tokens}, {"references", references},
                                                               {"width", prepared.width}, {"height", prepared.height}}.dump();
  return 0;
}
