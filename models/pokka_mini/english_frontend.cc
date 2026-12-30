#include "english_frontend.h"

#include "english_numbers.h"
#include "english_pos.h"
#include "english_tokens.h"

#include <gguf.h>

#include <mutex>
#include <stdexcept>
#include <string>

namespace mm_pokka {
namespace {

std::string_view lookup_string(const gguf_context* metadata, const char* key) {
  if (!metadata) throw std::invalid_argument("Pokka Mini GGUF metadata is missing");
  const auto id = gguf_find_key(metadata, key);
  if (id < 0 || gguf_get_kv_type(metadata, id) != GGUF_TYPE_STRING) {
    throw std::runtime_error(std::string("Pokka Mini GGUF lacks ") + key);
  }
  return gguf_get_val_str(metadata, id);
}

int64_t lookup_array(const gguf_context* metadata, const char* key, gguf_type type) {
  const auto id = gguf_find_key(metadata, key);
  if (id < 0 || gguf_get_kv_type(metadata, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(metadata, id) != type) {
    throw std::runtime_error(std::string("Pokka Mini GGUF lacks ") + key);
  }
  return id;
}

std::string_view asset(const gguf_context* metadata, std::string_view file) {
  const auto names = lookup_array(metadata, "audiocpp.embedded_files.names", GGUF_TYPE_STRING);
  const auto offsets = lookup_array(metadata, "audiocpp.embedded_files.offsets", GGUF_TYPE_UINT64);
  const auto bytes = lookup_array(metadata, "audiocpp.embedded_files.data", GGUF_TYPE_UINT8);
  const auto count = gguf_get_arr_n(metadata, names);
  const auto size = gguf_get_arr_n(metadata, bytes);
  if (!count || gguf_get_arr_n(metadata, offsets) != count + 1) {
    throw std::runtime_error("Pokka Mini GGUF embedded-files table is invalid");
  }

  const auto* range = static_cast<const uint64_t*>(gguf_get_arr_data(metadata, offsets));
  const auto* blob = static_cast<const char*>(gguf_get_arr_data(metadata, bytes));
  for (std::size_t i = 0; i < count; ++i) {
    if (file != gguf_get_arr_str(metadata, names, i)) continue;
    if (range[i] > range[i + 1] || range[i + 1] > size) {
      throw std::runtime_error("Pokka Mini GGUF asset range is invalid: " + std::string(file));
    }
    return {blob + range[i], static_cast<std::size_t>(range[i + 1] - range[i])};
  }
  throw std::runtime_error("Pokka Mini GGUF asset is missing: " + std::string(file));
}

}  // namespace

struct EnglishFrontend::Data {
  explicit Data(const gguf_context* metadata)
      : tokenizer(lookup_string(metadata, "tokenizer.huggingface.json"),
                  lookup_string(metadata, "pokka_mini.frontend.pin_json"),
                  asset(metadata, "frontend/assets/en_us.json"), asset(metadata, "frontend/assets/en_gb.json")),
        pos_data(asset(metadata, "frontend/assets/en_pos.bin")) {}

  EnglishTokens tokenizer;
  std::string pos_data;
  std::once_flag load_pos;
  std::unique_ptr<EnglishPosTagger> pos;
};

EnglishFrontend::EnglishFrontend(const gguf_context* metadata) : data_(std::make_shared<Data>(metadata)) {}

std::vector<int32_t> EnglishFrontend::encode(std::string_view text, std::string_view variety) const {
  const bool american = variety.empty() || variety == "en" || variety == "en-US" || variety == "en-CA" || variety == "en-PH";
  const auto normalized = normalize_english_numbers(clean_english_text(text), american);
  auto parts = split_normalized_english(normalized);
  if (data_->tokenizer.requires_pos(parts, variety)) {
    std::call_once(data_->load_pos, [&] {
      data_->pos = std::make_unique<EnglishPosTagger>(data_->pos_data);
      std::string().swap(data_->pos_data);
    });
    data_->pos->tag(parts);
  }
  return data_->tokenizer.encode(parts, variety);
}

}  // namespace mm_pokka
