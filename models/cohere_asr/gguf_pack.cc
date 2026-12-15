#include "gguf_pack.h"

#include <ggml-cpu.h>
#include <gguf.h>

#include <algorithm>
#include <nlohmann/json.hpp>

#include <fstream>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace mm_cohere_asr {
namespace {

using Json = nlohmann::json;

size_t read_at(void* source, void* output, uint64_t offset, size_t length) {
  auto& file = *static_cast<std::ifstream*>(source);
  file.seekg(static_cast<std::streamoff>(offset));
  file.read(static_cast<char*>(output), static_cast<std::streamsize>(length));
  return static_cast<size_t>(file.gcount());
}

int64_t key(const gguf_context* gguf, const char* name, gguf_type type) {
  const auto id = gguf_find_key(gguf, name);
  if (id < 0 || gguf_get_kv_type(gguf, id) != type) {
    throw std::runtime_error(std::string("invalid Cohere GGUF metadata: ") + name);
  }
  return id;
}

const char* string_value(const gguf_context* gguf, const char* name) {
  return gguf_get_val_str(gguf, key(gguf, name, GGUF_TYPE_STRING));
}

int dimension(const Json& config, const char* name, int maximum) {
  const auto& value = config.at(name);
  if (!value.is_number_integer() || value < 1 || value > maximum) {
    throw std::runtime_error(std::string("invalid Cohere dimension: ") + name);
  }
  return value.get<int>();
}
}  // namespace

DecoderEmbedding load_decoder_embedding(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto length = file.tellg();
  if (length < 0) throw std::runtime_error("cannot open Cohere GGUF");
  std::unique_ptr<gguf_context, decltype(&gguf_free)> pack(
      gguf_init_from_callback(read_at, &file, 1 << 20, static_cast<uint64_t>(length),
                              {true, nullptr}),
      gguf_free);
  const auto* gguf = pack.get();
  if (!gguf || gguf_get_version(gguf) != 3 || gguf_get_alignment(gguf) != 32) {
    throw std::runtime_error("invalid Cohere GGUF container");
  }
  if (std::string_view(string_value(gguf, "general.architecture")) != "cohere_asr_v2" ||
      std::string_view(string_value(gguf, "cohere_asr_v2.converter_version")) != "1") {
    throw std::runtime_error("unsupported Cohere GGUF architecture or converter version");
  }

  DecoderEmbedding result{};
  result.residual_stream_scale = gguf_get_val_u32(
      gguf, key(gguf, "cohere_asr_v2.residual_stream_scale", GGUF_TYPE_UINT32));
  const auto config = Json::parse(string_value(gguf, "cohere_asr_v2.config"));
  const auto& decoder = config.at("decoder_config");
  result.hidden_size = dimension(decoder, "hidden_size", 1024);
  result.vocab_size = dimension(decoder, "vocab_size", 16384);
  const auto& ff_scale = config.at("encoder_config").at("feed_forward_residual_scale");
  if (result.residual_stream_scale != 64 || !ff_scale.is_number() || ff_scale != 0.5) {
    throw std::runtime_error("unsupported Cohere residual scale");
  }
  result.feed_forward_residual_scale = ff_scale.get<double>();

  result.tokenizer_json = string_value(gguf, "tokenizer.huggingface.json");
  const auto tokenizer = Json::parse(result.tokenizer_json);
  const auto& model = tokenizer.at("model");
  const auto& vocab = model.at("vocab");
  if (model.at("type") != "BPE" || !vocab.is_object() ||
      vocab.size() != static_cast<size_t>(result.vocab_size)) {
    throw std::runtime_error("incompatible Cohere tokenizer vocabulary");
  }
  std::vector<bool> used(result.vocab_size);
  for (const auto& id : vocab) {
    if (!id.is_number_integer() || id < 0 || id >= result.vocab_size || used[id.get<int>()]) {
      throw std::runtime_error("invalid Cohere tokenizer id");
    }
    used[id.get<int>()] = true;
  }
  for (const auto& [name, token] : {std::pair{"pad_token_id", "<pad>"},
                                    {"bos_token_id", "<|startoftranscript|>"},
                                    {"eos_token_id", "<|endoftext|>"},
                                    {"decoder_start_token_id", "\u2581"}}) {
    const auto& id = config.at(name);
    if (!id.is_number_integer() || id != vocab.at(token)) {
      throw std::runtime_error("Cohere tokenizer special token mismatch");
    }
  }

  const auto tensor = gguf_find_tensor(gguf, "transf_decoder._decoder.embedding.token_embedding.weight");
  if (tensor < 0 || gguf_get_tensor_type(gguf, tensor) != GGML_TYPE_BF16) {
    throw std::runtime_error("missing Cohere BF16 decoder embedding");
  }
  const auto* shape = gguf_get_tensor_ne(gguf, tensor);
  if (shape[0] != result.hidden_size || shape[1] != result.vocab_size ||
      shape[2] != 1 || shape[3] != 1) {
    throw std::runtime_error("invalid Cohere decoder embedding shape");
  }
  const uint64_t file_size = static_cast<uint64_t>(length);
  const auto start = gguf_get_data_offset(gguf);
  const auto last = gguf_get_n_tensors(gguf) - 1;
  const auto last_offset = gguf_get_tensor_offset(gguf, last);
  const auto last_size = gguf_get_tensor_size(gguf, last);
  const auto padding = (32 - last_size % 32) % 32;
  // gguf checks that tensor offsets are contiguous and aligned.
  if (start > file_size || last_offset > file_size - start ||
      last_size > file_size - start - last_offset ||
      padding != file_size - start - last_offset - last_size) {
    throw std::runtime_error("invalid Cohere GGUF payload length");
  }
  result.bf16.resize(static_cast<size_t>(result.hidden_size) * result.vocab_size);
  const auto bytes = gguf_get_tensor_size(gguf, tensor);
  if (read_at(&file, result.bf16.data(), start + gguf_get_tensor_offset(gguf, tensor), bytes) != bytes) {
    throw std::runtime_error("cannot read Cohere decoder embedding");
  }
  return result;
}

std::vector<float> lookup_decoder_embedding(const DecoderEmbedding& embedding, std::span<const int32_t> tokens) {
  if (tokens.empty() || tokens.size() > 4096 ||
      std::any_of(tokens.begin(), tokens.end(), [&](int32_t token) {
        return token < 0 || token >= embedding.vocab_size;
      })) {
    throw std::invalid_argument("invalid Cohere decoder token sequence");
  }
  std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
      ggml_init({3 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4, false), nullptr, true}), ggml_free);
  if (!ctx) throw std::bad_alloc();

  auto* table = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, embedding.hidden_size, embedding.vocab_size);
  table->data = const_cast<uint16_t*>(embedding.bf16.data());
  auto* indices = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, static_cast<int64_t>(tokens.size()));
  indices->data = const_cast<int32_t*>(tokens.data());
  auto* rows = ggml_get_rows(ctx.get(), table, indices);
  std::vector<float> output(ggml_nelements(rows));
  rows->data = output.data();
  auto* graph = ggml_new_graph_custom(ctx.get(), 4, false);
  ggml_build_forward_expand(graph, rows);
  auto plan = ggml_graph_plan(graph, 1, nullptr);
  std::vector<uint8_t> scratch(plan.work_size);
  plan.work_data = scratch.data();
  if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
    throw std::runtime_error("Cohere decoder embedding lookup failed");
  }
  return output;
}

}  // namespace mm_cohere_asr
