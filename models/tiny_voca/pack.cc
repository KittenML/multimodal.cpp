#include "pack.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace mm_tiny_voca {
namespace {

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error("tiny-voca: " + message);
}

size_t read_at(void* source, void* output, uint64_t offset, size_t length) {
  return static_cast<mm_cohere_asr::PackFile*>(source)->read(offset, output, length);
}

std::string gguf_text(const gguf_context* gguf, const char* name) {
  const int64_t id = gguf_find_key(gguf, name);
  if (id < 0 || gguf_get_kv_type(gguf, id) != GGUF_TYPE_STRING) {
    fail(std::string("missing or non-string metadata ") + name);
  }
  return gguf_get_val_str(gguf, id);
}

}  // namespace

Pack::Pack(const std::filesystem::path& path, ggml_backend_t backend) {
  if (!backend) fail("missing backend");
  file_ = std::make_unique<mm_cohere_asr::PackFile>(path);
  try {
    gguf_ = gguf_init_from_callback(read_at, file_.get(), 1 << 20, file_->size(), {true, &ctx_});
    if (!gguf_) fail("invalid GGUF pack");
    if (gguf_get_version(gguf_) != 3 || gguf_get_alignment(gguf_) != 32) {
      fail("unsupported GGUF version or alignment");
    }
    if (gguf_text(gguf_, "general.architecture") != "tiny-voca") {
      fail("unsupported architecture");
    }
    if (gguf_text(gguf_, "tiny-voca.checkpoint.sha256") != checkpoint_sha256) {
      fail("checkpoint digest does not match the pinned publisher checkpoint");
    }
    if (gguf_text(gguf_, "tiny-voca.source_revision") != source_revision ||
        gguf_text(gguf_, "tiny-voca.publisher_revision") != "e9965de36e9e869b2b25746736dfbfbc4cf47a79" ||
        gguf_text(gguf_, "tiny-voca.dizione_revision") != "8cd889e4de7be6bd1dd2e6891344a0729fa14dd4") {
      fail("publisher or Dizione revision does not match the pinned frontend");
    }
    const int64_t rate_key = gguf_find_key(gguf_, "tiny-voca.sampling_rate");
    if (rate_key < 0 || gguf_get_kv_type(gguf_, rate_key) != GGUF_TYPE_UINT32 ||
        gguf_get_val_u32(gguf_, rate_key) != 24000) {
      fail("invalid sampling rate metadata");
    }
    sampling_rate_ = gguf_get_val_u32(gguf_, rate_key);

    if (!ctx_) fail("cannot create tensor context");
    const uint64_t data = gguf_get_data_offset(gguf_);
    const uint64_t file_size = file_->size();
    if (data > file_size) fail("GGUF tensor data offset is outside the file");
    size_t model_count = 0;
    size_t g2p_count = 0;
    std::vector<mm_cohere_asr::PackTensor> tensors;
    tensors.reserve(gguf_get_n_tensors(gguf_));
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf_); ++i) {
      const char* name = gguf_get_tensor_name(gguf_, i);
      if (!name || gguf_get_tensor_type(gguf_, i) != GGML_TYPE_F32) {
        fail("pack contains a non-F32 or unnamed tensor");
      }
      const uint64_t relative = gguf_get_tensor_offset(gguf_, i);
      const uint64_t bytes = gguf_get_tensor_size(gguf_, i);
      if (relative > file_size - data || bytes > file_size - data - relative) {
        fail(std::string("tensor payload is outside the file: ") + name);
      }
      const std::string_view key(name);
      if (key.starts_with("model.") && key.size() > 6) {
        ++model_count;
      } else if (key.starts_with("g2p.") && key.size() > 4) {
        ++g2p_count;
      } else {
        fail(std::string("unexpected tensor namespace: ") + name);
      }
      ggml_tensor* tensor = ggml_get_tensor(ctx_, name);
      if (!tensor || tensor->type != GGML_TYPE_F32) fail(std::string("cannot resolve tensor: ") + name);
      tensors.push_back({tensor, data + relative});
    }
    if (model_count != 184 || g2p_count != 20) fail("unexpected model or g2p tensor census");
    std::sort(tensors.begin(), tensors.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
    buffer_ = mm_cohere_asr::place_weights(*file_, tensors, ctx_, backend);
    if (!buffer_) fail("cannot place tensor weights");
    ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  } catch (...) {
    if (buffer_) ggml_backend_buffer_free(buffer_);
    if (gguf_) gguf_free(gguf_);
    if (ctx_) ggml_free(ctx_);
    buffer_ = nullptr;
    gguf_ = nullptr;
    ctx_ = nullptr;
    throw;
  }
}

Pack::~Pack() {
  if (buffer_) ggml_backend_buffer_free(buffer_);
  if (gguf_) gguf_free(gguf_);
  if (ctx_) ggml_free(ctx_);
}

ggml_tensor* Pack::find_f32(const std::string& name) const {
  ggml_tensor* tensor = ggml_get_tensor(ctx_, name.c_str());
  return tensor && tensor->type == GGML_TYPE_F32 ? tensor : nullptr;
}

ggml_tensor* Pack::find_model(const std::string& publisher_key) const {
  return find_f32("model." + publisher_key);
}

ggml_tensor* Pack::find_g2p(const std::string& publisher_key) const {
  return find_f32("g2p." + publisher_key);
}

ggml_tensor* Pack::model(const std::string& publisher_key) const {
  ggml_tensor* tensor = find_model(publisher_key);
  if (!tensor) fail("missing F32 model tensor " + publisher_key);
  return tensor;
}

ggml_tensor* Pack::g2p(const std::string& publisher_key) const {
  ggml_tensor* tensor = find_g2p(publisher_key);
  if (!tensor) fail("missing F32 g2p tensor " + publisher_key);
  return tensor;
}

std::string Pack::text(const char* key) const { return gguf_text(gguf_, key); }

std::string Pack::dizione_table(std::string_view name) const {
  return text((std::string("tiny-voca.dizione.table.") + std::string(name)).c_str());
}

}  // namespace mm_tiny_voca
