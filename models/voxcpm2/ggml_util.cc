// GGUF loading, graph running and persistent state on the shared ggml.
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "model.h"

namespace mm_voxcpm2 {
namespace {

constexpr size_t kNodes = 16384;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("VoxCPM2: " + what); }

}  // namespace

Pack::Pack(const std::filesystem::path& path, const char* arch, ggml_backend_t backend) {
  if (!std::filesystem::is_regular_file(path)) fail("cannot open " + path.string());
  file_ = std::make_unique<mm_cohere_asr::PackFile>(path);
  const auto read = [](void* source, void* output, uint64_t offset, size_t length) {
    return static_cast<const mm_cohere_asr::PackFile*>(source)->read(offset, output, length);
  };
  gguf_ = gguf_init_from_callback(read, file_.get(), 1 << 20, file_->size(), {true, &ctx_});
  if (!gguf_) fail("not a GGUF file: " + path.string());
  const auto key = gguf_find_key(gguf_, "general.architecture");
  if (key < 0 || std::strcmp(gguf_get_val_str(gguf_, key), arch)) fail("not a " + std::string(arch) + " pack");
  std::vector<mm_cohere_asr::PackTensor> placed;
  const uint64_t data = gguf_get_data_offset(gguf_);
  for (int64_t i = 0; i < gguf_get_n_tensors(gguf_); ++i) {
    placed.push_back({ggml_get_tensor(ctx_, gguf_get_tensor_name(gguf_, i)), data + gguf_get_tensor_offset(gguf_, i)});
  }
  std::sort(placed.begin(), placed.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
  buffer_ = mm_cohere_asr::place_weights(*file_, placed, ctx_, backend);
  ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
}

Pack::~Pack() {
  if (buffer_) ggml_backend_buffer_free(buffer_);
  if (gguf_) gguf_free(gguf_);
  if (ctx_) ggml_free(ctx_);
}

ggml_tensor* Pack::at(const std::string& name) const {
  ggml_tensor* t = find(name);
  if (!t) fail("the pack has no tensor " + name);
  return t;
}

std::vector<float> Pack::f32(const std::string& name) const {
  ggml_tensor* t = at(name);
  std::vector<uint8_t> raw(ggml_nbytes(t));
  ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
  std::vector<float> out(static_cast<size_t>(ggml_nelements(t)));
  if (t->type == GGML_TYPE_F32) {
    std::memcpy(out.data(), raw.data(), raw.size());
  } else {
    const auto* traits = ggml_get_type_traits(t->type);
    if (!traits->to_float) fail("cannot read " + name);
    traits->to_float(raw.data(), out.data(), ggml_nelements(t));
  }
  return out;
}

std::vector<int32_t> Pack::ints(const char* key) const {
  const auto id = gguf_find_key(gguf_, key);
  if (id < 0 || gguf_get_arr_type(gguf_, id) != GGUF_TYPE_INT32) fail(std::string("the pack has no int list ") + key);
  const auto* data = static_cast<const int32_t*>(gguf_get_arr_data(gguf_, id));
  return {data, data + gguf_get_arr_n(gguf_, id)};
}

std::vector<std::string> Pack::strings(const char* key) const {
  std::vector<std::string> out;
  const auto id = gguf_find_key(gguf_, key);
  if (id < 0) return out;
  for (size_t i = 0; i < gguf_get_arr_n(gguf_, id); ++i) out.emplace_back(gguf_get_arr_str(gguf_, id, i));
  return out;
}

Graph::Graph(ggml_backend_t backend)
    : backend_(backend), allocator_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))) {}

Graph::~Graph() {
  if (ctx_) ggml_free(ctx_);
  if (allocator_) ggml_gallocr_free(allocator_);
}

ggml_context* Graph::begin(size_t nodes) {
  if (ctx_) ggml_free(ctx_);
  inputs_.clear();
  outputs_.clear();
  kept_.clear();
  nodes_ = std::max(kNodes, nodes);
  const size_t bytes = nodes_ * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes_, false);
  if (bytes > bytes_) {
    memory_ = std::make_unique<uint8_t[]>(bytes);
    bytes_ = bytes;
  }
  ctx_ = ggml_init({bytes, memory_.get(), true});
  return ctx_;
}

ggml_tensor* Graph::input(ggml_type type, std::initializer_list<int64_t> shape, const void* data) {
  int64_t ne[4] = {1, 1, 1, 1};
  int dims = 0;
  for (int64_t n : shape) ne[dims++] = n;
  ggml_tensor* t = ggml_new_tensor(ctx_, type, dims, ne);
  ggml_set_input(t);
  inputs_.emplace_back(t, data);
  return t;
}

void Graph::output(ggml_tensor* tensor, std::vector<float>* into) {
  ggml_set_output(tensor);
  outputs_.emplace_back(tensor, into);
}

void Graph::keep(ggml_tensor* tensor) { kept_.push_back(tensor); }

void Graph::build() {
  graph_ = ggml_new_graph_custom(ctx_, nodes_, false);
  for (ggml_tensor* t : kept_) ggml_build_forward_expand(graph_, t);
  for (auto& [t, unused] : outputs_) ggml_build_forward_expand(graph_, t);
  if (!ggml_gallocr_alloc_graph(allocator_, graph_)) {
    ggml_gallocr_free(allocator_);  // a failed reserve would be reused: start over
    allocator_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    throw std::bad_alloc();
  }
}

void Graph::compute() {
  for (auto& [t, data] : inputs_) ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
  if (ggml_backend_graph_compute(backend_, graph_) != GGML_STATUS_SUCCESS) fail("the graph did not run");
  for (auto& [t, into] : outputs_) {
    into->resize(static_cast<size_t>(ggml_nelements(t)));
    ggml_backend_tensor_get(t, into->data(), 0, ggml_nbytes(t));
  }
}

State::State(ggml_backend_t backend) : backend_(backend) {
  ctx_ = ggml_init({4096 * ggml_tensor_overhead(), nullptr, true});
}

State::~State() {
  if (buffer_) ggml_backend_buffer_free(buffer_);
  ggml_free(ctx_);
}

ggml_tensor* State::add(ggml_type type, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
  return ggml_new_tensor_4d(ctx_, type, n0, n1, n2, n3);
}

void State::allocate() {
  buffer_ = ggml_backend_alloc_ctx_tensors(ctx_, backend_);
  if (!buffer_) throw std::bad_alloc();
  ggml_backend_buffer_clear(buffer_, 0);
}

}  // namespace mm_voxcpm2
