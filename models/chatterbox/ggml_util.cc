// GGUF loading, graph running and the layers shared by the parts of the model.
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "model.h"

namespace mm_chatterbox {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("Chatterbox: " + what); }

}  // namespace

Pack::Pack(const std::filesystem::path& path, ggml_backend_t backend) {
  if (!std::filesystem::is_regular_file(path)) fail("cannot open " + path.string());
  file_ = std::make_unique<mm_cohere_asr::PackFile>(path);
  const auto read = [](void* source, void* output, uint64_t offset, size_t length) {
    return static_cast<const mm_cohere_asr::PackFile*>(source)->read(offset, output, length);
  };
  gguf_ = gguf_init_from_callback(read, file_.get(), 1 << 20, file_->size(), {true, &ctx_});
  if (!gguf_) fail("not a GGUF file: " + path.string());
  if (string("general.architecture") != "chatterbox") fail("not a chatterbox pack");
  std::vector<mm_cohere_asr::PackTensor> placed;
  const uint64_t data = gguf_get_data_offset(gguf_);
  for (int64_t i = 0; i < gguf_get_n_tensors(gguf_); ++i)
    placed.push_back({ggml_get_tensor(ctx_, gguf_get_tensor_name(gguf_, i)), data + gguf_get_tensor_offset(gguf_, i)});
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
  std::vector<float> out(static_cast<size_t>(ggml_nelements(t)));
  if (t->type == GGML_TYPE_F32) {
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    return out;
  }
  std::vector<uint8_t> raw(ggml_nbytes(t));
  ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
  const auto* traits = ggml_get_type_traits(t->type);
  if (!traits->to_float) fail("cannot read " + name);
  traits->to_float(raw.data(), out.data(), ggml_nelements(t));
  return out;
}

std::vector<int32_t> Pack::i32(const std::string& name) const {
  ggml_tensor* t = at(name);
  if (t->type != GGML_TYPE_I32) fail(name + " is not I32");
  std::vector<int32_t> out(static_cast<size_t>(ggml_nelements(t)));
  ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
  return out;
}

std::vector<std::string> Pack::strings(const char* key) const {
  std::vector<std::string> out;
  const auto id = gguf_find_key(gguf_, key);
  if (id < 0) return out;
  for (size_t i = 0; i < gguf_get_arr_n(gguf_, id); ++i) out.emplace_back(gguf_get_arr_str(gguf_, id, i));
  return out;
}

std::vector<int32_t> Pack::ints(const char* key) const {
  const auto id = gguf_find_key(gguf_, key);
  if (id < 0) return {};
  if (gguf_get_arr_type(gguf_, id) != GGUF_TYPE_INT32) fail(std::string(key) + " is not an int32 array");
  const auto* data = static_cast<const int32_t*>(gguf_get_arr_data(gguf_, id));
  return {data, data + gguf_get_arr_n(gguf_, id)};
}

std::string Pack::string(const char* key) const {
  const auto id = gguf_find_key(gguf_, key);
  return id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_STRING ? std::string() : gguf_get_val_str(gguf_, id);
}

Graph::Graph(ggml_backend_t backend, size_t nodes)
    : backend_(backend), nodes_(nodes), allocator_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))) {}

Graph::~Graph() {
  if (ctx_) ggml_free(ctx_);
  if (allocator_) ggml_gallocr_free(allocator_);
}

ggml_context* Graph::begin() {
  if (ctx_) ggml_free(ctx_);
  inputs_.clear();
  outputs_.clear();
  kept_.clear();
  const size_t bytes = nodes_ * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes_, false);
  if (!memory_) memory_ = std::make_unique<uint8_t[]>(bytes);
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

ggml_tensor* Net::product(ggml_tensor* weight, ggml_tensor* x) const {
  if (!fold_batch || x->ne[2] == 1 || x->ne[3] != 1 || !ggml_is_contiguous(x)) return ggml_mul_mat(c, weight, x);
  ggml_tensor* y = ggml_mul_mat(c, weight, ggml_reshape_2d(c, x, x->ne[0], x->ne[1] * x->ne[2]));
  return ggml_reshape_3d(c, y, y->ne[0], x->ne[1], x->ne[2]);
}

ggml_tensor* Net::linear(ggml_tensor* x, const std::string& name) const {
  ggml_tensor* y = product(w(name + ".weight"), x);
  ggml_tensor* bias = pack.find(name + ".bias");
  return bias ? ggml_add(c, y, bias) : y;
}

ggml_tensor* Net::layer_norm(ggml_tensor* x, const std::string& name, float eps) const {
  return ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), w(name + ".weight")), w(name + ".bias"));
}

ggml_tensor* Net::conv(ggml_tensor* x, const std::string& name, int left, int right, int stride, int dilation) const {
  ggml_tensor* weight = w(name + ".weight");
  const int taps = weight->ne[2] > 1 ? static_cast<int>(weight->ne[2]) : 1;
  if (left || right) x = ggml_pad_ext(c, x, 0, 0, left, right, 0, 0, 0, 0);
  const int64_t frames = (x->ne[1] - static_cast<int64_t>(dilation) * (taps - 1) - 1) / stride + 1;
  ggml_tensor* sum = nullptr;
  for (int k = 0; k < taps; ++k) {
    ggml_tensor* in = ggml_view_3d(c, x, x->ne[0], frames, x->ne[2], x->nb[1] * stride, x->nb[2],
                                   static_cast<size_t>(k) * dilation * x->nb[1]);
    // the matrix product reads contiguous rows: strided views, and batches with rows cut off, are copied
    if (stride > 1 || (x->ne[2] > 1 && !ggml_is_contiguous(in))) in = ggml_cont(c, in);
    ggml_tensor* tap = ggml_view_2d(c, weight, weight->ne[0], weight->ne[1], weight->nb[1],
                                    static_cast<size_t>(k) * weight->nb[2]);
    ggml_tensor* term = product(tap, in);
    sum = sum ? ggml_add(c, sum, term) : term;
  }
  ggml_tensor* bias = pack.find(name + ".bias");
  return bias ? ggml_add(c, sum, bias) : sum;
}

ggml_tensor* Net::f32(ggml_tensor* t) const { return t->type == GGML_TYPE_F32 ? t : ggml_cast(c, t, GGML_TYPE_F32); }

ggml_tensor* Net::rows(ggml_tensor* table, ggml_tensor* ids) const { return f32(ggml_get_rows(c, table, ids)); }

ggml_tensor* Net::attention(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, int heads, float scale,
                            bool exact) const {
  const int64_t dim = q->ne[0] / heads, batch = q->ne[2];
  const auto split = [&](ggml_tensor* x) {  // [dim, t, heads * batch]
    const int64_t t = x->ne[1];
    x = ggml_reshape_4d(c, ggml_cont(c, x), dim, heads, t, batch);
    x = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
    return ggml_reshape_3d(c, x, dim, t, heads * batch);
  };
  ggml_tensor* out = ggml_flash_attn_ext(c, split(q), split(k), split(v), nullptr, scale, 0.0f, 0.0f);
  if (exact) {  // no half precision inside the kernel: keys and values stay F32, sums accumulate in F32
    ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_prec_set_src(out, GGML_PREC_F32, 1);
    ggml_prec_set_src(out, GGML_PREC_F32, 2);
  }
  const int64_t t = q->ne[1];  // out is [dim, heads * batch, t]
  if (batch == 1) return ggml_reshape_2d(c, out, dim * heads, t);
  out = ggml_reshape_3d(c, out, dim * heads, batch, t);
  return ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3));
}

}  // namespace mm_chatterbox
