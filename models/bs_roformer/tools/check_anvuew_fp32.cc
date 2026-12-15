// Offline structural preflight for the anvuew SDR 12.45 FP32 GGUF export.
// Run against the pinned digest separately to authenticate the tensor contents.
#include <gguf.h>

#include <array>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

void check(const std::filesystem::path& path) {
  constexpr uintmax_t expected_bytes = 204258848;
  if (std::filesystem::file_size(path) != expected_bytes) {
    throw std::runtime_error("unexpected anvuew FP32 file size");
  }

  const std::string filename = path.string();
  std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
      gguf_init_from_file(filename.c_str(), {true, nullptr}), gguf_free);
  if (!gguf || gguf_get_version(gguf.get()) != 3 || gguf_get_n_tensors(gguf.get()) != 702) {
    throw std::runtime_error("expected a GGUF v3 with 702 anvuew tensors");
  }

  const auto key = [&](const char* name, gguf_type type) {
    const auto id = gguf_find_key(gguf.get(), name);
    if (id < 0 || gguf_get_kv_type(gguf.get(), id) != type) {
      throw std::runtime_error(std::string("missing or mistyped metadata: ") + name);
    }
    return id;
  };
  if (std::string_view(gguf_get_val_str(gguf.get(), key("general.architecture", GGUF_TYPE_STRING))) !=
      "bs_roformer") {
    throw std::runtime_error("expected the bs_roformer architecture");
  }

  const auto expect_u32 = [&](const char* name, uint32_t expected) {
    if (gguf_get_val_u32(gguf.get(), key(name, GGUF_TYPE_UINT32)) != expected) {
      throw std::runtime_error(std::string("unexpected metadata value: ") + name);
    }
  };
  expect_u32("general.file_type", 0);
  expect_u32("bs_roformer.dim", 256);
  expect_u32("bs_roformer.depth", 12);
  expect_u32("bs_roformer.num_bands", 62);
  expect_u32("bs_roformer.heads", 8);
  expect_u32("bs_roformer.dim_head", 64);
  expect_u32("bs_roformer.num_stems", 1);
  expect_u32("bs_roformer.sample_rate", 44100);
  expect_u32("bs_roformer.stft_n_fft", 2048);
  expect_u32("bs_roformer.stft_win_length", 2048);
  expect_u32("bs_roformer.stft_hop_length", 512);
  expect_u32("bs_roformer.mask_estimator_depth", 2);
  expect_u32("bs_roformer.time_transformer_depth", 1);
  expect_u32("bs_roformer.freq_transformer_depth", 1);
  expect_u32("bs_roformer.linear_transformer_depth", 0);
  expect_u32("bs_roformer.mlp_expansion_factor", 4);
  expect_u32("bs_roformer.default_chunk_size", 960000);
  expect_u32("bs_roformer.default_num_overlap", 4);

  const auto expect_bool = [&](const char* name, bool expected) {
    if (gguf_get_val_bool(gguf.get(), key(name, GGUF_TYPE_BOOL)) != expected) {
      throw std::runtime_error(std::string("unexpected metadata value: ") + name);
    }
  };
  expect_bool("bs_roformer.stereo", true);
  expect_bool("bs_roformer.stft_normalized", false);
  expect_bool("bs_roformer.zero_dc", true);
  expect_bool("bs_roformer.skip_connection", false);

  const auto band_key = key("bs_roformer.freqs_per_bands", GGUF_TYPE_ARRAY);
  const auto band_type = gguf_get_arr_type(gguf.get(), band_key);
  if (gguf_get_arr_n(gguf.get(), band_key) != 62 ||
      (band_type != GGUF_TYPE_INT32 && band_type != GGUF_TYPE_UINT32)) {
    throw std::runtime_error("expected 62 integer frequency bands");
  }
  const auto* bands = static_cast<const unsigned char*>(gguf_get_arr_data(gguf.get(), band_key));

  const auto tensor = [&](const std::string& name, int64_t width, int64_t height = 1,
                          ggml_type type = GGML_TYPE_F32) {
    const auto id = gguf_find_tensor(gguf.get(), name.c_str());
    if (id < 0 || gguf_get_tensor_type(gguf.get(), id) != type) {
      throw std::runtime_error("missing or mistyped tensor: " + name);
    }
    const auto* dims = gguf_get_tensor_ne(gguf.get(), id);
    if (dims[0] != width || dims[1] != height || dims[2] != 1 || dims[3] != 1) {
      throw std::runtime_error("unexpected tensor shape: " + name);
    }
    const uintmax_t start = gguf_get_data_offset(gguf.get());
    const uintmax_t offset = gguf_get_tensor_offset(gguf.get(), id);
    if (start > expected_bytes || offset > expected_bytes - start ||
        gguf_get_tensor_size(gguf.get(), id) > expected_bytes - start - offset) {
      throw std::runtime_error("tensor extends past the file: " + name);
    }
  };

  tensor("buffer_freq_indices", 2050, 1, GGML_TYPE_I32);
  tensor("buffer_num_bands_per_freq", 1025, 1, GGML_TYPE_I32);
  tensor("buffer_num_freqs_per_band", 62, 1, GGML_TYPE_I32);
  tensor("final_norm.weight", 256);
  for (int layer = 0; layer < 12; ++layer) {
    for (int axis = 0; axis < 2; ++axis) {
      tensor("layers_" + std::to_string(layer) + "_" + std::to_string(axis) +
                 "_layers_0_0_rotary_embed_freqs", 32);
      const std::string prefix = "blk." + std::to_string(layer) + (axis == 0 ? ".time_" : ".freq_");
      tensor(prefix + "attn_norm.weight", 256);
      tensor(prefix + "attn_qkv.weight", 256, 1536);
      tensor(prefix + "attn_gate.weight", 256, 8);
      tensor(prefix + "attn_gate.bias", 8);
      tensor(prefix + "attn_out.weight", 512, 256);
      tensor(prefix + "ff_norm.weight", 256);
      tensor(prefix + "ff_in.weight", 256, 1024);
      tensor(prefix + "ff_in.bias", 1024);
      tensor(prefix + "ff_out.weight", 1024, 256);
      tensor(prefix + "ff_out.bias", 256);
    }
  }
  constexpr std::array<int, 7> band_widths{2, 4, 12, 24, 48, 128, 129};
  constexpr std::array<int, 7> band_counts{24, 12, 8, 8, 8, 1, 1};
  int band = 0;
  for (size_t group = 0; group < band_widths.size(); ++group) {
    const int width = band_widths[group];
    for (int i = 0; i < band_counts[group]; ++i, ++band) {
      uint32_t stored_width;
      std::memcpy(&stored_width, bands + band * sizeof(stored_width), sizeof(stored_width));
      if (stored_width != static_cast<uint32_t>(width)) {
        throw std::runtime_error("unexpected frequency band width");
      }
      const std::string index = std::to_string(band);
      const std::string split = "band_split." + index;
      tensor(split + ".norm.weight", 4 * width);
      tensor(split + ".linear.weight", 4 * width, 256);
      tensor(split + ".linear.bias", 256);
      const std::string mask = "mask_est.0.freq." + index + ".mlp.";
      tensor(mask + "0.weight", 256, 1024);
      tensor(mask + "0.bias", 1024);
      tensor(mask + "2.weight", 1024, 8 * width);
      tensor(mask + "2.bias", 8 * width);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: check_anvuew_fp32 MODEL.gguf\n";
    return 2;
  }
  try {
    check(argv[1]);
    std::cout << "anvuew FP32 GGUF structure verified\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
