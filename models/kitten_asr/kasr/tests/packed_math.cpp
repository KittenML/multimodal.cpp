// Independent fixtures for the published Kitten ASR weight layouts.
// Run on the assigned device using the patched ggml, not a generated mock kernel.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int width = 256;
constexpr int rows = 2;
constexpr int requests = 2;
constexpr int cq_group = 128;
constexpr int affine_group = 32;
constexpr float norm = 0.08838834764831844f;
constexpr std::array<float, 4> book2 = {
    -0.13350331783294678f, -0.04002048075199127f, 0.04002048075199127f, 0.13350331783294678f,
};
constexpr std::array<float, 16> book4 = {
    -0.24152909219264984f, -0.18287703394889832f, -0.14301645755767822f, -0.11103621125221252f,
    -0.0832919329404831f, -0.05804986134171486f, -0.03429895639419556f, -0.01134862657636404f,
     0.01134862657636404f, 0.03429895639419556f, 0.05804986134171486f, 0.0832919329404831f,
     0.11103621125221252f, 0.14301645755767822f, 0.18287703394889832f, 0.24152909219264984f,
};

struct TestFormat {
    ggml_type type;
    int bits;
    bool codebook;
};

int code_at(int row, int col, int bits) {
    return (row*19 + col*5 + col/3 + col*col/13) & ((1 << bits) - 1);
}

float parity_sign(unsigned index) {
    bool odd = false;
    for (; index != 0; index >>= 1) {
        odd ^= (index & 1) != 0;
    }
    return odd ? -1.0f : 1.0f;
}

void put_half(uint8_t *p, float x) {
    const ggml_fp16_t h = ggml_fp32_to_fp16(x);
    p[0] = static_cast<uint8_t>(h);
    p[1] = static_cast<uint8_t>(h >> 8);
}

void make_weights(const TestFormat & format, uint8_t * packed, float * expected, size_t row_bytes) {
    const int group = format.codebook ? cq_group : affine_group;
    const size_t block_bytes = (format.codebook ? 2 : 4) + group*format.bits/8;
    for (int row = 0; row < rows; ++row) {
        for (int base = 0; base < width; base += group) {
            auto * block = packed + row*row_bytes + base/group*block_bytes;
            const float scale = (row + (base/group)%2 + 1) * 0.125f;
            put_half(block, scale);
            if (format.codebook) {
                // Generate a publisher MSB-first stream, independent of GGML's implementation.
                const int per_byte = 8/format.bits;
                for (int j = 0; j < group; j += per_byte) {
                    uint8_t byte = 0;
                    for (int t = 0; t < per_byte; ++t) {
                        byte = static_cast<uint8_t>((byte << format.bits) | code_at(row, base+j+t, format.bits));
                    }
                    block[2 + j/per_byte] = byte;
                }
                // Independent explicit Hadamard matrix, not the butterfly kernel under test.
                for (int j = 0; j < group; ++j) {
                    double sum = 0;
                    for (int t = 0; t < group; ++t) {
                        const int code = code_at(row, base+t, format.bits);
                        const float center = format.bits == 2 ? book2[code] : book4[code];
                        sum += parity_sign(j & t) * static_cast<double>(center*scale);
                    }
                    expected[row*width + base+j] = static_cast<float>(sum*norm);
                }
            } else {
                const float zero = (format.bits == 8 ? 128.0f : 7.0f) + 0.5f*row;
                put_half(block+2, zero);
                for (int j = 0; j < group; ++j) {
                    const int code = code_at(row, base+j, format.bits);
                    if (format.bits == 8) {
                        block[4+j] = static_cast<uint8_t>(code ^ 128);
                    } else if (j < group/2) {
                        block[4+j] = static_cast<uint8_t>(code | (code_at(row, base+j+group/2, 4) << 4));
                    }
                    expected[row*width + base+j] = (code - zero)*scale;
                }
            }
        }
    }
}

bool close(float actual, float expected, float atol, float rtol) {
    return std::isfinite(actual) && std::abs(actual - expected) <= atol + rtol*std::abs(expected);
}

bool compare(const float * actual, const float * expected, size_t count, float atol, float rtol) {
    bool ok = true;
    for (size_t i = 0; i < count; ++i) {
        if (!close(actual[i], expected[i], atol, rtol)) {
            if (ok) {
                std::fprintf(stderr, "mismatch at %zu actual=%g expected=%g\n", i, actual[i], expected[i]);
            }
            ok = false;
        }
    }
    return ok;
}

bool run_matmul(ggml_context * ctx, ggml_tensor * weights, const float * expected,
                const float * activations, ggml_type activation_type, const char * label, int columns, int threads) {
    auto * x = ggml_new_tensor_2d(ctx, activation_type, width, columns);
    if (activation_type == GGML_TYPE_F32) {
        std::memcpy(x->data, activations, width*columns*sizeof(float));
    } else {
        ggml_fp32_to_fp16_row(activations, static_cast<ggml_fp16_t *>(x->data), width*columns);
    }
    auto * output = ggml_mul_mat(ctx, weights, x);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    const auto start = std::chrono::steady_clock::now();
    const auto status = ggml_graph_compute_with_ctx(ctx, graph, threads);
    const auto stop = std::chrono::steady_clock::now();
    const auto millis = std::chrono::duration<double, std::milli>(stop-start).count();
    std::vector<float> reference(rows*columns);
    for (int request = 0; request < columns; ++request) {
        for (int row = 0; row < rows; ++row) {
            double sum = 0;
            for (int j = 0; j < width; ++j) {
                sum += static_cast<double>(expected[row*width+j]) * activations[request*width+j];
            }
            reference[request*rows+row] = static_cast<float>(sum);
        }
    }
    if (status != GGML_STATUS_SUCCESS) {
        std::printf("%s matmul type=%s columns=%d threads=%d quality=NOT_RUN elapsed_ms=%.4f graph_status=%d\n",
                    label, ggml_type_name(activation_type), columns, threads, millis, static_cast<int>(status));
        return false;
    }
    // Inputs are exactly representable in F16 and in each Q8_1 activation block.
    const bool ok = compare(ggml_get_data_f32(output), reference.data(), reference.size(), 0.001f, 0.0001f);
    std::printf("%s matmul type=%s columns=%d threads=%d quality=%s elapsed_ms=%.4f\n", label, ggml_type_name(activation_type), columns, threads, ok ? "PASS" : "FAIL", millis);
    return ok;
}

bool run_format(const TestFormat & format) {
    ggml_init_params params = {8u*1024u*1024u, nullptr, false};
    auto * ctx = ggml_init(params);
    const char * label = ggml_type_name(format.type);
    if (!ctx) {
        std::printf("%s NOT RUN: ggml_init failed\n", label);
        return false;
    }
    auto * weights = ggml_new_tensor_2d(ctx, format.type, width, rows);
    const size_t row_bytes = ggml_row_size(format.type, width);
    std::vector<float> expected(width*rows);
    make_weights(format, static_cast<uint8_t *>(weights->data), expected.data(), row_bytes);
    bool ok = ggml_validate_row_data(format.type, weights->data, ggml_nbytes(weights));
    auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    ggml_set_i32_1d(ids, 0, 1);
    ggml_set_i32_1d(ids, 1, 0);
    auto * output = ggml_get_rows(ctx, weights, ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    const auto start = std::chrono::steady_clock::now();
    const auto status = ggml_graph_compute_with_ctx(ctx, graph, 2);
    const auto stop = std::chrono::steady_clock::now();
    const auto millis = std::chrono::duration<double, std::milli>(stop-start).count();
    const float * actual = ggml_get_data_f32(output);
    const bool rows_ok = status == GGML_STATUS_SUCCESS &&
        compare(actual, expected.data()+width, width, 0.00001f, 0.00001f) &&
        compare(actual+width, expected.data(), width, 0.00001f, 0.00001f);
    std::printf("%s get_rows quality=%s elapsed_ms=%.4f graph_status=%d\n",
                label, rows_ok ? "PASS" : "FAIL", millis, static_cast<int>(status));
    ok = rows_ok && ok;
    std::array<float, width*(requests+1)> activations{};
    for (int request = 0; request < requests+1; ++request) {
        for (int i = 0; i < width; ++i) {
            const int pos = i % affine_group;
            const int magnitude = (pos < 2) ? (pos == 0 ? 127 : 120) : (i/2 + request*11)%100;
            activations[request*width+i] = ((pos%2 == 0 ? 1 : -1) * magnitude) / 128.0f;
        }
    }
    bool matmul_ok = run_matmul(ctx, weights, expected.data(), activations.data(), GGML_TYPE_F32, label, requests, 2);
    ok = matmul_ok && ok;
    if (format.codebook) {
        matmul_ok = run_matmul(ctx, weights, expected.data(), activations.data(), GGML_TYPE_F16, label, requests, 2);
        ok = matmul_ok && ok;
        matmul_ok = run_matmul(ctx, weights, expected.data(), activations.data(), GGML_TYPE_F16, label, requests, 1);
        ok = matmul_ok && ok;
    }
    // With one worker the 2x2 graph reaches ggml's two-row dot dispatch on
    // supported CPUs. An odd activation count selects the single-dot path.
    matmul_ok = run_matmul(ctx, weights, expected.data(), activations.data(), GGML_TYPE_F32, label, requests, 1);
    ok = matmul_ok && ok;
    matmul_ok = run_matmul(ctx, weights, expected.data(), activations.data(), GGML_TYPE_F32, label, requests+1, 1);
    ok = matmul_ok && ok;
    ggml_free(ctx);
    return ok;
}

// Exercise the same independent reference on the actual accelerator. Graph allocation
// is performed directly on its backend, so successful rows cannot be CPU fallbacks.
bool run_gpu_graph(ggml_backend_t backend, const TestFormat & format, int columns) {
    auto * ctx = ggml_init({8u*1024u*1024u, nullptr, true});
    const char * label = ggml_type_name(format.type);
    const char * op = columns == 0 ? "get_rows" : "matmul";
    if (!ctx) {
        std::printf("%s %s columns=%d NOT RUN: ggml_init failed\n", label, op, columns);
        return false;
    }
    auto * weights = ggml_new_tensor_2d(ctx, format.type, width, rows);
    std::vector<uint8_t> packed(ggml_nbytes(weights));
    std::vector<float> expected(width*rows);
    make_weights(format, packed.data(), expected.data(), ggml_row_size(format.type, width));
    auto * input = columns == 0 ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows)
                                : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, columns);
    auto * output = columns == 0 ? ggml_get_rows(ctx, weights, input) : ggml_mul_mat(ctx, weights, input);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    if (!ggml_backend_supports_op(backend, output)) {
        std::printf("%s %s columns=%d NOT RUN: backend refused operation\n", label, op, columns);
        ggml_free(ctx);
        return false;
    }
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        std::printf("%s %s columns=%d NOT RUN: backend allocation failed\n", label, op, columns);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(weights, packed.data(), 0, packed.size());
    std::vector<float> reference;
    if (columns == 0) {
        const int32_t ids[] = {1, 0};
        ggml_backend_tensor_set(input, ids, 0, sizeof(ids));
        reference.insert(reference.end(), expected.begin() + width, expected.end());
        reference.insert(reference.end(), expected.begin(), expected.begin() + width);
    } else {
        std::vector<float> activations(width * columns);
        reference.resize(rows * columns);
        for (int col = 0; col < columns; ++col) {
            for (int j = 0; j < width; ++j) {
                const int pos = j % affine_group;
                const int magnitude = (pos < 2) ? (pos == 0 ? 127 : 120) : (j/2 + col*11)%100;
                activations[col*width+j] = ((pos%2 == 0 ? 1 : -1) * magnitude) / 128.0f;
            }
            for (int row = 0; row < rows; ++row) {
                double sum = 0;
                for (int j = 0; j < width; ++j) {
                    sum += static_cast<double>(expected[row*width+j]) * activations[col*width+j];
                }
                reference[col*rows+row] = static_cast<float>(sum);
            }
        }
        ggml_backend_tensor_set(input, activations.data(), 0, ggml_nbytes(input));
    }
    const auto start = std::chrono::steady_clock::now();
    const auto status = ggml_backend_graph_compute(backend, graph);
    ggml_backend_synchronize(backend);
    const auto elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
    std::vector<float> actual(reference.size());
    bool ok = status == GGML_STATUS_SUCCESS;
    if (ok) {
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size()*sizeof(float));
        const float atol = columns == 0 ? 0.00001f : 0.001f;
        const float rtol = columns == 0 ? 0.00001f : 0.0001f;
        ok = compare(actual.data(), reference.data(), actual.size(), atol, rtol);
    }
    std::printf("%s %s columns=%d quality=%s elapsed_ms=%.4f graph_status=%d\n", label, op,
                columns, ok ? "PASS" : status == GGML_STATUS_SUCCESS ? "FAIL" : "NOT RUN",
                elapsed_ms, static_cast<int>(status));
    std::fflush(stdout);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}
} // namespace

int main(int argc, char ** argv) {
    ggml_cpu_init();
    const TestFormat formats[] = {
        {GGML_TYPE_KASR_Q8, 8, false},
        {GGML_TYPE_KASR_Q4, 4, false},
        {GGML_TYPE_KASR_IQ2, 2, true},
        {GGML_TYPE_KASR_IQ4, 4, true},
    };
    bool ok = true;
    if (argc == 2 && std::strcmp(argv[1], "--gpu") == 0) {
        ggml_backend_load_all();
        auto * backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!backend) {
            std::fprintf(stderr, "NOT RUN: no accelerator device available\n");
            return 2;
        }
        std::printf("accelerator=%s\n", ggml_backend_name(backend));
        for (const auto & format : formats) {
            for (int columns : {0, 1, 2, 16, 64}) {
                const bool passed = run_gpu_graph(backend, format, columns);
                ok = passed && ok; // retain timing even on quality failure
            }
        }
        ggml_backend_free(backend);
        return ok ? 0 : 1;
    }
    for (const auto & format : formats) {
        const bool passed = run_format(format);
        ok = passed && ok; // retain timing for every variant, even on quality failure
    }
    return ok ? 0 : 1;
}
