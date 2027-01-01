// SPDX-License-Identifier: Apache-2.0
#include "../models/sano/src/model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using Signal = std::vector<std::vector<float>>;

struct Conv {
    int cout, cin, kernel;
    std::vector<float> weights, bias;

    Conv(int co, int ci, int width, int seed) : cout(co), cin(ci), kernel(width), weights(co * ci * width), bias(co) {
        for (size_t i = 0; i < weights.size(); ++i)
            weights[i] = float((i * 5 + seed) % 17) / 31.0f - 0.22f;
        for (int i = 0; i < co; ++i) bias[i] = float(i - seed % 5) / 37.0f;
    }

    sano::k::ConvW pack() const { return sano::k::pack_conv(weights.data(), bias.data(), cout, cin, kernel); }

    Signal reference(const Signal & in) const {
        const int n = int(in[0].size());
        Signal result(cout, std::vector<float>(n));
        for (int c = 0; c < cout; ++c) {
            for (int t = 0; t < n; ++t) {
                float sum = 0.0f;
                for (int i = 0; i < cin; ++i) {
                    for (int j = 0; j < kernel; ++j) {
                        const int u = t + j - kernel / 2;
                        if (u >= 0 && u < n)
                            sum = std::fma(weights[(c * cin + i) * kernel + j], in[i][u], sum);
                    }
                }
                result[c][t] = sum + bias[c];
            }
        }
        return result;
    }
};

void activate(Signal & signal) {
    for (auto & channel : signal)
        for (auto & sample : channel) sample = std::max(sample, 0.1f * sample);
}

}  // namespace

int main() {
    constexpr int length = 917;
    constexpr int input_channels = 3;
    const Conv post(1, input_channels, 7, 2), input(8, 1, 9, 3), c1(8, 8, 3, 5), c2(8, 8, 3, 7), output(1, 8, 9, 11);
    sano::Weights w;
    w.post = post.pack();
    Signal samples(input_channels, std::vector<float>(length));
    sano::k::Buf storage(input_channels * sano::k::stride_for(length));
    const auto in = sano::k::make_act(storage.p, input_channels, length);
    for (int c = 0; c < input_channels; ++c) {
        for (int t = 0; t < length; ++t) samples[c][t] = float((7 * t + 3 * c) % 23 - 11) / 13.0f;
        std::copy_n(samples[c].begin(), length, in.row(c));
    }

    std::vector<float> whole(length), streamed(length), legacy(length);
    sano::k::Epi epi;
    epi.tanh_out = legacy.data();
    sano::k::conv1d(in, w.post, 1, w.post.k / 2, 0, length, epi);
    sano::render_audio(w, in, length, 0, length, whole.data());
    if (std::memcmp(whole.data(), legacy.data(), whole.size() * sizeof(float)) != 0) {
        std::fputs("The unfiltered decoder output changed\n", stderr);
        return 1;
    }

    w.post_filter = {input.pack(), output.pack(), {c1.pack(), c2.pack(), 0.75f}, 0.1f};
    auto pcm = post.reference(samples);
    for (auto & sample : pcm[0]) sample = std::tanh(sample);
    auto residual = input.reference(pcm);
    auto hidden = residual;
    activate(hidden);
    auto unit = c1.reference(hidden);
    activate(unit);
    const auto delta = c2.reference(unit);
    for (size_t c = 0; c < residual.size(); ++c)
        for (int t = 0; t < length; ++t) residual[c][t] += 0.75f * delta[c][t];
    const auto correction = output.reference(residual);

    sano::render_audio(w, in, length, 0, length, whole.data());
    for (int t = 0; t < length; ++t) {
        const float expected = std::tanh(pcm[0][t] + 0.1f * correction[0][t]);
        if (!(std::abs(whole[t] - expected) <= 2e-7f)) {
            std::fprintf(stderr, "Post-filter sample %d was %.9g, expected %.9g\n", t, whole[t], expected);
            return 1;
        }
    }

    int begin = 0;
    const int reach = w.post.k / 2 + w.post_filter.radius();
    for (const int end : {1, 23, 256, 708, length - 1, length}) {
        const int lo = std::max(0, begin - reach);
        const int hi = std::min(length, end + reach);
        sano::k::Buf unit_storage(input_channels * sano::k::stride_for(hi - lo));
        const auto window = sano::k::make_window(unit_storage.p, input_channels, lo, hi - lo);
        sano::k::zero_act(window);
        for (int c = 0; c < input_channels; ++c)
            std::copy_n(samples[c].begin() + lo, hi - lo, window.row(c) + lo);
        sano::render_audio(w, window, length, begin, end, streamed.data());
        begin = end;
    }
    if (std::memcmp(whole.data(), streamed.data(), whole.size() * sizeof(float)) != 0) {
        std::fputs("Windowed and buffered post-filter output differ\n", stderr);
        return 1;
    }
}
