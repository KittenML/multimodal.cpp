// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano bench tooling, not the serving path)
// Host side of the SANO-23 arms: graph inputs with the numpy reference's feature definitions (models.py
// duration_forward / acoustic_forward) and its float32 duration rounding.
#include "arms.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sano::arms {

int round_up(int v, int m) { return m <= 1 ? v : (v + m - 1) / m * m; }
int pow2_at_least(int v) { int p = 1; while (p < v) p <<= 1; return p; }

static void linspace01(float * dst, int64_t n) {
    if (n <= 1) { if (n == 1) dst[0] = 0.f; return; }
    const double step = 1.0 / static_cast<double>(n - 1);   // numpy linspace(0, 1, n, float64) -> float32
    for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<float>(i == n - 1 ? 1.0 : static_cast<double>(i) * step);
}

static int32_t clamp_id(int32_t id, int vocab) { return (id < 0 || id >= vocab) ? (59 < vocab ? 59 : 0) : id; }

DurInputs duration_inputs(const std::vector<const std::vector<int32_t> *> & rows, const ArmOptions & o, int pad_rows_to) {
    DurInputs d;
    d.B = std::max<int>(static_cast<int>(rows.size()), pad_rows_to);
    int n_max = 1;
    for (auto * r : rows) n_max = std::max<int>(n_max, static_cast<int>(r->size()));
    d.N = round_up(n_max, o.pad_tokens);
    d.ids.assign(static_cast<size_t>(d.B) * d.N, 0);
    d.feats.assign(static_cast<size_t>(d.B) * 3 * d.N, 0.f);
    d.mask.assign(static_cast<size_t>(d.B) * d.N, 0.f);
    for (size_t b = 0; b < rows.size(); ++b) {
        const auto & ids = *rows[b];
        const int64_t n = static_cast<int64_t>(ids.size());
        const float hint = static_cast<float>(std::log1p(static_cast<double>(n)) / std::log1p(static_cast<double>(o.max_tokens)));
        float * f = &d.feats[b * 3 * d.N];
        linspace01(f, n);
        for (int64_t i = 0; i < n; ++i) {
            d.ids[b * d.N + i] = clamp_id(ids[i], o.dur_vocab);
            f[d.N + i] = hint;
            f[2 * d.N + i] = 1.f;
            d.mask[b * d.N + i] = 1.f;
        }
    }
    return d;
}

std::vector<int64_t> round_durations(const float * log_dur, int64_t n, const ArmOptions & o) {
    std::vector<int64_t> d(n);
    for (int64_t i = 0; i < n; ++i) {
        float v = std::exp(log_dur[i]);   // float32 exp, as numpy on a float32 array
        if (!std::isfinite(v)) throw std::runtime_error("arm: non-finite duration");
        v = std::max(v, 1.0f);
        v = std::rint(v * o.length_scale);
        v = std::min(std::max(v, 1.0f), static_cast<float>(o.max_duration));
        d[i] = static_cast<int64_t>(v);
    }
    return d;
}

AcInputs acoustic_inputs(const std::vector<const std::vector<int32_t> *> & rows,
                         const std::vector<const std::vector<int64_t> *> & durs, const ArmOptions & o, int pad_rows_to) {
    AcInputs a;
    a.B = std::max<int>(static_cast<int>(rows.size()), pad_rows_to);
    int n_max = 1;
    int64_t f_max = 1;
    for (size_t b = 0; b < rows.size(); ++b) {
        n_max = std::max<int>(n_max, static_cast<int>(rows[b]->size()));
        int64_t f = 0;
        for (auto v : *durs[b]) f += v;
        f_max = std::max(f_max, f);
    }
    a.N = round_up(n_max, o.pad_tokens);
    a.F = round_up(static_cast<int>(f_max), o.pad_frames);
    const size_t B = a.B, N = a.N, F = a.F;
    a.ids.assign(B * N, 0);
    a.tok_feats.assign(B * 2 * N, 0.f);
    a.tok_mask.assign(B * N, 0.f);
    a.frame_tok.assign(B * F, 0);
    a.frame_feats.assign(B * 3 * F, 0.f);
    a.frame_mask.assign(B * F, 0.f);
    std::vector<float> lin;
    for (size_t b = 0; b < rows.size(); ++b) {
        const auto & ids = *rows[b];
        const auto & d = *durs[b];
        const int64_t n = static_cast<int64_t>(ids.size());
        float * tf = &a.tok_feats[b * 2 * N];
        linspace01(tf, n);
        double dmax = 1.0;
        for (auto v : d) dmax = std::max(dmax, static_cast<double>(v));
        const double lmax = std::log1p(dmax);
        int64_t frames = 0;
        for (int64_t i = 0; i < n; ++i) {
            a.ids[b * N + i] = clamp_id(ids[i], o.ac_vocab);
            tf[N + i] = static_cast<float>(std::log1p(static_cast<double>(d[i])) / lmax);
            a.tok_mask[b * N + i] = 1.f;
            frames += d[i];
        }
        lin.resize(frames);
        linspace01(lin.data(), frames);
        float * ff = &a.frame_feats[b * 3 * F];
        const double denom = static_cast<double>(std::max<int64_t>(n - 1, 1));
        int64_t f = 0;
        for (int64_t tk = 0; tk < n; ++tk) {
            const float tp = static_cast<float>(static_cast<double>(tk) / denom);
            for (int64_t j = 0; j < d[tk]; ++j, ++f) {
                a.frame_tok[b * F + f] = tk;
                ff[f] = lin[f];
                ff[F + f] = tp;
                ff[2 * F + f] = d[tk] == 1 ? 0.f : static_cast<float>(static_cast<double>(j) / static_cast<double>(d[tk] - 1));
                a.frame_mask[b * F + f] = 1.f;
            }
        }
    }
    return a;
}

void to_pcm16(const float * audio, int64_t samples, std::vector<int16_t> & out) {
    out.resize(samples);
    for (int64_t i = 0; i < samples; ++i) {
        float x = std::min(std::max(audio[i], -1.0f), 1.0f);   // np.clip(audio, -1, 1) in float32
        double v = std::rint(static_cast<double>(x) * 32768.0);
        v = std::min(std::max(v, -32768.0), 32767.0);
        out[i] = static_cast<int16_t>(v);
    }
}

}  // namespace sano::arms
