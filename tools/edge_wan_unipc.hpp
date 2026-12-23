// UniPC for flow models: the solver the publisher's pipeline runs Wan2.2 with (Diffusers UniPCMultistepScheduler with
// use_flow_sigmas, solver_order 2, solver_type bh2, data prediction, lower_order_final). Each step first corrects the
// previous one with the new prediction and then predicts the next sample, so it costs one model run per step, as Euler
// does. The build script copies this file into the engine (edge_wan_unipc.patch); tests/wan_unipc_test.cc checks it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

// The publisher's noise levels: linspace(1, 1/1000, steps + 1) without its last value, shifted, then 0.
inline std::vector<float> flow_unipc_sigmas(int steps, float shift) {
    std::vector<float> sigmas;
    for (int i = 0; i < steps; ++i) {
        const double s = 1.0 - i * (1.0 - 1.0 / 1000) / steps;
        double sigma = shift * s / (1 + (shift - 1.0) * s);
        if (std::fabs(sigma - 1) < 1e-6) sigma -= 1e-6;  // log(1 - sigma) must be finite
        sigmas.push_back(static_cast<float>(sigma));
    }
    sigmas.push_back(0);
    return sigmas;
}

// Works on the sample in place, in one pass per step: tensor arithmetic with temporaries took 0.3 s per 20-step clip
// on the host while the GPU waited.
class FlowUniPc {
public:
    // sigmas: the noise levels of the steps this object takes, ending at the level the sample leaves with.
    explicit FlowUniPc(std::vector<float> sigmas) : sigmas_(std::move(sigmas)) {}

    // x: the n values the model just ran on, at sigmas[number of calls so far]; on return, the sample at the next level.
    // denoised: the clean sample the model predicts from x.
    void step(float* x, const float* denoised, size_t n) {
        const size_t i = i_++;
        if (i == 0) sample_.assign(n, 0), newer_.assign(n, 0), older_.assign(n, 0);
        const Weights c = i > 0 ? correction(i) : Weights{};
        order_ = std::min<size_t>({2, sigmas_.size() - 1 - i, i + 1});
        const Weights p = prediction(i);
        for (size_t k = 0; k < n; ++k) {
            const float m = denoised[k], m1 = newer_[k];
            const float corrected = i > 0 ? c.sample * sample_[k] + c.newer * m1 + c.older * older_[k] + c.current * m : x[k];
            x[k] = p.sample * corrected + p.current * m + p.newer * m1;
            sample_[k] = corrected, newer_[k] = m, older_[k] = m1;
        }
    }

private:
    // The next values as a weighted sum of a sample and of the clean predictions of this step and the two before it.
    struct Weights {
        float sample = 0, current = 0, newer = 0, older = 0;
    };

    double lambda(size_t i) const { return std::log1p(-double(sigmas_[i])) - std::log(double(sigmas_[i])); }

    // Redo the step that ended at sigmas[i], now that the model's prediction there is known.
    Weights correction(size_t i) const {
        const double h = lambda(i) - lambda(i - 1), phi = std::expm1(-h), a = (1 - double(sigmas_[i])) * phi;
        const float keep = sigmas_[i] / sigmas_[i - 1];
        if (order_ == 1) return {keep, float(-a * 0.5), float(-a * 0.5), 0};
        // Second order: the two weights solve [[1, 1], [r, 1]] w = [b1, b2].
        const double r = (lambda(i - 2) - lambda(i - 1)) / h;
        const double b1 = (phi / -h - 1) / phi, b2 = ((phi / -h - 1) / -h - 0.5) * 2 / phi;
        const double older = (b2 - b1) / (r - 1), current = b1 - older;
        return {keep, float(-a * current), float(-a * (1 - older / r - current)), float(-a * older / r)};
    }

    Weights prediction(size_t i) const {
        if (sigmas_[i + 1] <= 0) return {0, 1, 0, 0};  // the last step lands on the prediction
        const double h = lambda(i + 1) - lambda(i), a = (1 - double(sigmas_[i + 1])) * std::expm1(-h);
        const float keep = sigmas_[i + 1] / sigmas_[i];
        if (order_ == 1) return {keep, float(-a), 0, 0};
        const double r = (lambda(i - 1) - lambda(i)) / h;
        return {keep, float(-a * (1 - 0.5 / r)), float(-a * 0.5 / r), 0};
    }

    std::vector<float> sigmas_;
    size_t i_ = 0, order_ = 1;
    std::vector<float> sample_, newer_, older_;  // the sample before the last prediction; the last two clean predictions
};
