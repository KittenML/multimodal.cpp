// The Wan video solver (tools/edge_wan_unipc.hpp) against the publisher's Diffusers scheduler (UniPCMultistepScheduler,
// flow sigmas, order 2, bh2): its noise levels and the sample after 6, 20 and 50 steps of a toy velocity field.
#include "edge_wan_unipc.hpp"

#include <cstdio>
#include <valarray>

int main() {
    const struct { int steps; float shift; float want[3]; } cases[] = {
        {6, 3, {0.36380115f, -0.46986330f, 1.07837057f}},   {6, 5, {0.41415542f, -0.38544697f, 1.09952891f}},
        {20, 3, {0.26573232f, -0.60157430f, 1.00913811f}},  {20, 5, {0.28097415f, -0.58031851f, 1.01922536f}},
        {50, 3, {0.26717365f, -0.60193723f, 1.01212621f}},  {50, 5, {0.26559502f, -0.60286516f, 1.00998950f}},
    };
    int failed = 0;
    for (const auto& c : cases) {
        const auto sigmas = flow_unipc_sigmas(c.steps, c.shift);
        FlowUniPc solver(sigmas);
        std::valarray<float> x{0.5f, -1.25f, 2.0f};
        for (int i = 0; i < c.steps; ++i) {
            const std::valarray<float> velocity = x * 0.7f + 0.3f * std::cos(5 * sigmas[i]);
            const std::valarray<float> denoised = x - velocity * sigmas[i];
            solver.step(&x[0], &denoised[0], x.size());
        }
        for (int k = 0; k < 3; ++k)
            if (!(std::fabs(x[k] - c.want[k]) < 2e-5f) && ++failed)
                std::printf("steps %d shift %g: value %d is %.8f, want %.8f\n", c.steps, c.shift, k, x[k], c.want[k]);
    }
    const auto sigmas = flow_unipc_sigmas(20, 5);
    if (sigmas.size() != 21 || std::fabs(sigmas[1] - 0.989594f) > 1e-6f || std::fabs(sigmas[19] - 0.211622f) > 1e-6f || sigmas[20] != 0)
        ++failed, std::printf("20-step noise levels differ\n");
    return failed != 0;
}
