// The erf polynomial below is taken from Eigen (https://gitlab.com/libeigen/eigen), Copyright the Eigen authors.
// This file is subject to the terms of the Mozilla Public License, v. 2.0: https://mozilla.org/MPL/2.0/
#pragma once

#include <algorithm>
#include <cstdint>

namespace mm_diar {

// GELU, 0.5 x (1 + erf(x / sqrt 2)). ggml's CPU version calls libm's erff once per value, in every feed-forward
// layer. This erf is Eigen's ratio of two polynomials (float accuracy up to |x| = 4, where erf has
// already rounded to 1), in a form that the compiler vectorises (see CMakeLists.txt).
inline void gelu_erf(const float* in, float* out, int64_t count) {
  for (int64_t i = 0; i < count; ++i) {
    const float x = std::clamp(in[i] * 0.7071067811865475f, -4.0f, 4.0f), x2 = x * x;
    float p = -2.72614225801306e-10f;
    p = p * x2 + 2.77068142495902e-08f;
    p = p * x2 - 2.10102402082508e-06f;
    p = p * x2 - 5.69250639462346e-05f;
    p = p * x2 - 7.34990630326855e-04f;
    p = p * x2 - 2.95459980854025e-03f;
    p = p * x2 - 1.60960333262415e-02f;
    float q = -1.45660718464996e-05f;
    q = q * x2 - 2.13374055278905e-04f;
    q = q * x2 - 1.68282697438203e-03f;
    q = q * x2 - 7.37332916720468e-03f;
    q = q * x2 - 1.42647390514189e-02f;
    out[i] = 0.5f * in[i] * (1.0f + x * p / q);
  }
}

}  // namespace mm_diar
