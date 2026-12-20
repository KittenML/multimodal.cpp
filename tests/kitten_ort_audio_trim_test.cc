// Compile-time cases for the shipped ONNX Python duration-based trimming rule.
// Build/run on a development worker, independent of model assets.
#include "../models/kitten_tts/ort_audio_trim.h"

using kitten_ort::trim;

static_assert(trim(1000, 10, 2, 2, true).begin == 0);
static_assert(trim(1000, 10, 2, 2, true).count == 900);
static_assert(trim(1000, 10, 2, 2, false).begin == 100);
static_assert(trim(1000, 10, 2, 2, false).count == 800);
static_assert(trim(1000, 10, 1, 2, false).begin == 0); // retain the one lead frame
static_assert(trim(1000, 10, 1, 2, false).count == 900);
static_assert(trim(1000, 3, 3, 3, false).begin == 0); // joint guard rejects over-trim
static_assert(trim(1000, 3, 3, 3, false).count == 1000);
static_assert(trim(5, 2, 0, 2, true).count == 3); // round(2.5) == 2
static_assert(trim(6, 3, 0, 3, true).count == 6); // keep at least one whole frame
static_assert(trim(21, 6, 0, 2, true).count == 17); // round(3.5) == 4
static_assert(trim(100, 0, 0, 0, false).count == 100);
static_assert(trim(100, 10, 0, 0, false).begin == 0);
static_assert(trim(100, 10, 0, 0, false).count == 100);
static_assert(trim(100, 10, 5, 6, false).begin == 0); // exactly one frame: keep whole
static_assert(trim(100, 10, 5, 6, false).count == 100);
static_assert(trim(100, 10, 4, 6, false).begin == 30); // two frames retained
static_assert(trim(100, 10, 4, 6, false).count == 20);
static_assert(trim(100, 10, 10, 10, true).count == 100);
static_assert(trim(1, 1, 0, 0, false).count == 1);
static_assert(trim(10, 5120, 0, 2, false).count == 9); // minimum frame size one
int main() {}
