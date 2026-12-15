#include "../../models/distill_neucodec/codec.h"

#include <cstdlib>

namespace codec = mm::distill_neucodec;

int main() {
    if (codec::padded_samples(1) != 320 || codec::padded_samples(319) != 320 ||
        codec::padded_samples(320) != 640 || codec::padded_samples(321) != 640) {
        return EXIT_FAILURE;
    }
    try {
        codec::padded_samples(0);
        return EXIT_FAILURE;
    } catch (const std::invalid_argument &) {
    }
    try {
        codec::padded_samples(std::numeric_limits<std::size_t>::max());
        return EXIT_FAILURE;
    } catch (const std::length_error &) {
    }

    // FSQ 1.17.8 uses cumulative level products as its basis.
    for (std::int32_t index = 0; index < 65536; ++index) {
        const auto levels = codec::unpack_code(index);
        std::int32_t basis = 1;
        for (const float level : levels) {
            const auto digit = (index / basis) % 4;
            if (level != static_cast<float>(digit - 2) / 2.0f) {
                return EXIT_FAILURE;
            }
            basis *= 4;
        }
    }
    for (const auto index : {-1, 65536}) {
        try {
            codec::unpack_code(index);
            return EXIT_FAILURE;
        } catch (const std::invalid_argument &) {
        }
    }
}
