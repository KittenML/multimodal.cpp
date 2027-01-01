#include "windows-cpu-state.h"

#include <cassert>
#include <cstdint>

int main() {
    // Exhaust all XCR0 combinations for XMM, YMM, opmask, and both ZMM states.
    for (uint64_t xcr0 = 0; xcr0 < 256; ++xcr0) {
        const bool ymm = (xcr0 & 2) && (xcr0 & 4);
        const bool zmm = ymm && (xcr0 & 32) && (xcr0 & 64) && (xcr0 & 128);
        assert(ggml_windows_cpu_state_supports(xcr0, false) == ymm);
        assert(ggml_windows_cpu_state_supports(xcr0, true) == zmm);
    }
    // Unrelated enabled state must not affect the result.
    assert(ggml_windows_cpu_state_supports(0x10006, false));
    assert(!ggml_windows_cpu_state_supports(0x10006, true));
    assert(ggml_windows_cpu_state_supports(0x100e6, true));
}
