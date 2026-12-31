// The tiles in which Wan's video decoder works when whole frames do not fit on the card. The build script copies this file into
// the engine (edge_wan_cuda_tile_fit.patch); tests/wan_tiles_test.cc checks it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

struct WanTile {  // in latents
    int width  = 0;
    int height = 0;
    int64_t area() const { return int64_t{width} * height; }
};

// The wanted tiles when they fit, else the largest that do: 2, 3, ... 8 across each side of the frame, a quarter of a tile
// overlapping. When none fit, the smallest.
template <typename Fits>
WanTile largest_wan_tile(const WanTile& frame, WanTile wanted, Fits&& fits) {
    bool found = fits(wanted);
    for (int across = 2; across <= 8 && !found; ++across) {
        const auto side = [&](int latents) {
            return std::min(latents, std::max(4, static_cast<int>(std::round(latents / (0.75f * across + 0.25f)))));
        };
        const WanTile smaller{side(frame.width), side(frame.height)};
        if (smaller.area() < wanted.area()) {
            wanted = smaller;
            found  = fits(wanted);
        }
    }
    return wanted;
}
