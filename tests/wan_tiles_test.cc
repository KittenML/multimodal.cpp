// The tiles of the Wan video decoder (tools/edge_wan_tiles.hpp) on cards with less and less free memory.
#include "edge_wan_tiles.hpp"

#include <cstdio>

int main() {
    const WanTile frame{96, 56}, wanted{55, 32};  // 1536x896, two tiles across each side
    const struct { int64_t room; WanTile want; } cases[] = {
        {96 * 56, wanted}, {55 * 32, wanted}, {55 * 32 - 1, {38, 22}}, {38 * 22 - 1, {30, 17}}, {30 * 17 - 1, {24, 14}},
        {15 * 9, {15, 9}}, {1, {15, 9}},  // the smallest, when nothing fits
    };
    int failed = 0;
    for (const auto& c : cases) {
        const auto got = largest_wan_tile(frame, wanted, [&](const WanTile& tile) { return tile.area() <= c.room; });
        if ((got.width != c.want.width || got.height != c.want.height) && ++failed)
            std::printf("room for %lld latents: %dx%d, want %dx%d\n", static_cast<long long>(c.room), got.width, got.height, c.want.width, c.want.height);
    }
    // A tile that was asked for smaller than 1/8 of the frame stays; no side gets longer than the frame or shorter than 4 latents.
    const auto small = largest_wan_tile(frame, {8, 8}, [](const WanTile&) { return false; });
    const auto thin = largest_wan_tile({96, 3}, {96, 3}, [](const WanTile&) { return false; });
    if (small.area() != 64 || thin.width != 15 || thin.height != 3) ++failed, std::printf("%dx%d, %dx%d\n", small.width, small.height, thin.width, thin.height);
    return failed != 0;
}
