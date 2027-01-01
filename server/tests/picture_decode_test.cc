// decode_picture, the PNG reader of the image backends: a 16-bit picture keeps its values.
#include "image_backend.h"
#include "png16.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) \
  do { \
    if (!(x)) { \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
      std::exit(1); \
    } \
  } while (false)

int main() {
  // No gAMA or sRGB chunk: the values are sRGB, as every viewer takes them. libpng alone would brighten 98 to 166.
  const auto grey = vc::decode_picture(png16(2, 1, PNG_COLOR_TYPE_GRAY, {98, 200}));
  CHECK((grey.rgba == std::vector<uint8_t>{98, 98, 98, 255, 200, 200, 200, 255}));
  const auto colour = vc::decode_picture(png16(1, 1, PNG_COLOR_TYPE_RGB, {98, 150, 20}));
  CHECK((colour.rgba == std::vector<uint8_t>{98, 150, 20, 255}));
  const auto clear = vc::decode_picture(png16(1, 1, PNG_COLOR_TYPE_RGB_ALPHA, {98, 150, 20, 128}));
  CHECK((clear.rgba == std::vector<uint8_t>{98, 150, 20, 128}));
}
