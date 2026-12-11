#include <stddef.h>
#include <stdint.h>

static int device;

int hipSetDevice(int ordinal) {
  if (ordinal != 0 && ordinal != 1) return 1;
  device = ordinal;
  return 0;
}

int hipMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
  *total_bytes = UINT64_C(48) << 30;
  *free_bytes = (device == 1 ? UINT64_C(24) : UINT64_C(40)) << 30;
  return 0;
}
