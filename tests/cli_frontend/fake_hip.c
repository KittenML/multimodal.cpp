#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int device;

int hipGetDeviceCount(int* count) {
  const char* list = getenv("HIP_VISIBLE_DEVICES");
  if (list && strcmp(list, "broken") == 0) return 999;  // hipErrorUnknown
  *count = list && strcmp(list, "-1") == 0 ? 0 : 2;
  return *count ? 0 : 100;  // hipErrorNoDevice
}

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
