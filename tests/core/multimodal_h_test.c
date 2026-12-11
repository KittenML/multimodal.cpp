/* multimodal.h compiles as strict C11 (-Wall -Wextra -Werror -pedantic) and its symbols link. */
#include <stdio.h>
#include <string.h>

#include "multimodal.h"

int main(void) {
  mm_engine_config cfg;
  mm_engine* engine = NULL;
  mm_error err;
  memset(&cfg, 0, sizeof cfg);
  memset(&err, 0, sizeof err);
  cfg.struct_size = (uint32_t)sizeof cfg;
  cfg.abi_version = MM_ABI_VERSION;
  cfg.device_kind = MM_DEVICE_CPU;
  if (mm_abi_version() != MM_ABI_VERSION) return 1;
  if (mm_engine_create(&cfg, &engine, &err) != MM_OK) {
    printf("create failed: %s\n", err.message);
    return 1;
  }
  printf("%s\n", mm_build_info());
  printf("429 -> %s\n", mm_error_lookup(MM_ERR_OVERLOADED)->code);
  mm_engine_destroy(engine);
  return 0;
}
