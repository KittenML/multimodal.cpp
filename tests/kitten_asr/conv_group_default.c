#include "kasr.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s (%s)\n", __LINE__, #x, kasr_last_error()); return 1; } } while (0)

/* Without flags the encoder-convolution grouping default is fixed per device; an explicit KITTEN_ASR_CONV_GROUP_CHUNKS wins. */
int main(int argc, char **argv) {
    CHECK(argc == 5);
    char want[64];
    snprintf(want, sizeof want, "\"conv_group_chunks\": %s", argv[4]);
    kasr_params params = kasr_default_params();
    params.use_gpu = atoi(argv[3]);
    params.warmup = 0;
    unsetenv("KITTEN_ASR_CONV_GROUP_CHUNKS");
    kasr_ctx *ctx = kasr_load(argv[1], argv[2], &params);
    CHECK(ctx);
    CHECK(strstr(kasr_info(ctx), want));
    kasr_free(ctx);
    setenv("KITTEN_ASR_CONV_GROUP_CHUNKS", "8", 1);
    ctx = kasr_load(argv[1], argv[2], &params);
    CHECK(ctx);
    CHECK(strstr(kasr_info(ctx), "\"conv_group_chunks\": -1"));
    kasr_free(ctx);
    puts("conv_group_default ok");
    return 0;
}
