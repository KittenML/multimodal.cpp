#include "kasr.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s (%s)\n", __LINE__, #x, kasr_last_error()); return 1; } } while (0)

int main(int argc, char **argv) {
    CHECK(argc == 3);
    setenv("KITTEN_ASR_ADAPTIVE_CTX", "1", 1);
    kasr_params params = kasr_default_params();
    params.n_threads = params.n_threads_batch = 2;
    params.warmup = 0;
    kasr_ctx *ctx = kasr_load(argv[1], argv[2], &params);
    CHECK(ctx);
    float pcm[16000] = {0};
    kasr_result out;
    CHECK(kasr_transcribe(ctx, pcm, 16000, "", "", NULL, 0, 4, &out));
    char *before = strdup(out.text);
    CHECK(before);
    setenv("KASR_TEST_FAIL_LARGE_KV", "1", 1);
    CHECK(!kasr_transcribe(ctx, pcm, 16000, "", "", NULL, 0, 2048, &out));
    CHECK(strstr(kasr_last_error(), "could not allocate the decoder context"));
    CHECK(strstr(kasr_info(ctx), "\"n_ctx\": 1024"));
    CHECK(kasr_transcribe(ctx, pcm, 16000, "", "", NULL, 0, 4, &out));
    CHECK(!strcmp(before, out.text));
    unsetenv("KASR_TEST_FAIL_LARGE_KV");

    /* Both growth and restoring the previous allocation can fail under real pressure. */
    setenv("KASR_TEST_FAIL_ALL_KV", "1", 1);
    CHECK(!kasr_transcribe(ctx, pcm, 16000, "", "", NULL, 0, 2048, &out));
    CHECK(strstr(kasr_last_error(), "could not allocate the decoder context"));
    CHECK(strstr(kasr_info(ctx), "\"n_ctx\": 0"));
    CHECK(kasr_set_threads(ctx, 2, 2));
    unsetenv("KASR_TEST_FAIL_ALL_KV");
    CHECK(kasr_transcribe(ctx, pcm, 16000, "", "", NULL, 0, 4, &out));
    CHECK(!strcmp(before, out.text));
    CHECK(strstr(kasr_info(ctx), "\"n_ctx\": 1024"));
    CHECK(kasr_transcribe(ctx, pcm, 16000, "", "", NULL, 0, 1024, &out));
    CHECK(strstr(kasr_info(ctx), "\"n_ctx\": 2048"));
    free(before);
    kasr_free(ctx);

    /* A live growing context must not reuse positions from the freed KV cache. */
    setenv("KITTEN_ASR_ADAPTIVE_CTX", "stream", 1);
    ctx = kasr_load(argv[1], argv[2], &params);
    CHECK(ctx);
    const char *head = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n";
    const char *tail = "<|im_end|>\n<|im_start|>assistant\n";
    kasr_stream_result stream;
    CHECK(kasr_transcribe_stream(ctx, pcm, 16000, head, tail, NULL, 0, 4, 1, &stream, &out));
    before = strdup(out.text);
    CHECK(before);
    CHECK(strstr(kasr_info(ctx), "\"n_ctx\": 1024"));
    CHECK(kasr_transcribe_stream(ctx, pcm, 16000, head, tail, NULL, 0, 1024, 1, &stream, &out));
    CHECK(strstr(kasr_info(ctx), "\"n_ctx\": 2048"));
    CHECK(stream.cached_positions == 0);
    CHECK(kasr_transcribe_stream(ctx, pcm, 16000, head, tail, NULL, 0, 4, 1, &stream, &out));
    CHECK(!strcmp(before, out.text));
    free(before);
    kasr_free(ctx);
    return 0;
}
