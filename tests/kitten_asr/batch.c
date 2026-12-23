/* Several windows decoded together: every window gets its text, a call can be stopped, and the context works afterwards. */
#include "kasr.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s (%s)\n", __LINE__, #x, kasr_last_error()); return 1; } } while (0)
enum { N = 6, SLOTS = 4 };

static int32_t countdown(const int32_t *tokens, int32_t n_tokens, void *user) {
    (void) tokens;
    int *left = user;
    return n_tokens == 0 && --*left > 0;
}

int main(int argc, char **argv) {
    CHECK(argc == 5);
    kasr_params params = kasr_default_params();
    params.use_gpu = atoi(argv[3]);
    params.audio_window = 0;
    kasr_ctx *ctx = kasr_load(argv[1], argv[2], &params);
    CHECK(ctx);
    FILE *file = fopen(argv[4], "rb");
    CHECK(file && !fseek(file, 44, SEEK_SET));
    static int16_t raw[30 * 16000];
    static float pcm[30 * 16000];
    const int32_t samples = (int32_t) fread(raw, 2, 30 * 16000, file);
    fclose(file);
    CHECK(samples > 16000);
    for (int32_t i = 0; i < samples; i++) pcm[i] = raw[i] / 32768.0f;

    const char *head = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n", *tail = "<|im_end|>\n<|im_start|>assistant\n";
    const float *windows[N];
    int32_t lengths[N], budgets[N];
    for (int i = 0; i < N; i++) { windows[i] = pcm; lengths[i] = samples; budgets[i] = 200; }
    kasr_result out[N], one;
    CHECK(kasr_transcribe(ctx, pcm, samples, head, tail, NULL, 0, 200, &one));
    char *single = strdup(one.text);
    CHECK(kasr_transcribe_batch(ctx, N, windows, lengths, head, tail, budgets, SLOTS, out));
    char *text = strdup(out[0].text);
    CHECK(strlen(text) > 20);
    for (int i = 0; i < N; i++) CHECK(out[i].finish == 0 && !strcmp(out[i].text, text));

    for (int calls = 1; calls <= 21; calls += 10) {  /* before the first window, and between decode steps */
        int left = calls;
        CHECK(!kasr_transcribe_batch_progress(ctx, N, windows, lengths, head, tail, budgets, SLOTS, countdown, &left, out));
        CHECK(left == 0 && strstr(kasr_last_error(), "cancelled"));
    }
    int left = 1 << 30;
    CHECK(kasr_transcribe_batch_progress(ctx, N, windows, lengths, head, tail, budgets, SLOTS, countdown, &left, out));
    for (int i = 0; i < N; i++) CHECK(out[i].finish == 0 && !strcmp(out[i].text, text));
    CHECK(kasr_transcribe(ctx, pcm, samples, head, tail, NULL, 0, 200, &one) && !strcmp(one.text, single));
    printf("one at a time: %s\ntogether:      %s\n", single, text);
    free(single);
    free(text);
    kasr_free(ctx);
    return 0;
}
