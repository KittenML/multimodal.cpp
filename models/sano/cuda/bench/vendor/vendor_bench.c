/* SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano bench tooling, not the serving path)
 * SANO-22 arm: the vendor's portable C runtime for piperlite voices (Ampixa/sanoTTS mcu/src/snt_front_f32.c +
 * snt_piperlite.c through mcu/ports/wasm/snt_voice_wasm.c's snt_voice_synthesize, the same entry point the web demo
 * calls), compiled natively. Input = phoneme ids from a golden directory (G2P excluded: favours the vendor arm).
 *
 *   vendor_bench FRONT_BLOB DEC_BLOB GOLDEN_DIR LIST OUT_DIR|- SECONDS [LENGTH_SCALE]
 * LIST: one fixture id per line. Renders the list once (writing <id>.pcm16 unless OUT_DIR is "-"), then keeps
 * rendering it round-robin until SECONDS elapsed; prints {"completed":n,"seconds":s,"audio_s":a} on stdout. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int snt_voice_synthesize(const uint8_t *front_blob, const uint8_t *dec_blob, const int32_t *ids, int n_ids,
                         float length_scale, float *out, int out_cap);

static uint8_t *load(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(2); }
    fseek(f, 0, SEEK_END);
    *n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(*n + 16);
    if (fread(b, 1, *n, f) != *n) { perror(p); exit(2); }
    fclose(f);
    return b;
}

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

typedef struct { char id[128]; int32_t *ids; int n; } fixture;

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s FRONT DEC GOLDEN LIST OUT|- SECONDS [LS]\n", argv[0]); return 2; }
    size_t nf, nd;
    uint8_t *front = load(argv[1], &nf), *dec = load(argv[2], &nd);
    const float ls = argc > 7 ? (float)atof(argv[7]) : 1.08f;
    FILE *lf = fopen(argv[4], "r");
    if (!lf) { perror(argv[4]); return 2; }
    fixture fx[4096];
    int nfx = 0;
    char line[256];
    while (nfx < 4096 && fgets(line, sizeof line, lf)) {
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0]) continue;
        char path[1024];
        snprintf(path, sizeof path, "%s/%s.ids", argv[3], line);
        FILE *f = fopen(path, "r");
        if (!f) { perror(path); return 2; }
        int32_t *ids = malloc(sizeof(int32_t) * 8192);
        int n = 0, v;
        while (n < 8192 && fscanf(f, "%d", &v) == 1) ids[n++] = v;
        fclose(f);
        snprintf(fx[nfx].id, sizeof fx[nfx].id, "%s", line);
        fx[nfx].ids = ids;
        fx[nfx].n = n;
        nfx++;
    }
    fclose(lf);
    const int cap = 80 * 8192 * 256;
    float *out = malloc(sizeof(float) * (size_t)cap);
    int16_t *pcm = malloc(sizeof(int16_t) * (size_t)cap);
    const double budget = atof(argv[6]);
    long completed = 0;
    double audio_s = 0;
    const double t0 = now_s();
    for (int pass = 0;; ++pass) {
        for (int i = 0; i < nfx; ++i) {
            int n = snt_voice_synthesize(front, dec, fx[i].ids, fx[i].n, ls, out, cap);
            if (n <= 0) { fprintf(stderr, "%s: rc %d\n", fx[i].id, n); return 1; }
            completed++;
            audio_s += n / 22050.0;
            if (pass == 0 && strcmp(argv[5], "-") != 0) {
                for (int k = 0; k < n; ++k) {
                    float x = out[k] < -1.f ? -1.f : (out[k] > 1.f ? 1.f : out[k]);
                    double s = rint((double)x * 32768.0);
                    pcm[k] = (int16_t)(s < -32768 ? -32768 : (s > 32767 ? 32767 : s));
                }
                char path[1024];
                snprintf(path, sizeof path, "%s/%s.pcm16", argv[5], fx[i].id);
                FILE *f = fopen(path, "wb");
                fwrite(pcm, 2, (size_t)n, f);
                fclose(f);
            }
            if (pass > 0 && now_s() - t0 >= budget) goto end;
        }
        if (now_s() - t0 >= budget) break;
    }
end:
    printf("{\"completed\":%ld,\"seconds\":%.3f,\"audio_s\":%.3f}\n", completed, now_s() - t0, audio_s);
    return 0;
}
